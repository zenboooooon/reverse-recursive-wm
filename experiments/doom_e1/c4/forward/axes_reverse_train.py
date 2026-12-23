"""Train one A-D variant per invocation, using the C4 human train/dev split."""
import argparse, math, os, time
from axes_c4 import Branches
from pathlib import Path
import mlflow
import numpy as np
import torch

from axes_c4 import batch, data, exclusive, save, write
from axes_reverse_wm import ReverseWM, load_encoder
from axes_shared_wm import SharedWM
from axes_variants import ForwardWM, training_states


@torch.no_grad()
def validate(model, dev, size):
    model.eval()
    rng = torch.Generator(device='cuda').manual_seed(17)
    totals = {}
    n = len(dev[0])
    for start in range(0, n, size):
        ix = np.arange(start, min(start+size, n))
        frames, actions = batch(dev, ix)
        with torch.autocast('cuda', torch.bfloat16):
            z = training_states(model.encoder, frames, actions, model.goal_history)[0].float()
        if start == 0 and len(ix)>1:
            state = rng.get_state()
            def generate(goal):
                gen = torch.Generator(device='cuda').set_state(state)
                return model.sample(z[:,0],goal,rng=gen)[1][:,:6]
            change = (generate(z[:,10]) != generate(z[:,10].roll(1,0))).flatten(2).any(-1).float().mean()
        _, metrics = model.objective(z, actions, rng)
        if hasattr(model,'tgru'):
            from axes_tgru import time_prediction
            _,t_stats=time_prediction(model.tgru,z,actions)
            metrics.update(t_stats)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.) + len(ix)*value
    result = {'val_'+key: float(v/n) for key,v in totals.items()}
    if size>1:
        result['val_swap_change_first6'] = float(change)
    return result


def train(args):
    encoder, meta = load_encoder(args.encoder)
    output = args.output or Path('runs/axes_' + args.direction)
    root = output / meta['encoder_sha256'] / f'{args.variant}-s{args.seed}'
    config = dict(**meta, variant=args.variant, steps=args.steps, seed=args.seed,
                  batch=args.batch, lr=args.lr, frozen=not args.joint, goal_history=not args.no_goal_history,
                  action_weight=args.weights[0], transition_weight=args.weights[1],
                  time_weight=args.weights[2])
    config.update(direction=args.direction, selection="val_loss", joint_c4_weight=float(args.joint), branch_weight=.2 if args.joint else 0.)
    if args.all_uv:
        config.update(dataset='human-play-E1-all-uv-2911',evaluation='UV-Max-only',windows=args.steps*args.batch)
    if args.ta_only:
        assert args.human_only and args.time_gru and args.all_uv and args.joint and args.variant=='B'
        assert args.direct_wm and args.direction=='reverse' and meta['encoder_step']==0
        assert not any((args.generated_local,args.local_joint,args.gru_only,args.gru_aux,args.action_only))
        config.update(ta_only=True,time_dim=384,dynamics='none',source_dynamics=meta['dynamics'])
    if args.time_gru:
        assert (args.generated_local or args.ta_only) and args.time_ranking
        config.update(time_gru=True,time_gru_weight=1.,time_gru_target='detached_real_1_10')
    if args.generated_local:
        assert args.local_joint
        config.update(generated_local=True,generated_local_weight=.2)
    if args.local_joint:
        assert args.gru_only and args.joint and args.variant=='C' and args.all_uv and meta['encoder_step']==0
        assert not (args.no_dyn_history or args.branch_encoder or args.action_only or args.isolate_wm)
        config.update(local_joint=True,local_weight=.2)
    if args.branch_encoder:
        assert args.no_dyn_history and args.variant=='C' and not args.isolate_wm and not args.action_only
        encoder.branch_encoder=True
        config.update(branch_encoder=True,branch_encoder_objective='5step_8way_ce')
    if args.no_dyn_history:
        assert args.gru_only
        config['no_dyn_history']=True
    if args.gru_only:
        assert args.all_uv and args.joint and args.time_ranking and args.direct_wm and not args.gru_aux
        assert args.variant in ('C','D')
        config.update(gru_only=True,source_dynamics=meta['dynamics'],dynamics='gru',
                      generated_rank_weight=args.weights[2] if args.variant=='D' else 0.,
                      isolate_wm=args.isolate_wm,gru_real_weight=1.,gru_horizon5=.5,gru_horizon10=1.,
                      gru_rank=.1,gru_direction=.1,gru_branch=.2)
    if args.human_only:
        assert args.ta_only or (args.time_gru and args.gru_only and args.generated_local)
        config.update(human_only=True,branch_weight=0.,gru_branch=0.,local_negatives=0 if args.ta_only else 3)
    if args.gru_aux:
        assert args.isolate_wm and args.all_uv and args.variant=='C'
        config.update(gru_aux=True,gru_generated_weight=1.,gru_real_weight=1.)
    if args.isolate_wm:
        if not (args.joint and args.time_ranking and args.direction=='reverse' and args.variant in ('C','D')):
            raise ValueError('Isolation requires joint reverse C/D with time ranking')
        config.update(isolate_wm=True,generated_rank_weight=args.weights[2] if args.variant=='D' else 0.)
    if args.time_ranking:
        from axes_temporal_rank import SCALE
        if not args.joint:
            raise ValueError('Time ranking requires encoder training')
        encoder.time_ranking=True
        config.update(time_ranking=True,rank_scale=SCALE,rank_weight=.3,absolute_order_weight=0.)
    if args.direct_wm:
        if args.direction not in ('reverse', 'forward'):
            raise ValueError('Direct prediction requires the reverse bridge')
        config.update(direct_wm=True)
    if args.direction == 'shared':
        config.update(direction='shared', meet_weight=1., paired_noise=True)
    with exclusive(root/'lock'):
        torch.manual_seed(args.seed)
        model_cls = {'shared': SharedWM, 'forward': ForwardWM, 'reverse': ReverseWM}[args.direction]
        if args.ta_only:
            from axes_ta import TAWM,remove_d
            remove_d(encoder)
            model_cls=TAWM
        if args.action_only:
            from axes_reverse_wm import ActionWM
            assert args.gru_only and args.direct_wm and args.time_ranking and args.variant=='C' and not args.isolate_wm
            config.update(action_only=True,action_base_norm='layernorm128',generated_gru_midpoint='detached_real')
            model_cls = ActionWM
        model = model_cls(encoder, args.variant, args.weights).cuda()
        model.goal_history = config["goal_history"]
        model.bridge.reverse.direct_prediction = args.direct_wm
        model.joint = args.joint
        model.isolate_wm = args.isolate_wm
        if args.gru_only:
            from axes_gru_joint import replace_dynamics,real_loss
            replace_dynamics(encoder,no_dyn_history=args.no_dyn_history)
            encoder.cuda()
        if args.gru_aux:
            from axes_gru_joint import Dynamics,real_loss
            encoder.long_gru=Dynamics().cuda()
        if args.joint:
            model.encoder.requires_grad_(True)
            if args.time_ranking:
                encoder.time.requires_grad_(False)
            branches = None if args.human_only else Branches()
        if args.local_joint:
            from axes_local_joint import auxiliary
            model.local_head=torch.nn.Sequential(torch.nn.Linear(528,256),torch.nn.GELU(),torch.nn.Linear(256,128),torch.nn.GELU(),torch.nn.Linear(128,1)).cuda()
        if args.time_gru:
            from axes_tgru import TimeGRU,time_prediction
            model.tgru=TimeGRU(getattr(encoder,"time_dim",128)).cuda()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr)
        best, best_step = float('inf'), 0
        best_path = root/'best.pt'
        if best_path.exists():
            saved = torch.load(best_path, map_location='cpu', mmap=True, weights_only=True)
            assert saved['config'] == config
            best, best_step = saved['best'], saved['step']
            del saved
        start, rid = 0, None
        path = root/'resume.pt'
        if not path.exists() and (root/'previous.pt').exists():
            os.link(root/'previous.pt',path)
        if path.exists():
            try:
                ck = torch.load(path, map_location='cpu', weights_only=True)
            except Exception:
                ck = torch.load(root/'previous.pt', map_location='cpu', weights_only=True)
                path.rename(root/f'damaged-{time.time_ns()}.pt')
            if args.joint:
                encoder.load_state_dict(ck['encoder'])
            if ck['config'] != config:
                raise ValueError('Different run settings. Choose another --output directory.')
            model.bridge.load_state_dict(ck['bridge'])
            if args.local_joint: model.local_head.load_state_dict(ck['local_head'])
            if args.time_gru: model.tgru.load_state_dict(ck['tgru'])
            opt.load_state_dict(ck['opt'])
            start, rid = ck['step'], ck['run']
            torch.cuda.set_rng_state(ck['rng'])
            if start == args.steps:
                write(root/'done.json', dict(step=start, run=rid,best=best,best_step=best_step))
                return
        dev = data('dev')
        if args.all_uv:
            from axes_uv_data import batches
            stream = batches(start,args)
        else:
            tr = data('train')
            indices = np.random.default_rng(args.seed).integers(len(tr[0]), size=(args.steps,args.batch))
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment('Doom-E1-human-play-fixed10')
        prefix = 'scratch-' if meta['encoder_step']==0 else ('joint-r5k-' if args.joint else 'frozen-r5k-')
        name = prefix + f"c4-{args.direction}-{meta['dynamics']}-{args.variant}-s{args.seed}"
        if args.archive:
            name += f'-to{args.steps}'
        if args.time_ranking:
            name+='-time-rank'
        if args.direct_wm:
            name+="-direct-wm"
        if args.all_uv: name += "-all-uv"
        if args.isolate_wm: name += "-wm-only-grad"
        if args.gru_only: name=name.replace('-residual-', '-gru-')+f"-rank{config['generated_rank_weight']:g}"
        if args.action_only: name += '-A128-LN'
        if args.local_joint: name += '-local-joint'
        if args.generated_local: name += "-gen-local-wm-only"
        if args.time_gru: name += "-T-GRU"
        if args.branch_encoder: name += "-branch-ce-encoder"
        if args.no_dyn_history: name += "-no-dyn-history"
        if args.gru_aux: name += "-gru-aux"
        if args.human_only: name += "-human-only-B-T384" if args.ta_only else "-human-only-A"
        if not model.goal_history: name += "-visual-goal"
        with mlflow.start_run(run_id=rid, run_name=name) as run:
            rid = run.info.run_id
            mlflow.log_params(config)
            if args.archive and (args.output/'source_run').exists():
                mlflow.log_param('continued_from', (args.output/'source_run').read_text().strip())
                print('resumed',start,'AdamW step',next(iter(opt.state.values()))['step'],flush=True)
            write(root/'config.json', dict(**config, encoder=str(args.encoder.resolve()), run=rid))
            for step in range(start+1, args.steps+1):
                model.train()
                frames, actions = next(stream) if args.all_uv else batch(tr, indices[step-1])
                with torch.autocast('cuda', torch.bfloat16):
                    if args.joint:
                        z, g = training_states(encoder, frames, actions, model.goal_history)
                        aux, enc_metrics = encoder.latent_objective(z, g, actions)
                        if args.human_only:
                            fork_batch=None
                        elif args.gru_only:
                            fork_batch=branches.get(args.seed,step,full_history=True)
                        elif args.gru_aux:
                            fork_batch=branches.get(args.seed,step,full_history=True)
                            branch,acc=encoder.branch_loss(*fork_batch[:2],fork_batch[2][:,:,4:])
                        else:
                            branch, acc = encoder.branch_loss(*branches.get(args.seed, step))
                    else:
                        z = model.encode(frames, actions)
                opt.zero_grad(set_to_none=True)
                if args.generated_local:
                    replay=torch.Generator(device=z.device).set_state(torch.cuda.get_rng_state(z.device))
                loss, metrics = model.objective(z, actions)
                if args.generated_local:
                    from axes_local_joint import generated_local_loss
                    reg,score=generated_local_loss(model,z,replay)
                    if step==start+1:
                        grads=torch.autograd.grad(reg,params,allow_unused=True,retain_graph=True)
                        allowed=set(model.bridge.parameters())
                        assert all(g is None for p,g in zip(params,grads) if p not in allowed)
                        norm=sum(g.square().sum() for g in grads if g is not None).sqrt()
                        assert torch.isfinite(norm) and norm>0
                        print('generated local WM gradient norm',float(norm),'other gradients absent',flush=True)
                    loss=loss+config['generated_local_weight']*reg
                    metrics.update(generated_local=reg.detach(),generated_score=score.detach())
                if args.isolate_wm and step == start+1:
                    enc_params=[p for p in encoder.parameters() if p.requires_grad]
                    grads=torch.autograd.grad(loss, enc_params, allow_unused=True, retain_graph=True)
                    assert all(g is None for g in grads)
                    print('Verified WM loss disconnected from encoder, readout and Dynamics',flush=True)
                if args.joint:
                    if args.gru_aux or args.gru_only or args.ta_only:
                        if not args.ta_only:
                            stats=real_loss(encoder,z,actions,fork_batch)
                        if args.branch_encoder and step==start+1:
                            grads=torch.autograd.grad(stats[-1],(encoder.vit.patch_embed.weight,encoder.q,encoder.out[2][0].weight),retain_graph=True)
                            norms=torch.stack([grads[0].norm(),grads[1][:,5].norm(),grads[2].norm()])
                            print('branch CE gradients ViT, D query, D projection',norms.tolist(),flush=True)
                            assert torch.isfinite(norms).all() and (norms>0).all()
                        if args.local_joint:
                            local,wins=auxiliary(encoder,model.local_head,z,actions,fork_batch)
                            if step==start+1:
                                gs=torch.autograd.grad(local,(encoder.vit.patch_embed.weight,encoder.q,model.local_head[0].weight),retain_graph=True)
                                norms=torch.stack([gs[0].norm(),gs[1][:,5].norm(),gs[2].norm()])
                                print('local gradients ViT D head',norms.tolist(),flush=True)
                                assert torch.isfinite(norms).all() and (norms>0).all()
                            aux=aux+config['local_weight']*local
                            metrics.update(local_loss=local.detach(),local_win=wins.mean())
                            if fork_batch is not None: metrics.update(local_fork_win=wins[-1])
                        if args.time_gru:
                            t_loss,t_stats=time_prediction(model.tgru,z,actions)
                            if step==start+1:
                                gz,gq,gv,gr=torch.autograd.grad(t_loss,(z,encoder.q,encoder.vit.patch_embed.weight,model.tgru.gru.weight_ih_l0),retain_graph=True)
                                assert not gz[:,1:].count_nonzero()
                                norms=torch.stack([gq[:,0].norm(),gv.norm(),gr.norm()])
                                assert (norms>0).all() and torch.isfinite(norms).all()
                                print('T query, ViT, GRU gradient norms',norms.tolist(),'future target detached',flush=True)
                            aux=aux+config['time_gru_weight']*t_loss
                            metrics.update(t_stats)
                        if not args.ta_only:
                            aux=aux+stats[0]
                            metrics.update(zip(('gru_total','gru5','gru10','gru_direction','gru_rank','gru_branch'),stats.detach()))
                    loss = loss + aux
                    if not (args.gru_only or args.ta_only):
                        loss=loss+.2*branch
                        metrics.update(branch_acc1=acc[0],branch_acc5=acc[1],branch=branch.detach())
                    if args.time_ranking:
                        metrics.update(real_time=enc_metrics['time'].detach(),real_time_rank_acc=enc_metrics['rank_acc'])
                    metrics.update(c4=aux.detach(),total=loss.detach())
                loss.backward()
                if step == start+1:
                    assert (encoder.vit.patch_embed.weight.grad is not None) == args.joint
                    if args.joint:
                        for name, module in [('vit',encoder.vit),('readout',encoder.readout),('tgru',model.tgru) if args.ta_only else ('dynamics',encoder.long_gru if args.gru_only else encoder.dyn),('wm',model.bridge)]:
                            print('gradient',name,float(sum(p.grad.square().sum() for p in module.parameters() if p.grad is not None).sqrt()),flush=True)
                        print('query gradients',encoder.q.grad.norm(dim=-1).tolist(),flush=True)
                # Separate norm limits prevent WM errors scaling the encoder update.
                groups = (model.bridge.parameters(),encoder.parameters()) if args.isolate_wm else (params,)
                for group in groups:
                    torch.nn.utils.clip_grad_norm_(group, 1., error_if_nonfinite=True)
                opt.step()
                if step in (1,args.steps) or step%50 == 0:
                    values = {'train_'+k:float(v) for k,v in metrics.items()}
                    if step in (1,args.steps) or step%250 == 0:
                        values.update(validate(model, dev, args.batch))
                        val = values['val_loss']
                        if not math.isfinite(val):
                            raise FloatingPointError('invalid validation loss')
                        state = dict(config=config, bridge=model.bridge.state_dict(),step=step,run=rid)
                        if args.joint:
                            state['encoder'] = encoder.state_dict()
                        if args.time_gru: state['tgru']=model.tgru.state_dict()
                        if args.local_joint: state['local_head']=model.local_head.state_dict()
                        if val < best:
                            best, best_step = val, step
                            save(dict(**state,best=best,metrics=values),best_path)
                        save(dict(**state, opt=opt.state_dict(), rng=torch.cuda.get_rng_state()),root/'next.pt')
                        if path.exists():
                            path.replace(root/'previous.pt')
                        (root/'next.pt').replace(path)
                        if args.archive:
                            snapshot = root/f'step{step}.pt'
                            if step%10000 and not args.all_uv:
                                save(dict(**state,metrics=values),snapshot)
                            elif step%10000 == 0 and not snapshot.exists():
                                os.link(path,snapshot)
                    values.update(best=best,best_step=best_step)
                    mlflow.log_metrics(values, step)
                    write(root/'progress.json', dict(step=step,run=rid,stamp=time.time(),pid=os.getpid(),**values))
                    print(step,values,flush=True)
            write(root/'done.json',dict(step=args.steps,run=rid,best=best,best_step=best_step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ta-only',action='store_true')
    parser.add_argument('--human-only',action='store_true')
    parser.add_argument('--direct-wm',action='store_true')
    parser.add_argument('--time-ranking',action='store_true')
    parser.add_argument('--archive',action='store_true')
    parser.add_argument('--joint',action='store_true')
    parser.add_argument('--encoder', type=Path, required=True, help='C4 training checkpoint')
    parser.add_argument('--variant', choices=list('ABCD'), required=True)
    parser.add_argument('--direction', choices=['reverse', 'shared', 'forward'], default='reverse')
    parser.add_argument('--no-goal-history', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-dyn-history',action='store_true')
    parser.add_argument('--time-gru',action='store_true')
    parser.add_argument('--generated-local',action='store_true')
    parser.add_argument('--local-joint',action='store_true')
    parser.add_argument('--branch-encoder',action='store_true')
    parser.add_argument('--gru-only',action='store_true')
    parser.add_argument('--action-only',action='store_true')
    parser.add_argument('--gru-aux',action='store_true')
    parser.add_argument('--isolate-wm',action='store_true')
    parser.add_argument('--all-uv',action='store_true')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weights', type=float, nargs=3, default=[1.,1.,.1],
                        metavar=('ACTION','TRANSITION','TIME'))
    parser.add_argument('--tracking-uri', default='http://127.0.0.1:5000')
    args = parser.parse_args()
    if min(args.steps,args.batch) < 1 or args.lr <= 0:
        parser.error('steps, batch and lr must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args)
