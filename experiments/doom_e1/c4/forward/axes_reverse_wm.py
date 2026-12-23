"""C4-conditioned reverse diffusion. Each command contains four native tics."""
from pathlib import Path
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from axes_c4 import Model, normalize
from reverse_transformer import ReverseTransformerWM
from e1_reverse_step_diffusion import DELTA, STEPS, HIDDEN, SCALE


def load_encoder(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        stream.seek(0)
        ck = torch.load(stream, map_location='cpu', weights_only=True)
    mode = ck.get('mode', 'direct')  # original C4 checkpoints predate residual mode
    if ck['kind'] != 'C4' or mode not in ('direct', 'residual'):
        raise ValueError('Expected a C4 training checkpoint')
    encoder = Model('C4', [ck['model'][f'v{i}'].tolist() for i in range(4)])
    encoder.load_state_dict(ck['model'], strict=True)
    encoder.residual = mode == 'residual'
    meta = dict(encoder_sha256=digest.hexdigest(), encoder_step=ck['step'],
                encoder_seed=ck['seed'], dynamics=mode)
    return encoder.requires_grad_(False).eval(), meta


def compact(z):
    # T, newest of the four action slots, D
    return torch.cat((z[..., :128], z[..., 224:]), -1)


class Bridge(nn.Module):
    compact = staticmethod(compact)
    def __init__(self):
        super().__init__()
        self.reverse = ReverseTransformerWM(416, range(90, 0, -10))
        self.endpoint = nn.Linear(512, 416, bias=False)
        self.time = nn.Embedding(STEPS + 1, 416)
        self.denoiser = nn.Sequential(nn.Linear(832, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 416))

    def velocity(self, base, x, t):
        return self.denoiser(torch.cat((base, x + self.time(t)), -1)).float()

    def denoise(self, base, x):
        for j in range(STEPS, 0, -1):
            v = self.velocity(base, x, self.time.weight.new_tensor(j, dtype=torch.long))
            x = math.cos(DELTA) * x - math.sin(DELTA) * v
        return base + SCALE * x

    @staticmethod
    def check(start, goal, temperature):
        if temperature < 0 or not math.isfinite(temperature):
            raise ValueError('Expected finite nonnegative temperature')
        if start.shape != goal.shape or start.ndim != 2 or start.size(-1) != 512:
            raise ValueError('Both endpoints must be [batch,512] with full history')

    def forward(self, start, goal, temperature=1., rng=None):
        self.check(start, goal, temperature)
        # Keep the interpolation in physical C4 coordinates. Inject all endpoint
        # features into the attention tokens only, including the three older slots.
        history = [self.compact(goal)]
        bases = []
        s = self.compact(start)
        context = [s + self.endpoint(start), history[0] + self.endpoint(goal)]
        for i, fraction in enumerate(self.reverse.fractions):
            tokens = torch.stack(context + history[1:], 1) + self.reverse.position[:i+2]
            prediction = self.reverse.correction_from_tokens(tokens).float()
            base = prediction if self.reverse.direct_prediction else torch.lerp(s, history[-1], fraction) + prediction
            bases.append(base)
            x = torch.randn(base.shape, device=s.device, generator=rng) * math.sqrt(temperature)
            history.append(self.denoise(base, x))
        return torch.stack([s, *reversed(history)], 1), torch.stack(bases[::-1], 1)

    def diffusion_loss(self, base, target, rng, paired=False):
        residual = (target - base).detach() / SCALE
        shape = residual[:len(residual)//2].shape if paired else residual.shape
        t = torch.randint(1, STEPS + 1, shape[:-1], device=base.device, generator=rng)
        noise = torch.randn(shape, device=base.device, generator=rng)
        if paired:
            t = t.repeat(2, 1)
            noise = noise.repeat(2, 1, 1)
        angle = t.unsqueeze(-1) * DELTA
        c, s = angle.cos(), angle.sin()
        v = self.velocity(base, c * residual + s * noise, t)
        return SCALE**2 * F.mse_loss(v, c * noise - s * residual)


def fixed_forward(module, x):
    # Preserve the Jacobian wrt x without accumulating parameter gradients.
    params = {k: v.detach() for k,v in module.named_parameters()}
    return torch.func.functional_call(module, params, (x,))


class ReverseWM(nn.Module):
    ta_only = False
    action_only = False
    isolate_wm = False
    bridge_type = Bridge

    def __init__(self, encoder, variant, weights=(1., 1., .1)):
        super().__init__()
        if variant not in ('A', 'B', 'C', 'D'):
            raise ValueError(variant)
        self.encoder = encoder.requires_grad_(False).eval()
        self.bridge = self.bridge_type()
        self.joint = False
        self.variant = variant
        self.weights = weights

    def train(self, mode=True):
        super().train(mode)
        self.encoder.train(mode and self.joint)
        return self

    def encode(self, frames, actions):
        return self.encoder.encode(frames, actions)[0].float()

    def decode(self, path, straight_through=False, freeze_readout=False):
        e = self.encoder
        slots = path[:, 1:, -32:] if self.action_only or self.ta_only else path[:, 1:, 128:160]
        logits = (fixed_forward(e.readout, slots) if self.isolate_wm or freeze_readout else e.readout(slots)).float().unflatten(-1, (4, sum(e.sizes)))
        fields = logits.split(e.sizes, -1)
        commands = []
        for i, scores in enumerate(fields):
            v = getattr(e, f'v{i}').float()
            value = v[scores.argmax(-1)]
            if straight_through:
                soft = (scores.softmax(-1) * v).sum(-1)
                value = value + (soft - soft.detach())
            commands.append(value)
        return torch.stack(commands, -1), fields

    @torch.no_grad()
    def sample(self, start, goal, temperature=1., rng=None):
        path, _ = self.bridge(start, goal, temperature, rng)
        return path, self.decode(path)[0].long()

    target = staticmethod(compact)

    def training_path(self, z, rng):
        # Only endpoints enter sampling. The ten labels begin after four history actions.
        path, base = self.bridge(z[:, 0], z[:, 10], rng=rng)
        truth = self.target(z[:, 1:10]).detach()
        terms = {'diffusion': self.bridge.diffusion_loss(base, truth, rng)}
        return path, terms

    def objective(self, z, actions, rng=None):
        if self.isolate_wm:
            z = z.detach()
        path, terms = self.training_path(z, rng)
        truth = self.target(z[:, 1:10]).detach()
        for name, sl in ([('T',slice(384)),('A',slice(384,416))] if self.ta_only else [('A', slice(None))] if self.action_only else [('T', slice(128)), ('A', slice(128, 160)), ('D', slice(160, None))]):
            terms[name] = F.mse_loss(path[:, 1:10, sl], truth[..., sl])
        loss = sum(terms.values())
        e = self.encoder
        commands, fields = self.decode(path, straight_through=self.variant in ('C', 'D'))
        labels = actions[:, 4:14]
        # Step 10 is supplied, so its readout cannot train the bridge.
        ce = []
        for i, scores in enumerate(fields):
            v = getattr(e, f'v{i}')
            y = labels[:, :9, :, i].flatten().contiguous()
            ids = torch.searchsorted(v, y).clamp_max(len(v)-1)
            valid = v[ids] == y
            cost = F.cross_entropy(scores[:, :9].reshape(-1, len(v)), ids, reduction='none')
            ce.append((cost * valid).sum() / valid.sum().clamp_min(1))
        terms['action'] = torch.stack(ce).mean()
        d = z[..., 256:] if self.action_only else path[..., 160:]
        state, cmd = d[:, :-1], normalize(commands)
        if self.ta_only:
            assert self.variant == 'B'
        elif getattr(e,'gru_only',False):
            from axes_gru_joint import generated_loss
            if self.action_only:
                # Only the endpoints and detached real midpoint are used by this loss.
                d = torch.cat((d[:,:1],d[:,1:10].detach(),d[:,10:]),1)
            terms['transition']=generated_loss(e,d,cmd,self.isolate_wm)
        else:
            if self.isolate_wm:
                prediction = fixed_forward(e.dyn, torch.cat([state, cmd], -1)).float()
                if e.residual:
                    prediction = state + prediction
            else:
                prediction = e.advance(state, cmd)
            terms['transition'] = F.mse_loss(prediction, d[:, 1:])
            if hasattr(e,'long_gru'):
                from axes_gru_joint import generated_loss
                terms['gru_generated']=generated_loss(e,d,cmd)
                loss=loss+terms['gru_generated']
        if getattr(e,'time_ranking',False):
            from axes_temporal_rank import temporal_rank
            if not self.action_only:
                value,accuracy=temporal_rank(path,goal_only=True,width=getattr(e,"time_dim",128))
                terms['time']=value.mean()
                terms['time_rank_acc']=accuracy.mean()
            if not self.training:
                real,real_acc=temporal_rank(z,width=getattr(e,"time_dim",128))
                terms['real_time']=real.mean()
                terms['real_time_rank_acc']=real_acc.mean()
        else:
            diff = (path[:, 1:10, :128] - path[:, 10:, :128]).abs()
            scores = e.time(F.pad(diff, (0, 384)))
            remaining = torch.arange(8, -1, -1, device=z.device).expand(len(z), -1)
            terms['time'] = F.cross_entropy(scores.transpose(1, 2), remaining)
        for name, weight in zip(('action', 'transition', 'time'), self.weights[:'ABCD'.index(self.variant)]):
            loss = loss + weight * terms[name]
        exact = (commands.detach() == labels).flatten(2).all(-1).float()
        if not self.training:
            real = self.decode(self.target(z))[0]
            terms['real_exact'] = (real == labels).flatten(2).all(-1).float().mean()
            terms['step7_9_exact'] = exact[:,6:9].mean()
            terms['step10_exact'] = exact[:,9].mean()
            for name, block in zip('TAD',z.split((384,128) if self.ta_only else (128,128,256),-1)):
                terms['std_'+name] = block.flatten(0,1).std(0).mean()
        terms.update(loss=loss, first6_exact=exact[:, :6].mean(), last4_exact=exact[:, 6:].mean())
        return loss, {k: v.detach() for k, v in terms.items()}


class ActionBridge(Bridge):
    """Keep 416-wide attention tokens, diffuse only the four action slots."""
    def __init__(self):
        nn.Module.__init__(self)
        self.reverse = ReverseTransformerWM(416, range(90, 0, -10))
        self.endpoint = nn.Linear(512, 416, bias=False)
        self.time = nn.Embedding(STEPS + 1, 128)
        self.denoiser = nn.Sequential(nn.Linear(256, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 128))
        self.to_action = nn.Sequential(nn.Linear(416, 128), nn.LayerNorm(128, elementwise_affine=False))
        self.to_token = nn.Linear(128, 416)

    def forward(self, start, goal, temperature=1., rng=None):
        self.check(start, goal, temperature)
        context = [compact(z) + self.endpoint(z) for z in (start, goal)]
        history, bases = [], []
        for i in range(len(self.reverse.fractions)):
            tokens = torch.stack(context, 1) + self.reverse.position[:i+2]
            base = self.to_action(self.reverse.correction_from_tokens(tokens)).float()
            noise = torch.randn(base.shape, device=start.device, generator=rng)
            action = self.denoise(base, noise * math.sqrt(temperature))
            history.append(action)
            bases.append(base)
            context.append(self.to_token(action))
        return (torch.stack([start[:,128:256], *reversed(history), goal[:,128:256]], 1),
                torch.stack(bases[::-1], 1))


class ActionWM(ReverseWM):
    action_only = True
    bridge_type = ActionBridge

    @staticmethod
    def target(z):
        return z[...,128:256]
