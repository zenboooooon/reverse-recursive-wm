"""AntMaze port of the E1 no-D-history + branch discrimination model."""
import torch
from torch import nn
from torch.nn import functional as F

from axes_c4 import Model, ENC, mlp
from axes_gru import objective
from axes_gru_joint import replace_dynamics, generated_loss
from axes_reverse_wm import Bridge, compact
from axes_temporal_rank import temporal_rank


class AntMazeWM(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep 256 spatial tokens, four A slots, and the 416-wide reverse bridge.
        e = Model('C4', [[0]] * 4)
        self.encoder = e
        e.vit = ENC.SpatialViT(ENC.ModelConfig(image_size=64, channels=3, patch_size=4,
                                             width=512, spatial_layers=2, temporal_layers=2,
                                             history_actions=0))
        for i in range(4):
            delattr(e, f'v{i}')
        del e.sizes, e.time
        e.action = nn.Linear(16, 512, bias=False)
        e.idm = mlp(96, 384, 8)
        e.readout = mlp(32, 128, 8)
        replace_dynamics(e, no_dyn_history=True)
        self.bridge = Bridge()
        self.bridge.reverse.direct_prediction = True

    @staticmethod
    def commands(actions):
        return F.pad(actions, (0, 8))

    def latent(self, frames, incoming, known):
        # frames [B,4,64,64,3], incoming [B,4,8]. Unknown actions contribute zero.
        features = self.encoder.visual(frames.flatten(0, 1).permute(0, 3, 1, 2))
        padded = self.commands(incoming.masked_fill(~known[..., None], 0.))
        return self.encoder.fuse(features.unflatten(0, (len(frames), 4)), padded)[0]

    def decode(self, path):
        # The static goal's A slot cannot specify the final incoming action.
        # Use the same adjacent-state IDM at every transition.
        a = path[..., 128:160]
        x = torch.cat((a[:, :-1], a[:, 1:], a[:, 1:]-a[:, :-1]), -1)
        return self.encoder.idm(x).tanh()

    def loss(self, z, goals, actions, branch_d, branch_actions):
        """z, goals [B,11,512], actions [B,10,8], branch_d [N,8,2,256]
        and branch_actions [N,8,5,8]. Keep branch_d attached to the encoder.
        """
        if not branch_d.requires_grad and torch.is_grad_enabled():
            raise ValueError('Branch CE requires live encoder outputs')
        path, base = self.bridge(z[:, 0], goals[:, 10])
        target = compact(z[:, 1:10]).detach()
        pred = path[:, 1:10]
        terms = {'diffusion': self.bridge.diffusion_loss(base, target, None)}
        for name, part in [('T', slice(128)), ('A', slice(128,160)), ('D', slice(160,None))]:
            terms[name] = F.mse_loss(pred[..., part], target[..., part])
        cmd = self.decode(path)
        terms['action'] = F.mse_loss(cmd, actions)
        terms['transition'] = generated_loss(self.encoder, path[...,160:], self.commands(cmd), False)
        d = z[...,256:]
        real = torch.cat((d[:,:1], d[:,1:].detach()), 1)
        terms['gru'] = objective(self.encoder.long_gru, real, self.commands(actions),
                                 branch_d, self.commands(branch_actions))[0]
        terms['rank'] = .3 * temporal_rank(goals)[0].mean()
        terms['spread'] = (.5 - d.flatten(0,1).std(0)).relu().mean()
        terms['idm'] = .5 * sum(F.mse_loss(self.decode(compact(x)), actions) for x in (z, goals))
        slots = z[...,128:256].reshape(len(z),11,4,32)
        terms['history'] = .25 * F.mse_loss(self.encoder.readout(slots[:,1:,-1]).tanh(), actions)
        terms['overlap'] = .1 * F.mse_loss(slots[:,:-1,1:], slots[:,1:,:3])
        return sum(terms.values()), terms


class FrozenLower:
    def __init__(self, model, temperature=1.):
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.temperature = temperature

    @torch.inference_mode()
    def encode(self, frames, incoming, valid, has_action):
        inputs = [torch.as_tensor(x, device=self.device) for x in
                  (frames, incoming, valid & has_action)]
        return self.model.latent(*inputs).float().cpu().numpy()

    @torch.inference_mode()
    def propose(self, current, goal, candidates, seed):
        if candidates < 1:
            raise ValueError('Expected positive candidate count')
        rng = torch.Generator(device=self.device).manual_seed(seed)
        start, end = [torch.as_tensor(x, device=self.device).repeat_interleave(candidates, 0)
                      for x in (current, goal)]
        path, _ = self.model.bridge(start, end, self.temperature, rng)
        cmd = self.model.decode(path)
        pred = self.model.encoder.long_gru(start[:,256:], self.model.commands(cmd))[1][:,1]
        cost = (pred-end[:,256:]).square().mean(-1)
        if not torch.isfinite(cost).all():
            raise ValueError('Non-finite candidate scores')
        return cmd.reshape(len(current), candidates, 10, 8), cost.view(len(current), candidates)

    def select(self, current, goal, candidates, seed):
        cmd, cost = self.propose(current, goal, candidates, seed)
        return cmd[torch.arange(len(current), device=self.device), cost.argmin(1)].cpu().numpy()
