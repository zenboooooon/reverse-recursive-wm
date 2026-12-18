"""Reference upper architecture. No optimizer or training side effects."""
import torch
from torch import nn


def tokens(states, starts, context=64):
    # Single trajectory [T,D]. Left padding remains masked after pooling.
    ends = starts[:,None] - 10*torch.arange(context-1,-1,-1,device=states.device)
    idx = ends[:,:,None] + torch.arange(-10,1,device=states.device)
    return states[idx.clamp_min(0)].float(), ends >= 0


class Upper(nn.Module):
    def __init__(self, dim, width=128, context=64):
        super().__init__()
        self.context = context
        self.pool = nn.Linear(11*dim, width)
        self.pos = nn.Parameter(torch.randn(1,context,width)*.02)
        layer = nn.TransformerEncoderLayer(width,4,4*width,0.,'gelu',batch_first=True)
        self.history = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.goal = nn.Linear(dim,width)
        self.time = nn.Linear(2,width)
        self.reverse = nn.TransformerEncoderLayer(width,4,2*width,0.,'gelu',batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,dim))

    def forward(self, windows, valid, current, remote, h):
        # Move real tokens to the left to avoid all-masked attention rows.
        n = valid.long().sum(1)
        j = torch.arange(self.context,device=windows.device)[None,:]
        ix = (j+self.context-n[:,None]).clamp_max(self.context-1)
        x = self.pool(windows.flatten(2)) + self.pos
        x = x.gather(1,ix[:,:,None].expand_as(x))
        x = self.history(x,mask=j.T<j,src_key_padding_mask=j>=n[:,None])
        anchor = x[torch.arange(len(x),device=x.device),n-1] + self.goal(current)
        previous = [anchor,self.goal(remote)]
        pred = []
        h = h.float().reshape(-1)
        last = h
        for step in range(1,10):
            d = h-(h-10)*(step/9)
            q = anchor+self.time(torch.stack([h/1000,d/last],dim=1))
            hidden = self.reverse(torch.stack(previous+[q],dim=1))[:,-1]
            g = current+self.out(hidden)
            pred.append(g)
            previous.append(self.goal(g))
            last = d
        return torch.stack(pred,dim=1)


class FrozenUpper:
    """Single-environment adapter for protocol.episode."""

    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def __call__(self, states, current, goal, horizon):
        if len(states) != 1:
            raise ValueError('Expected a single episode')
        history = torch.as_tensor(states[0], device=self.device)
        starts = torch.tensor([len(history)-1], device=self.device)
        windows, valid = tokens(history, starts, self.model.context)
        out = self.model(windows, valid, torch.as_tensor(current, device=self.device),
                         torch.as_tensor(goal, device=self.device),
                         torch.tensor([horizon], device=self.device))
        return out[:, -1].float().cpu().numpy()
