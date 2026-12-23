"""Forward prediction of observed T from the full start and executed commands."""
from torch import nn
from torch.nn import functional as F
from axes_c4 import normalize

class TimeGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Linear(512,256)
        self.gru=nn.GRU(16,256,batch_first=True)
        self.head=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,128))
    def forward(self,z,a):
        h,_=self.gru(a,self.init(z).unsqueeze(0))
        return self.head(h)+z[:,None,:128]


def time_prediction(net,z,actions):
    target=z[:,1:,:128].detach().float()
    a=normalize(actions[:,4:14])
    start=z[:,0].float()
    pred=net(start,a)
    loss=F.mse_loss(pred,target)
    stats={'tgru_mse':loss.detach()}
    if not net.training:
        stats.update(tgru_static=(start[:,None,:128]-target).square().mean(),
                     tgru_swap=F.mse_loss(net(start,a.roll(1,0)),target),
                     tgru_end=F.mse_loss(pred[:,-1],target[:,-1]))
    return loss,stats
