import unittest
import torch
from lower_adapter import AntMazeWM, FrozenLower
from protocol import check_lower
from e1_reference import build


class LowerTest(unittest.TestCase):
    def test_history_and_selection(self):
        torch.manual_seed(17)
        model = AntMazeWM()
        lower = FrozenLower(model)
        check_lower(lower, 512)
        x = torch.zeros(2,4,64,64,3, dtype=torch.uint8)
        a = torch.zeros(2,4,8)
        a[1] = 1
        mask = torch.ones(2,4,dtype=torch.bool)
        z = model.latent(x,a,mask)
        torch.testing.assert_close(z[0,256:],z[1,256:])
        self.assertFalse(torch.allclose(z[0,128:256],z[1,128:256]))
        g = model.latent(x,a,~mask)
        torch.testing.assert_close(g[0],g[1])
        cmd, cost = lower.propose(z.numpy(), g.numpy(), 3, 42)
        chosen = lower.select(z.numpy(), g.numpy(), 3, 42)
        torch.testing.assert_close(torch.from_numpy(chosen),cmd[torch.arange(2),cost.argmin(1)])

    def test_loss_contract(self):
        m = AntMazeWM()
        z = torch.randn(2,11,512)
        b = torch.randn(1,8,2,256,requires_grad=True)
        loss, _ = m.loss(z,z,torch.randn(2,10,8),b,torch.randn(1,8,5,8))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(torch.autograd.grad(loss,b)[0][:,:,1].norm().item(),0)

    def test_reference(self):
        wm = build()
        self.assertIsNone(wm.encoder.dyn_history)
        self.assertTrue(wm.encoder.branch_encoder)
        self.assertTrue(wm.bridge.reverse.direct_prediction)

    def test_hierarchy(self):
        from upper import Upper, FrozenUpper
        from protocol import episode
        from test_protocol import Dummy
        upper = FrozenUpper(Upper(512, width=16, context=4))
        lower = FrozenLower(AntMazeWM())
        for k in (5,10):
            result = episode(Dummy(), lower, upper, 1, 17, k, candidates=2)
            self.assertEqual(result['plans'], (23+k-1)//k)
