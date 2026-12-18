import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from upper import Upper, tokens
from cache import encode_episode


class Test(unittest.TestCase):
    @torch.inference_mode()
    def test_causal(self):
        model = Upper(16,16,4).eval()
        states = torch.randn(50,16)
        starts = torch.tensor([0,5,15,30])
        x, mask = tokens(states,starts,4)
        self.assertEqual(mask.sum(1).tolist(),[1,1,2,4])
        args = torch.randn(4,16),torch.randn(4,16),torch.tensor([20,50,100,1000])
        y = model(x,mask,*args)
        self.assertEqual(y.shape,(4,9,16))
        self.assertTrue(torch.isfinite(y).all())
        states[16:] += 10
        torch.testing.assert_close(model(*tokens(states,starts,4),*args)[:3],y[:3])

    def test_cache(self):
        class Encoder:
            def encode(self, frames, incoming, valid, known):
                return np.stack([frames[:,-1,0,0,0],known.sum(1)],1).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ep.npz'
            encode_episode(Encoder(),np.zeros((1001,64,64,3),np.uint8),np.zeros((1001,8)),path,2)
            with np.load(path) as d:
                self.assertEqual(d['states'][-1,1],4)
                self.assertEqual(d['goals'][:,1].sum(),0)
