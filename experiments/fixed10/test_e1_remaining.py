import unittest
from unittest.mock import patch

import torch

from e1_fixed10 import HumanWM


class RemainingHorizonTest(unittest.TestCase):
    def test_reverse_calls_and_readout_length(self):
        torch.set_num_threads(1)
        model=HumanWM([[0,1]]*4, remaining_conditioned=True)
        images=torch.zeros(2,14,3,96,96,dtype=torch.uint8)
        actions=torch.zeros(2,14,4,4,dtype=torch.int32)
        for h in range(1,11):
            with self.subTest(h=h), patch.object(model.reverse,"predict_stage",wraps=model.reverse.predict_stage) as calls:
                loss,_=model.objective(images,actions,h)
                self.assertTrue(loss.isfinite())
                self.assertEqual(calls.call_count,h)
                calls.reset_mock()
                cmds,costs=model.propose(images[:1],actions[:1],torch.Generator().manual_seed(17),count=32,h=h)
                self.assertEqual(calls.call_count,h)
                self.assertEqual(cmds.shape,(32,h,4,4))
                self.assertTrue(costs.isfinite().all())
