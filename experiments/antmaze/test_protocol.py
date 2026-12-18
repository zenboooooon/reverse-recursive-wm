import unittest
from types import SimpleNamespace
import numpy as np
from protocol import targets, time_inputs, history, goal_input, episode, check_lower


class Dummy:
    action_space = SimpleNamespace(low=-1, high=1, seed=lambda _: None)
    def reset(self, **kwargs):
        self.t = 0
        self.x = np.zeros((64,64,3), np.uint8)
        return self.x, {'goal': self.x.copy()}
    def step(self, a):
        self.t += 1
        return self.x, 0, False, self.t == 23, {'success':0}
    def encode(self, *inputs):
        return np.zeros((1,32), np.float32)
    def select(self, *args):
        return np.zeros((1,10,8), np.float32)


class Test(unittest.TestCase):
    def test_schedule(self):
        rng = np.random.default_rng(17)
        for t in range(981):
            for mode in ('fixed','random'):
                h, idx = targets(t,1000,mode,rng)
                self.assertTrue(h == 1000-t if mode=='fixed' else 20<=h<=min(200,1000-t))
                self.assertTrue(t+h>idx[0] and (np.diff(idx)<0).all() and idx[-1]==t+10)
                self.assertAlmostEqual(h*time_inputs(h)[:,1].prod(),10,places=4)
    def test_masks(self):
        x = np.arange(6,dtype=np.uint8)[:,None,None,None]*np.ones((6,64,64,3),np.uint8)
        a = np.arange(5)[:,None]*np.ones((5,8))
        for t in range(6):
            frames, acts, valid, known = history(x,a,t)
            self.assertEqual(valid.sum(), min(t+1,4))
            self.assertEqual(known.sum(), min(t,4))
            np.testing.assert_array_equal(acts[known][:,0],np.arange(max(0,t-4),t))
        frames, acts, valid, known = goal_input(x)
        self.assertTrue(valid.all() and not known.any() and not acts.any())
        np.testing.assert_array_equal(frames[:,-1], x)
    def test_execution(self):
        d = Dummy()
        check_lower(d,32)
        for k in (5,10):
            calls = []
            def plan(states, current, goal, h):
                calls.append(states.shape[1]-1)
                return goal
            result = episode(d,d,plan,1,17,k)
            self.assertEqual(calls,list(range(0,23,k)))
            self.assertEqual(result['steps'],23)


if __name__ == '__main__':
    unittest.main()
