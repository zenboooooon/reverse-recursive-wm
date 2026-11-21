"""Relocation and checkpoint recovery on a two-update, single-CPU-thread run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
import train_scratch_joint as joint


def write_dataset(root):
    rng = np.random.default_rng(0)
    for seed, split in enumerate(("train", "train", "dev")):
        episode = root / f"{split}_{seed}"
        episode.mkdir(parents=True)
        steps, size = 13, 16
        meta = dict(track="lighthouse", seed=seed, split=split, action_fields=train.ACTION_NAMES,
                    physics_hz=120, ticks_per_decision=12, steps=steps)
        (episode / "meta.json").write_text(json.dumps(meta))
        actions = rng.random((steps, 7), dtype=np.float32)
        np.savez(episode / "data.npz",
                 rgb=rng.integers(256, size=(steps + 1, size, size, 3), dtype=np.uint8),
                 depth=rng.random((steps + 1, size, size), dtype=np.float32),
                 actions=actions, tick_actions=np.repeat(actions, 12, axis=0),
                 progress_m=np.linspace(0, 10, steps + 1))
    splits = train.load_episodes(root, image_size=16)
    return {split: [ep.description for ep in episodes] for split, episodes in splits.items()}


class TrainingRecoveryTest(unittest.TestCase):
    def test_resume_after_moving_dataset_matches_uninterrupted_run(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            data = work / "input"
            recipe = work / "source.json"
            architecture = dict(width=8, spatial_layers=1, temporal_layers=1, wm_hidden=8, image_size=16)
            args = dict(wm_type="recursive", recurrent_steps=7, goal_steps=10, world_batch=2,
                        inverse_batch=2, reference_fraction=.5, threads=1, device="cpu")
            recipe.write_text(json.dumps(dict(architecture=architecture, arguments=args,
                                              episodes=write_dataset(data))))

            def fit(output_root, data_root):
                joint.fit(1, 17, 1., source_path=recipe, output_root=output_root, data_root=data_root,
                          label_seeds=[0], updates=2, validation_interval=1, resume_interval=1,
                          resumable=True, cpu_frame_bank=True)

            full, restart = work / "full", work / "restart"
            fit(full, data)
            save = joint.atomic_save

            def save_and_interrupt(path, state):
                save(path, state)
                if path.name == "resume.pt" and state["progress"][0] == 1:
                    raise InterruptedError("test interruption at the first durable checkpoint")

            with patch.object(joint, "atomic_save", side_effect=save_and_interrupt):
                with self.assertRaisesRegex(InterruptedError, "first durable checkpoint"):
                    fit(restart, data)
            seed_dir = Path("labels_1/seed_17")
            self.assertFalse((restart / seed_dir / "training.json").exists())
            new_data = work / "new_data_root"
            data.rename(new_data)
            fit(restart, new_data)

            def load(folder, filename):
                return torch.load(folder / seed_dir / filename, map_location="cpu", weights_only=True)

            for filename in ("policy.pt", "policy_final.pt"):
                first, restored = load(full, filename), load(restart, filename)
                self.assertEqual(first["inverse_update"], restored["inverse_update"])
                for key in ("model", "inverse"):
                    self.assertEqual(first[key].keys(), restored[key].keys())
                    for name in first[key]:
                        torch.testing.assert_close(first[key][name], restored[key][name], rtol=0, atol=0)
            history_path = seed_dir / "training.json"
            self.assertEqual(json.loads((full / history_path).read_text()),
                             json.loads((restart / history_path).read_text()))


if __name__ == "__main__":
    unittest.main()
