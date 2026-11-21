"""Check submission receipts and scheduler failure paths without network or real jobs."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dispatch_is as d


class DispatcherTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        state = root / "controller"
        state.mkdir()
        self.args = SimpleNamespace(remote_dir=root, remote_work=root / "runs/solo196_width512",
                                    state=state, host="offline", partition="a100_3g",
                                    gres="gpu:3g.40gb:1", qos="low")

    def test_lost_response_recovers_remote_receipt_without_duplicate_sbatch(self):
        a = self.args
        (a.state / "seed_29.ready").touch()
        log = a.remote_dir / "fake-submissions"
        fake = a.remote_dir / "sbatch"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$FAKE_LOG"\necho "12361;test"\n')
        fake.chmod(0o700)
        def offline(host, command, query=True):
            self.assertEqual(host, "offline")
            if command.startswith("squeue "):
                return ""
            env = dict(os.environ, FAKE_LOG=str(log), PATH=f"{a.remote_dir}:{os.environ['PATH']}")
            out = subprocess.check_output(["sh", "-c", command], text=True, env=env).strip()
            if "sbatch " in command:
                raise d.Retry("lost response after acceptance")
            return out
        with patch.object(d, "ssh", offline):
            with self.assertRaises(d.Retry):
                d.job_id(a, 29)
            self.assertEqual(d.job_id(a, 29), "12361")
            self.assertEqual(d.job_id(a, 29), "12361")
        self.assertEqual(len(log.read_text().splitlines()), 1)
        self.assertIn("--job-name=stk196-seed29 scripts/is-train.sbatch 29", log.read_text())

    def test_unacknowledged_lease_and_scheduler_failure_do_not_resubmit(self):
        a = self.args
        with patch.object(d, "ssh", return_value="") as ssh:
            with self.assertRaises(d.Retry):
                d.job_id(a, 29)
            self.assertFalse(any("sbatch " in str(call) for call in ssh.call_args_list))
        with patch.object(d, "queue", return_value={}):
            for state in ("PENDING", "REQUEUED", "RUNNING", "COMPLETED", "FAILED"):
                with self.subTest(state=state), patch.object(d, "ssh", return_value=
                        f"12361|stk196-seed29|{a.remote_dir}|{state}|0:0"):
                    if state == "FAILED":
                        with self.assertRaises(RuntimeError):
                            d.completed(a, 29, "12361")
                    else:
                        self.assertEqual(d.completed(a, 29, "12361"), state == "COMPLETED")

    def test_cpu_evaluation_requires_original_selected_checkpoint_and_gpu_validation(self):
        a = self.args
        root = a.remote_dir
        a.root, a.legacy_dir, a.train_python = root, root, Path("/unused-python")
        seed = 29
        dst = root / "labels_10/seed_29"
        dst.mkdir(parents=True)
        checkpoint = b"offline fixture"
        digest = hashlib.sha256(checkpoint).hexdigest()
        (dst / "policy.pt").write_bytes(checkpoint)
        (dst / "config.json").write_text(json.dumps(dict(arguments=dict(seed=seed, device="cuda"))))
        (dst / "training.json").write_text(json.dumps(dict(selected_inverse_update=100,
                                                          inverse_dev=[dict(step=100, loss=.1)])))
        (dst / "selected_validation.json").write_text(json.dumps(dict(device="cuda", checkpoint_sha256=digest,
                                                             update=100, losses=dict(action=.1))))
        (dst / "is-import.json").write_text(json.dumps(dict(job_id="12361", seed=seed, owner=d.OWNER,
                                                            checkpoint_sha256=digest, update=100)))
        d.save_ack(a.state / "seed_29.job", "12361")
        with patch.object(d.subprocess, "Popen") as start:
            d.start_evaluation(a, seed)
            cmd = list(map(str, start.call_args.args[0]))
            self.assertEqual(cmd[:3], ["nice", "-n", "15"])
            self.assertEqual(cmd[-2:], ["--eval-workers", "1"])
            self.assertEqual(start.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(start.call_args.kwargs["env"]["XDG_CACHE_HOME"], str(root / ".assets"))
            (dst / "policy.pt").write_bytes(b"corrupt checkpoint")
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                d.start_evaluation(a, seed)
            self.assertEqual(start.call_count, 1)
