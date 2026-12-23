"""Doom wire format, split integrity and the single-image planning boundary."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import MODELS, Config, data
from .common import decode_actions, encode_actions, pack_wire, quantize


class CodecTests(unittest.TestCase):
    def test_limits_rounding_and_longtics(self):
        native = torch.tensor([[-128, 128, -32768, 0], [127, -127, 32768, 3],
                               [21, -13, -129, 4], [-17, 9, 127, 63]])
        encoded = encode_actions(native)
        # The training input preserves a longtic turn until execution projection.
        self.assertEqual(encoded.view(4, 9)[2, 2].item(), -129 / 32768)
        expected = torch.tensor([[-127, 127, -32768, 0], [127, -127, 32512, 3],
                                 [21, -13, -256, 4], [-17, 9, 0, 63]], dtype=torch.int32)
        torch.testing.assert_close(decode_actions(encoded), expected)
        projected = quantize(encoded)
        torch.testing.assert_close(projected, encode_actions(expected))
        torch.testing.assert_close(quantize(projected), projected)

    def test_button_threshold_and_weapon_change(self):
        tics = torch.zeros(4, 9)
        tics[:, 3:] = torch.tensor([[.5, .49, .49, 1, 1, 1], [0, 1, .5, 1, 1, 1],
                                    [1, 1, 0, 0, 1, 0], [0, 0, 1, 0, 1, 0]])
        flags = decode_actions(tics.flatten())[:, 3].tolist()
        self.assertEqual(flags, [1, 62, 3, 20])

    def test_independent_tics_and_v109_layout(self):
        native = torch.zeros(2, 10, 4, 4, dtype=torch.int32)
        native[0, 0] = torch.tensor([[-127, 127, -32768, 63], [127, -127, 32512, 3],
                                     [50, -40, -256, 1], [-50, 40, 256, 2]])
        native[1, -1, -1] = torch.tensor([0, 0, -512, 4])
        actions = encode_actions(native)
        first = bytes.fromhex("81 7f 80 3f  7f 81 7f 03  32 d8 ff 01  ce 28 01 02")
        self.assertEqual(pack_wire(actions), [first + bytes(144), bytes(156) + b"\x00\x00\xfe\x04"])
        with self.assertRaises(ValueError):
            pack_wire(actions[:, :5])

    def test_straight_through_keeps_executable_values(self):
        raw = torch.linspace(-1.3, 1.3, 36, requires_grad=True)
        passed = quantize(raw, straight_through=True)
        torch.testing.assert_close(passed, quantize(raw))
        (grad,) = torch.autograd.grad(passed.sum(), raw)
        torch.testing.assert_close(grad, torch.ones_like(raw))


class DataTests(unittest.TestCase):
    def test_disjoint_sessions_and_demo_files(self):
        train = dict(id="a", session="first", demo_sha256="abc", frames=90,
                     incoming_command_offset=2, category="UV Max", split="train")
        held = dict(train, id="b", session="second", demo_sha256="def", split="test")
        data.check_split([train], [train, held])
        for field in ("session", "demo_sha256"):
            for split in ("dev", "test"):
                overlap = dict(held, split=split, **{field: train[field]})
                with self.subTest(field=field, split=split), self.assertRaises(ValueError):
                    data.check_split([train], [train, overlap])
        for rows, catalog in [([train] * 2, [train]), ([train], [train] * 2),
                              ([dict(train, frames=89)], [train]),
                              ([dict(train, incoming_command_offset=3)], [train])]:
            with self.assertRaises(ValueError):
                data.check_split(rows, catalog)

    def test_main_and_branch_alignment(self):
        for horizon, channels in ((10, 3), (5, 5)):
            n = 4 + horizon
            frames = np.arange(2*n*channels, dtype=np.uint8).reshape(2, n, channels, 1, 1)
            native = np.zeros((2, n, 4, 4), np.int32)
            native[..., 0] = np.arange(2*n*4).reshape(2, n, 4)
            batch = data.make_batch(frames, native, "cpu")
            images = torch.from_numpy(frames).float() / 255
            actions = encode_actions(torch.from_numpy(native))
            torch.testing.assert_close(batch.inputs.frames, images[:, :4])
            torch.testing.assert_close(batch.inputs.goal, images[:, -1])
            torch.testing.assert_close(batch.inputs.past, actions[:, :4])
            torch.testing.assert_close(batch.future, images[:, 4:])
            torch.testing.assert_close(batch.actions, actions[:, 4:])
            batch.future.zero_()
            batch.actions.zero_()
            torch.testing.assert_close(batch.inputs.goal, images[:, -1])
            torch.testing.assert_close(batch.inputs.past, actions[:, :4])
            with self.assertRaises(ValueError):
                data.make_batch(frames, native[:, :-1], "cpu")

    @torch.no_grad()
    def test_no_intermediate_images_or_future_commands_reach_any_planner(self):
        # Substitute only storage and decompression. Exercise the real history
        # alignment, validity checks, tick selection and goal construction.
        uv = data.UVData.__new__(data.UVData)
        uv.cfg = Config(dim=32)
        uv.catalog = {"a": {"frames": 64}, "b": {"frames": 64}}
        frames = np.arange(64, dtype=np.uint8)[:, None, None, None] * np.ones((1, 3, 32, 32), np.uint8)
        native = np.zeros((64, 4), np.int32)
        native[:, 0] = np.arange(64)
        valid = np.ones(64, bool)
        uv._bank = lambda key: (key, frames)
        uv._commands = lambda key: (native, valid)
        accessed = []

        def read(key, pixels, ticks, channels):
            accessed.extend((key, int(t)) for t in ticks)
            return pixels[ticks, :channels]

        with patch.object(data, "_decode", read):
            original = uv.observation("a", 19, "cpu")
            frames[20:59] = 255
            native[20:] = -1
            valid[20:] = False
            changed = uv.observation("a", 19, "cpu")
            self.assertEqual(accessed, [("a", t) for t in (7, 11, 15, 19, 59)] * 2)
            swapped = uv.observation("a", 19, "cpu", goal_site=("b", 20))
            self.assertEqual(accessed[-1], ("b", 60))
            torch.testing.assert_close(swapped.past, original.past)
            self.assertFalse(torch.equal(swapped.goal, original.goal))
        self.assertEqual(original.goal.shape, (1, 3, 32, 32))
        self.assertEqual(decode_actions(original.past)[0, ..., 0].flatten().tolist(), list(range(4, 20)))
        for field in ("frames", "past", "goal"):
            torch.testing.assert_close(getattr(original, field), getattr(changed, field))
        self.assertEqual(set(MODELS), {"lewm", "actswm", "lewam", "injepa"})
        for name, cls in MODELS.items():
            with self.subTest(model=name):
                torch.manual_seed(17)
                model = cls(uv.cfg).eval()
                first = model.plan(original, 2, torch.Generator().manual_seed(41))
                second = model.plan(changed, 2, torch.Generator().manual_seed(41))
                torch.testing.assert_close(first.actions, second.actions, rtol=0, atol=0)
                torch.testing.assert_close(first.costs, second.costs, rtol=0, atol=0)
