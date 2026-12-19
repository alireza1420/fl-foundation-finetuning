"""Synthetic, development-only RGB acquisition controls for CystoDS.

Import DevelopmentCorruptions; this module never opens an image or a mask.
Running it directly executes synthetic unit tests with no data files.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from types import MappingProxyType
import unittest

import numpy as np
from PIL import Image, ImageFilter

VERSION = "cystods-acquisition-controls-v1"
FAMILY_LEVELS = MappingProxyType({
    "motion": (3, 5, 9),            # odd centered discrete line-kernel samples
    "defocus": (0.8, 1.4, 2.2),    # Pillow Gaussian blur radius, pixels (proxy)
    "exposure": (0.08, 0.18, 0.28), # signed log RGB gain magnitude
    "color": (0.06, 0.12, 0.20),    # signed log R/B opponent gain magnitude
    "jpeg": (80, 55, 30),           # quality, fixed 4:2:0
})
CLEAN = ("clean", 0)
TRAIN = tuple((f, level) for f in ("motion", "exposure", "color", "jpeg") for level in (1, 2))
VALIDATION = (CLEAN,) + tuple((f, level) for f in FAMILY_LEVELS for level in (1, 2, 3))


def _digest(*parts: object) -> bytes:
    payload = json.dumps([VERSION, *parts], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).digest()


def _round_rgb(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def _motion(rgb, length, direction):
    """Average opposite integer offsets, centered on the unshifted frame."""
    dy, dx = ((0, 1), (1, 1), (1, 0), (1, -1))[direction]
    r = length // 2
    h, w, _ = rgb.shape
    padded = np.pad(rgb, ((r, r), (r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(rgb, dtype=np.uint16)
    for t in range(-r, r + 1):
        y, x = r + t * dy, r + t * dx
        out += padded[y:y+h, x:x+w]
    return _round_rgb(out / length)


def _apply(rgb, family, level, token):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 3:
        raise ValueError("RGB must be a uint8 HxWx3 ndarray with both dimensions >= 3.")
    sign = 1 if token[1] & 1 else -1
    if (family, level) == CLEAN:
        return rgb.copy()
    p = FAMILY_LEVELS[family][level - 1]
    if family == "motion":
        return _motion(rgb, p, token[0] % 4)
    if family == "defocus":
        return np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(radius=p)))
    if family == "exposure":
        return _round_rgb(rgb * np.exp(sign * p))
    if family == "color":
        return _round_rgb(rgb * np.exp(sign * p * np.array([1.0, 0.0, -1.0])))
    if family == "jpeg":
        with BytesIO() as data:
            Image.fromarray(rgb).save(data, format="JPEG", quality=p, subsampling=2,
                                      progressive=False, optimize=False)
            data.seek(0)
            with Image.open(data) as image:
                return np.array(image.convert("RGB"))
    raise AssertionError(family)


@dataclass(frozen=True)
class DevelopmentCorruptions:
    """Bind transformations to externally audited development membership."""

    fold: int
    train_frames: frozenset[tuple[str, str]]
    validation_frames: frozenset[tuple[str, str]]

    def training_condition(self, filename: str, pid: str, epoch: int) -> tuple[str, int]:
        """One paired option per sample visit: ~50% clean, otherwise uniform TRAIN."""
        if (filename, pid) not in self.train_frames:
            raise ValueError("Frame/patient is not in this fold's training split.")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Epoch is a nonnegative integer (use one global visit index).")
        return self._choose(filename, pid, epoch)

    def _choose(self, filename, pid, epoch):
        slots = (CLEAN,) * len(TRAIN) + TRAIN
        token = _digest("train-choice", self.fold, filename, pid, epoch)
        return slots[token[0] % len(slots)]

    def transform(self, rgb: np.ndarray, *, filename: str, pid: str, phase: str,
                  family: str, level: int, epoch: int | None = None) -> np.ndarray:
        """Return a new RGB array. There is deliberately no mask or box argument."""
        if type(level) is not int:
            raise ValueError("Level is an integer.")
        frame_key = (filename, pid)
        condition = (family, level)
        if phase == "train":
            if frame_key not in self.train_frames or condition not in (CLEAN,) + TRAIN:
                raise ValueError("Ineligible training frame or training condition.")
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise ValueError("Training requires an explicit nonnegative epoch.")
        elif phase == "validation":
            if frame_key not in self.validation_frames or condition not in VALIDATION or epoch is not None:
                raise ValueError("Ineligible validation frame, condition, or epoch.")
        else:
            raise ValueError("Only development train and validation phases are accepted.")
        # Do not include severity or an experimental-arm name. This preserves orientation/sign
        # across severity levels and samples the same RGB corruption across model arms.
        token = _digest("pixel-parameters", self.fold, filename, pid, phase, family, epoch)
        return _apply(rgb, family, level, token)


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(0, 256, (33, 47, 3), dtype=np.uint8)
        self.s = DevelopmentCorruptions(1, frozenset({("a.png", "p1")}),
                                       frozenset({("b.png", "p2")}))

    def test_pixel_contract(self):
        original = self.rgb.copy()
        for family, level in VALIDATION:
            with self.subTest(family=family, level=level):
                kwargs = dict(filename="b.png", pid="p2", phase="validation", family=family, level=level)
                a, b = [self.s.transform(self.rgb, **kwargs) for _ in range(2)]
                np.testing.assert_array_equal(a, b)
                self.assertEqual((a.shape, a.dtype), (original.shape, original.dtype))
                self.assertFalse(np.shares_memory(a, self.rgb))
                self.assertEqual(np.array_equal(a, original), (family, level) == CLEAN)
        np.testing.assert_array_equal(self.rgb, original)

    def test_motion_is_centered(self):
        src = np.zeros((33, 47, 3), dtype=np.uint8)
        src[13, 19] = 252
        for direction in range(4):
            dst = _motion(src, 9, direction)
            xy = np.argwhere(dst[..., 0])
            np.testing.assert_array_equal(xy.mean(axis=0), [13, 19])

    def test_phase_and_frame_guards(self):
        base = dict(filename="a.png", pid="p1", phase="train", family="motion", level=1, epoch=0)
        for override in (dict(phase="test"), dict(filename="b.png", pid="p2"),
                         dict(pid="p2"), dict(level=3), dict(level=True), dict(level=1.0),
                         dict(family="defocus"), dict(epoch=None), dict(epoch=-1),
                         dict(filename="unassigned.png"),
                         dict(phase="validation", filename="b.png", pid="p2", epoch=0)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.s.transform(self.rgb, **(base | override))
        schedule = [self.s.training_condition("a.png", "p1", i) for i in range(256)]
        self.assertEqual(set(schedule), {CLEAN, *TRAIN})
        self.assertEqual(schedule, [self.s.training_condition("a.png", "p1", i) for i in range(256)])

    def test_reject_non_rgb(self):
        for invalid in (self.rgb.astype(float), self.rgb[..., 0], self.rgb[:, :, :1]):
            with self.assertRaises(ValueError):
                _apply(invalid, *CLEAN, bytes(32))

if __name__ == "__main__":
    unittest.main(verbosity=2)

