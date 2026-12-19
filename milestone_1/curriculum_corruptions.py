"""Fold-1-only deterministic synthetic smoke/glare controls. CPU photometry, no model."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import unittest

import numpy as np
from PIL import Image, ImageFilter


VERSION = "fold1-smoke-glare-controls-v1"
FAMILY_TRAIN = ("smoke", "glare", "smoke_glare")
FAMILY_VALIDATION = FAMILY_TRAIN + ("defocus",)
LEVELS = (1, 2, 3)
MIN_TRANSMITTANCE = .20
TRAIN_CONDITIONS = (("clean", 0),) + tuple((f, l) for f in FAMILY_TRAIN for l in LEVELS)
VALIDATION_CONDITIONS = TRAIN_CONDITIONS + tuple(("defocus", l) for l in LEVELS)
# Maximal local opacity before composition; not a calibration of smoke or light.
SMOKE_SCALE = (.26, .47, .71)
GLARE_SCALE = (.23, .42, .65)
DEFOCUS_RADIUS = (.8, 1.4, 2.2)
FIELD_LONG_EDGE = 96


def phase_seed(filename, pid, phase, component):
    data = json.dumps([VERSION, filename, pid, phase, component],
                      separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def _xy(height, width):
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    return x, y


def _resize_field(field, height, width):
    pic = Image.fromarray(field.astype(np.float32, copy=False))
    return np.clip(np.asarray(pic.resize((width, height), Image.Resampling.BILINEAR)),
                   0, 1)


def _small_grid(height, width):
    ratio = FIELD_LONG_EDGE / max(height, width)
    return _xy(max(3, round(height * ratio)), max(3, round(width * ratio)))


def _smoke_shape(height, width, seed):
    rng = np.random.default_rng(seed)
    x, y = _small_grid(height, width)
    # Construct winding, overlapping plume ribbons plus weak spatial veiling.
    angle = rng.uniform(-np.pi, np.pi)
    ux = (x - .5) * np.cos(angle) + (y - .5) * np.sin(angle)
    vy = -(x - .5) * np.sin(angle) + (y - .5) * np.cos(angle)
    shapes = np.zeros_like(ux)
    for _ in range(3):
        cy, cx = rng.uniform(-.27, .27), rng.uniform(-.26, .26)
        phase, freq = rng.uniform(0, 2*np.pi), rng.uniform(4.0, 9.0)
        sigma_y, sigma_x = rng.uniform(.045, .15), rng.uniform(.23, .56)
        meander = cy + rng.uniform(.025, .09) * np.sin(freq * ux + phase)
        shapes += rng.uniform(.45, .90) * np.exp(-.5 * (
            ((vy - meander) / sigma_y)**2 + ((ux - cx) / sigma_x)**2))
    texture = np.ones_like(ux)
    for _ in range(3):
        f1, f2 = rng.uniform(5, 23, size=2)
        texture += np.float32(.10) * np.sin(f1*x + f2*y + rng.uniform(0, 2*np.pi))
    field = .08 + .92 * np.clip(shapes * texture / max(float(shapes.max()), .05), 0, 1)
    tint = np.array([193, 195, 190], dtype=np.float32) + rng.uniform(-9, 9, size=3).astype(np.float32)
    return _resize_field(field, height, width), tint


def _glare_shape(height, width, seed):
    rng = np.random.default_rng(seed)
    x, y = _small_grid(height, width)
    # Position and slant are not driven by annotation geometry.
    cx, cy = rng.uniform(.22, .78, size=2)
    a = rng.uniform(-np.pi, np.pi)
    xr = (x - cx) * np.cos(a) + (y - cy) * np.sin(a)
    yr = -(x - cx) * np.sin(a) + (y - cy) * np.cos(a)
    sx, sy = rng.uniform(.12, .29), rng.uniform(.09, .22)
    halo = .58 * np.exp(-.5*((xr/sx)**2 + (yr/sy)**2))
    hotspot = np.exp(-.5*((xr/(sx*.36))**2 + (yr/(sy*.42))**2))
    field = np.clip(halo + .50 * hotspot, 0, 1)
    tint = np.array([255, 249, 235], dtype=np.float32) + rng.uniform(-5, 5, size=3).astype(np.float32)
    return _resize_field(field, height, width), np.clip(tint, 0, 255)


def _blend(rgb, filename, pid, phase, family, level):
    base = rgb.astype(np.float32)
    height, width = rgb.shape[:2]
    if family in ("smoke", "smoke_glare"):
        shape, tint = _smoke_shape(height, width, phase_seed(filename, pid, phase, "smoke"))
        haze = np.asarray(shape * SMOKE_SCALE[level-1], dtype=np.float32)
        base = base*(1-haze[..., None]) + haze[..., None]*tint
    else:
        haze = np.zeros((height, width), dtype=np.float32)
    if family in ("glare", "smoke_glare"):
        shape, tint = _glare_shape(height, width, phase_seed(filename, pid, phase, "glare"))
        light = shape * GLARE_SCALE[level-1]
        light = np.minimum(light, 1 - MIN_TRANSMITTANCE/(1-haze))
        base = base*(1-light[..., None]) + light[..., None]*tint
    else:
        light = np.zeros((height, width), dtype=np.float32)
    transmittance = (1-haze)*(1-light)
    if float(transmittance.min()) < MIN_TRANSMITTANCE - 1e-6:
        raise RuntimeError("Opacity bound violated.")
    output = np.rint(np.clip(base, 0, 255)).astype(np.uint8)
    return output, transmittance


@dataclass(frozen=True)
class CurriculumCorruptions:
    train_frames: frozenset[tuple[str, str]]
    validation_frames: frozenset[tuple[str, str]]

    def transform(self, rgb, *, filename, pid, phase, family, level):
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 3):
            raise ValueError("RGB must be a uint8 HxWx3 ndarray with both dimensions >= 3.")
        if type(level) is not int:
            raise ValueError("Severity must be an integer.")
        if phase == "train":
            allowed, frames = TRAIN_CONDITIONS, self.train_frames
        elif phase == "validation":
            allowed, frames = VALIDATION_CONDITIONS, self.validation_frames
        else:
            raise ValueError("Only Fold 1 development train and validation are allowed.")
        if (filename, pid) not in frames or (family, level) not in allowed:
            raise ValueError("Invalid frame, family, or level for the requested phase.")
        if family == "clean":
            return rgb.copy()
        if family == "defocus":
            return np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(
                radius=DEFOCUS_RADIUS[level-1])))
        return _blend(rgb, filename, pid, phase, family, level)[0]


class ControlsTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(0, 256, (49, 67, 3), dtype=np.uint8)
        self.bank = CurriculumCorruptions(frozenset({("a.png", "p")}),
                                          frozenset({("b.png", "q")}))

    def test_synthetic_validation_is_stable_in_order_and_shape(self):
        original = self.rgb.copy()
        for family, level in reversed(VALIDATION_CONDITIONS):
            with self.subTest(family=family, level=level):
                params = dict(filename="b.png", pid="q", phase="validation", family=family, level=level)
                a, b = [self.bank.transform(self.rgb, **params) for _ in range(2)]
                np.testing.assert_array_equal(a, b)
                self.assertEqual((a.shape, a.dtype), (original.shape, original.dtype))
                self.assertFalse(np.shares_memory(a, self.rgb))
                self.assertEqual(np.array_equal(a, original), (family, level) == ("clean", 0))
        np.testing.assert_array_equal(self.rgb, original)

    def test_no_full_occlusion_and_monotonic_severities(self):
        for family in FAMILY_TRAIN:
            planes = [_blend(self.rgb, "a.png", "p", "train", family, level)[1] for level in LEVELS]
            self.assertTrue(all(float(p.min()) >= MIN_TRANSMITTANCE - 1e-6 for p in planes))
            self.assertTrue(all(float(np.std(p)) > .01 for p in planes))
            self.assertTrue(np.all(planes[0] >= planes[1] - 1e-6))
            self.assertTrue(np.all(planes[1] >= planes[2] - 1e-6))

    def test_phase_and_seed_are_distinct(self):
        with self.assertRaises(ValueError):
            self.bank.transform(self.rgb, filename="a.png", pid="p", phase="train",
                                family="defocus", level=1)
        for override in (dict(filename="b.png", pid="q"), dict(phase="test"), dict(level=True)):
            with self.assertRaises(ValueError):
                self.bank.transform(self.rgb, **(dict(filename="a.png", pid="p", phase="train",
                                                        family="smoke", level=3) | override))
        a = phase_seed("same", "id", "train", "smoke")
        b = phase_seed("same", "id", "validation", "smoke")
        self.assertNotEqual(a, b)
        self.assertNotEqual(phase_seed("same", "id", "train", "glare"), a)

    def test_no_warp_for_asymmetric_impulse(self):
        # Equal fields on both images mean changing one source pixel alters only that coordinate.
        x = np.full((29, 47, 3), 99, dtype=np.uint8)
        y = x.copy()
        y[12, 19] += 120
        a, b = [_blend(r, "a", "pid", "train", "smoke_glare", 3)[0] for r in (x, y)]
        np.testing.assert_array_equal(np.argwhere(np.any(a != b, axis=-1)), [[12, 19]])

if __name__ == "__main__":
    unittest.main(verbosity=2)

