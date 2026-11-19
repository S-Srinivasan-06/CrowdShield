"""Deterministic synthetic crowd frames/clips used by the benchmark and the backend tests.

Not a real crowd: people are drawn as torso + neck + head (skin-toned ellipse with a dark hair
cap) over a textured, gradient background with sensor-like noise, with perspective-scaled sizes
(farther = higher in the frame = smaller). It exercises the full resolution and a realistic number
of objects; it says nothing about detector accuracy.
"""
from __future__ import annotations

import cv2
import numpy as np


def make_crowd_frame(width: int = 1280, height: int = 720, people: int = 80, seed: int = 0,
                     shift: int = 0) -> np.ndarray:
    """Return a BGR uint8 frame. ``shift`` moves people horizontally (for multi-frame clips)."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    top = np.array([185, 170, 150], np.float32)
    bottom = np.array([95, 100, 105], np.float32)
    frame = (top * (1 - ys) + bottom * ys) * np.ones((height, width, 3), np.float32)
    frame += rng.normal(0, 6, (height, width, 1)).astype(np.float32)  # texture
    frame = np.clip(frame, 0, 255).astype(np.uint8)

    # far people first so near people occlude them
    rows = np.sort(rng.uniform(0.25, 0.95, people))
    for r in rows:
        scale = 0.35 + 0.9 * r  # perspective: lower in frame = bigger
        head_h = int(round(26 * scale))
        head_w = int(round(head_h * 0.8))
        cx = int((rng.uniform(0.02, 0.98) * width + shift) % width)
        cy = int(r * height)
        body = tuple(int(v) for v in rng.integers(30, 220, 3))
        skin = tuple(int(v) for v in (rng.integers(120, 190), rng.integers(140, 205), rng.integers(190, 240)))
        hair = tuple(int(v) for v in rng.integers(10, 60, 3))
        torso_h = int(head_h * 2.6)
        cv2.ellipse(frame, (cx, cy + head_h + torso_h // 2), (int(head_w * 1.3), torso_h // 2 + 2),
                    0, 0, 360, body, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (head_w // 2, head_h // 2), 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy - head_h // 6), (head_w // 2, head_h // 2), 0, 180, 360, hair, -1,
                    cv2.LINE_AA)
    return frame


def write_crowd_clip(path, frames: int = 30, fps: int = 10, width: int = 640, height: int = 360,
                     people: int = 40, seed: int = 0) -> str:
    """Write a short mp4v clip of slowly drifting people. Returns the path."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(frames):
        writer.write(make_crowd_frame(width, height, people, seed, shift=i * 2))
    writer.release()
    return str(path)
