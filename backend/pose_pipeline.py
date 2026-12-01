"""Video pose extraction and motion smoothing pipeline using MediaPipe PoseLandmarker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.signal import medfilt, savgol_filter


MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8


ProgressCallback = Callable[[str, int, str], None]


@dataclass
class PoseSequence:
    """Extracted and cleaned 3D pose sequence in Y-up meters."""

    fps: float
    timestamps: np.ndarray
    world_landmarks: np.ndarray
    landmarks_2d: np.ndarray
    visibility: np.ndarray


def _interpolate_missing(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames where pose detection failed."""
    n_frames = arr.shape[0]
    if valid_mask.all():
        return arr
    if not valid_mask.any():
        raise ValueError("No human pose detected in the selected video segment.")

    out = arr.copy()
    valid_idx = np.where(valid_mask)[0]
    all_idx = np.arange(n_frames)

    flat = out.reshape(n_frames, -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(all_idx, valid_idx, flat[valid_idx, col])
    return out


def _interpolate_occluded_joints(
    world: np.ndarray,
    visibility: np.ndarray,
    valid_mask: np.ndarray,
    min_vis: float = 0.35,
) -> np.ndarray:
    """Interpolate individual joints during brief low-visibility occlusions (e.g. side turns)."""
    out = world.copy()
    n_frames, n_joints, _ = out.shape
    all_idx = np.arange(n_frames)

    for j in range(n_joints):
        good = valid_mask & (visibility[:, j] >= min_vis)
        if good.sum() >= 2 and not good.all():
            good_idx = np.where(good)[0]
            for c in range(3):
                out[:, j, c] = np.interp(all_idx, good_idx, out[good_idx, j, c])
    return out


def _smooth_landmarks(world: np.ndarray, fps: float, smoothness: float) -> np.ndarray:
    """Remove 1-2 frame MediaPipe glitch spikes with median filter, then apply Savitzky-Golay."""
    n_frames = world.shape[0]
    if n_frames < 5 or smoothness <= 0.0:
        return world

    cleaned = world.copy()
    if n_frames >= 5:
        for j in range(cleaned.shape[1]):
            for c in range(3):
                cleaned[:, j, c] = medfilt(cleaned[:, j, c], kernel_size=3)

    max_win = max(5, int(round(fps * (0.15 + 0.30 * smoothness))))
    if max_win % 2 == 0:
        max_win += 1
    win = min(max_win, n_frames if n_frames % 2 == 1 else n_frames - 1)
    if win < 5:
        return cleaned

    poly = min(3, win - 2)
    smoothed = cleaned.copy()
    for j in range(cleaned.shape[1]):
        for c in range(3):
            smoothed[:, j, c] = savgol_filter(cleaned[:, j, c], window_length=win, polyorder=poly)
    return smoothed


def extract_pose_sequence(
    video_path: str | Path,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    target_fps: float = 30.0,
    smoothness: float = 0.6,
    on_progress: Optional[ProgressCallback] = None,
) -> PoseSequence:
    """Read video frames, run MediaPipe 3D pose tracking, and smooth motion."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Pose model not found at {MODEL_PATH}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / src_fps if total_frames > 0 else 0.0

        start_sec = max(0.0, float(start_time))
        end_sec = float(end_time) if (end_time is not None and end_time > start_sec) else duration
        if duration > 0:
            end_sec = min(end_sec, duration)

        if on_progress:
            on_progress("reading", 5, "Reading video metadata and frames...")

        out_fps = max(10.0, min(60.0, float(target_fps)))
        sample_step = max(1.0 / out_fps, 1.0 / src_fps)

        frames_rgb: list[np.ndarray] = []
        timestamps: list[float] = []

        if start_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

        next_sample_t = start_sec
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            pos_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if end_sec > 0 and pos_sec > end_sec + 1e-3:
                break
            if pos_sec + 1e-4 < next_sample_t:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames_rgb.append(frame_rgb)
            timestamps.append(pos_sec - start_sec)
            next_sample_t = pos_sec + sample_step
    finally:
        cap.release()

    n_frames = len(frames_rgb)
    if n_frames < 2:
        raise ValueError("Video segment is too short (fewer than 2 frames).")

    if on_progress:
        on_progress("tracking", 15, f"Tracking body across {n_frames} frames...")

    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    world_arr = np.zeros((n_frames, 33, 3), dtype=np.float64)
    lm2d_arr = np.zeros((n_frames, 33, 2), dtype=np.float64)
    vis_arr = np.zeros((n_frames, 33), dtype=np.float64)
    valid_mask = np.zeros(n_frames, dtype=bool)

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for i, (rgb, t_sec) in enumerate(zip(frames_rgb, timestamps)):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(t_sec * 1000.0))
            if i > 0 and ts_ms <= int(round(timestamps[i - 1] * 1000.0)):
                ts_ms = i * int(round(1000.0 / out_fps))

            result = landmarker.detect_for_video(mp_image, ts_ms)
            if result.pose_world_landmarks and len(result.pose_world_landmarks) > 0:
                valid_mask[i] = True
                w_lms = result.pose_world_landmarks[0]
                p_lms = result.pose_landmarks[0]
                for j, (wl, pl) in enumerate(zip(w_lms, p_lms)):
                    world_arr[i, j] = (-wl.x, -wl.y, wl.z)
                    lm2d_arr[i, j] = (pl.x, pl.y)
                    vis_arr[i, j] = float(getattr(wl, "visibility", 1.0) or 1.0)

            if on_progress and (i % max(1, n_frames // 20) == 0 or i == n_frames - 1):
                pct = 15 + int(55 * (i + 1) / n_frames)
                on_progress("tracking", pct, f"Tracking body ({i + 1}/{n_frames} frames)...")

    if on_progress:
        on_progress("cleaning", 75, "Cleaning and smoothing motion...")

    world_arr = _interpolate_missing(world_arr, valid_mask)
    lm2d_arr = _interpolate_missing(lm2d_arr, valid_mask)
    world_arr = _interpolate_occluded_joints(world_arr, vis_arr, valid_mask, min_vis=0.35)
    world_arr = _smooth_landmarks(world_arr, out_fps, smoothness)

    ts_np = np.array(timestamps, dtype=np.float64)
    ts_np = ts_np - ts_np[0]

    return PoseSequence(
        fps=out_fps,
        timestamps=ts_np,
        world_landmarks=world_arr,
        landmarks_2d=lm2d_arr,
        visibility=vis_arr,
    )
