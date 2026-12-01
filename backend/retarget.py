"""Retarget 3D MediaPipe pose landmarks to Roblox R15 and R6 KeyframeSequence transforms."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from backend.pose_pipeline import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    PoseSequence,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)


RigType = Literal["R15", "R6"]

SKELETON_EDGES = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (LEFT_ANKLE, LEFT_FOOT_INDEX),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
    (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
    (LEFT_EAR, NOSE),
    (RIGHT_EAR, NOSE),
]

IDENTITY_QUAT = [0.0, 0.0, 0.0, 1.0]


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return fallback.copy()
    return v / n


def _basis_from_up_right(up: np.ndarray, right_hint: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 rotation matrix [X=Right, Y=Up, Z=Back] in Roblox space."""
    y = _normalize(up, np.array([0.0, 1.0, 0.0]))
    z = _normalize(np.cross(right_hint, y), np.array([0.0, 0.0, 1.0]))
    x = _normalize(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    return np.column_stack([x, y, z])


def _limb_rotation(
    bone_dir: np.ndarray,
    bend_hint: np.ndarray,
    fallback_z: np.ndarray,
    prevent_flip: bool = True,
) -> np.ndarray:
    """Build 3x3 rotation matrix for a downward-resting limb (-Y rest direction) with smooth twist."""
    down = _normalize(bone_dir, np.array([0.0, -1.0, 0.0]))
    y = -down

    fb_proj = fallback_z - np.dot(fallback_z, y) * y
    fb_dir = _normalize(fb_proj, np.array([0.0, 0.0, 1.0]))

    bend_unit = _normalize(bend_hint, fb_dir)
    bend_proj = bend_unit - np.dot(bend_unit, y) * y
    bend_sin = float(np.linalg.norm(bend_proj))

    if bend_sin > 1e-4:
        bend_dir = bend_proj / bend_sin
        if prevent_flip and float(np.dot(bend_dir, fb_dir)) < -0.25:
            w = 0.0
        else:
            w = float(np.clip((bend_sin - 0.15) / 0.45, 0.0, 1.0))
        z = _normalize((1.0 - w) * fb_dir + w * bend_dir, fb_dir)
    else:
        z = fb_dir

    x = _normalize(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    z = _normalize(np.cross(x, y), z)
    return np.column_stack([x, y, z])


def _clamp_hinge_x(mat: np.ndarray, min_deg: float, max_deg: float) -> np.ndarray:
    """Constrain a local hinge joint (knee/elbow) to X-axis rotation within anatomical limits."""
    rx, _, _ = Rotation.from_matrix(mat).as_euler("xyz", degrees=True)
    rx = float(np.clip(rx, min_deg, max_deg))
    return Rotation.from_euler("x", rx, degrees=True).as_matrix()


def _clamp_euler_xyz(
    mat: np.ndarray,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
) -> np.ndarray:
    """Constrain local rotation Euler angles within anatomical limits."""
    rx, ry, rz = Rotation.from_matrix(mat).as_euler("xyz", degrees=True)
    rx = float(np.clip(rx, x_lim[0], x_lim[1]))
    ry = float(np.clip(ry, y_lim[0], y_lim[1]))
    rz = float(np.clip(rz, z_lim[0], z_lim[1]))
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


def _mat_to_quat(mat: np.ndarray) -> list[float]:
    """Convert 3x3 rotation matrix to [x, y, z, w] quaternion."""
    q = Rotation.from_matrix(mat).as_quat()
    return [float(v) for v in q]


def _clamp_relative(mat: np.ndarray) -> np.ndarray:
    """Ensure matrix is a clean orthonormal rotation matrix."""
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def _stabilize_quaternions(frames_out: list[dict]) -> None:
    """Enforce quaternion hemisphere continuity and light temporal smoothing per joint."""
    if len(frames_out) < 2:
        return

    joint_names = list(frames_out[0]["poses"].keys())
    for jname in joint_names:
        quats = np.array([f["poses"][jname]["quat"] for f in frames_out], dtype=np.float64)
        for i in range(1, len(quats)):
            if float(np.dot(quats[i], quats[i - 1])) < 0.0:
                quats[i] = -quats[i]

        smoothed = quats.copy()
        for i in range(1, len(quats) - 1):
            q = 0.2 * quats[i - 1] + 0.6 * quats[i] + 0.2 * quats[i + 1]
            n = float(np.linalg.norm(q))
            if n > 1e-6:
                smoothed[i] = q / n

        for i, f in enumerate(frames_out):
            f["poses"][jname]["quat"] = [round(float(v), 5) for v in smoothed[i]]


def retarget_pose_sequence(
    seq: PoseSequence,
    rig_type: RigType = "R15",
    center_spot: bool = True,
    upper_body_only: bool = False,
) -> dict:
    """Convert PoseSequence world landmarks into Roblox R15 or R6 KeyframeSequence data."""
    n_frames = seq.world_landmarks.shape[0]
    world = seq.world_landmarks

    if upper_body_only:
        rest_hip_height = 0.85
    else:
        min_foot_y = np.minimum(world[:, LEFT_ANKLE, 1], world[:, RIGHT_ANKLE, 1])
        rest_hip_height = float(np.percentile(-min_foot_y, 75))
        if rest_hip_height < 0.3:
            rest_hip_height = 0.85

    hip_2d_0 = 0.5 * (seq.landmarks_2d[0, LEFT_HIP] + seq.landmarks_2d[0, RIGHT_HIP])

    frames_out: list[dict] = []
    skeleton_frames: list[list[list[float]]] = []

    for i in range(n_frames):
        lm = world[i]

        hip_mid = 0.5 * (lm[LEFT_HIP] + lm[RIGHT_HIP])
        shoulder_mid = 0.5 * (lm[LEFT_SHOULDER] + lm[RIGHT_SHOULDER])
        ear_mid = 0.5 * (lm[LEFT_EAR] + lm[RIGHT_EAR])

        hip_right = _normalize(lm[RIGHT_HIP] - lm[LEFT_HIP], np.array([1.0, 0.0, 0.0]))
        shoulder_right = _normalize(lm[RIGHT_SHOULDER] - lm[LEFT_SHOULDER], hip_right)
        blended_right = _normalize(0.4 * hip_right + 0.6 * shoulder_right, shoulder_right)

        torso_up = shoulder_mid - hip_mid
        r_lower_torso = _basis_from_up_right(torso_up, 0.6 * hip_right + 0.4 * blended_right)
        r_upper_torso = _basis_from_up_right(torso_up, 0.7 * shoulder_right + 0.3 * blended_right)

        head_up = ear_mid - shoulder_mid
        head_front_hint = lm[NOSE] - ear_mid
        head_right_hint = lm[RIGHT_EAR] - lm[LEFT_EAR]
        if np.linalg.norm(head_right_hint) > 0.04:
            r_head = _basis_from_up_right(head_up, head_right_hint)
        else:
            z_back = _normalize(-head_front_hint, r_upper_torso[:, 2])
            y_h = _normalize(head_up, r_upper_torso[:, 1])
            x_h = _normalize(np.cross(y_h, z_back), r_upper_torso[:, 0])
            r_head = np.column_stack([x_h, y_h, _normalize(np.cross(x_h, y_h), z_back)])

        torso_back = r_upper_torso[:, 2]
        hip_back = r_lower_torso[:, 2]

        l_uarm_dir = lm[LEFT_ELBOW] - lm[LEFT_SHOULDER]
        l_larm_dir = lm[LEFT_WRIST] - lm[LEFT_ELBOW]
        r_l_upper_arm = _limb_rotation(l_uarm_dir, -l_larm_dir, torso_back, prevent_flip=False)
        r_l_lower_arm = _limb_rotation(l_larm_dir, -l_uarm_dir, r_l_upper_arm[:, 2], prevent_flip=True)

        r_uarm_dir = lm[RIGHT_ELBOW] - lm[RIGHT_SHOULDER]
        r_larm_dir = lm[RIGHT_WRIST] - lm[RIGHT_ELBOW]
        r_r_upper_arm = _limb_rotation(r_uarm_dir, -r_larm_dir, torso_back, prevent_flip=False)
        r_r_lower_arm = _limb_rotation(r_larm_dir, -r_uarm_dir, r_r_upper_arm[:, 2], prevent_flip=True)

        l_uleg_dir = lm[LEFT_KNEE] - lm[LEFT_HIP]
        l_lleg_dir = lm[LEFT_ANKLE] - lm[LEFT_KNEE]
        r_l_upper_leg = _limb_rotation(l_uleg_dir, l_lleg_dir, hip_back, prevent_flip=True)
        r_l_lower_leg = _limb_rotation(l_lleg_dir, -l_uleg_dir, r_l_upper_leg[:, 2], prevent_flip=True)

        r_uleg_dir = lm[RIGHT_KNEE] - lm[RIGHT_HIP]
        r_lleg_dir = lm[RIGHT_ANKLE] - lm[RIGHT_KNEE]
        r_r_upper_leg = _limb_rotation(r_uleg_dir, r_lleg_dir, hip_back, prevent_flip=True)
        r_r_lower_leg = _limb_rotation(r_lleg_dir, -r_uleg_dir, r_r_upper_leg[:, 2], prevent_flip=True)

        if upper_body_only:
            dy_studs = 0.0
        else:
            cur_hip_height = float(-min(lm[LEFT_ANKLE, 1], lm[RIGHT_ANKLE, 1]))
            dy_studs = float(np.clip((cur_hip_height - rest_hip_height) * 3.2, -0.35, 1.6))

        dx_studs = 0.0
        if not center_spot:
            hip_2d = 0.5 * (seq.landmarks_2d[i, LEFT_HIP] + seq.landmarks_2d[i, RIGHT_HIP])
            dx_studs = float(np.clip(-(hip_2d[0] - hip_2d_0[0]) * 12.0, -8.0, 8.0))

        root_pos = [round(dx_studs, 4), round(dy_studs, 4), 0.0]

        if rig_type == "R15":
            rel_upper_torso = _clamp_euler_xyz(_clamp_relative(r_lower_torso.T @ r_upper_torso), (-45, 45), (-55, 55), (-35, 35))
            rel_head = _clamp_euler_xyz(_clamp_relative(r_upper_torso.T @ r_head), (-50, 50), (-75, 75), (-35, 35))
            rel_l_lower_arm = _clamp_hinge_x(_clamp_relative(r_l_upper_arm.T @ r_l_lower_arm), -5.0, 150.0)
            rel_r_lower_arm = _clamp_hinge_x(_clamp_relative(r_r_upper_arm.T @ r_r_lower_arm), -5.0, 150.0)
            rel_l_lower_leg = _clamp_hinge_x(_clamp_relative(r_l_upper_leg.T @ r_l_lower_leg), -150.0, 5.0)
            rel_r_lower_leg = _clamp_hinge_x(_clamp_relative(r_r_upper_leg.T @ r_r_lower_leg), -150.0, 5.0)

            poses = {
                "LowerTorso": {
                    "pos": root_pos,
                    "quat": _mat_to_quat(_clamp_relative(r_lower_torso)),
                },
                "UpperTorso": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(rel_upper_torso),
                },
                "Head": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(rel_head),
                },
                "LeftUpperArm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(_clamp_relative(r_upper_torso.T @ r_l_upper_arm)),
                },
                "LeftLowerArm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(rel_l_lower_arm),
                },
                "LeftHand": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy(),
                },
                "RightUpperArm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(_clamp_relative(r_upper_torso.T @ r_r_upper_arm)),
                },
                "RightLowerArm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(rel_r_lower_arm),
                },
                "RightHand": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy(),
                },
                "LeftUpperLeg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(_clamp_relative(r_lower_torso.T @ r_l_upper_leg)),
                },
                "LeftLowerLeg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(rel_l_lower_leg),
                },
                "LeftFoot": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy(),
                },
                "RightUpperLeg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(_clamp_relative(r_lower_torso.T @ r_r_upper_leg)),
                },
                "RightLowerLeg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(rel_r_lower_leg),
                },
                "RightFoot": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy(),
                },
            }
        else:
            l_arm_full = _limb_rotation(lm[LEFT_WRIST] - lm[LEFT_SHOULDER], -l_larm_dir, torso_back, prevent_flip=False)
            r_arm_full = _limb_rotation(lm[RIGHT_WRIST] - lm[RIGHT_SHOULDER], -r_larm_dir, torso_back, prevent_flip=False)
            l_leg_full = _limb_rotation(lm[LEFT_ANKLE] - lm[LEFT_HIP], l_lleg_dir, hip_back, prevent_flip=True)
            r_leg_full = _limb_rotation(lm[RIGHT_ANKLE] - lm[RIGHT_HIP], r_lleg_dir, hip_back, prevent_flip=True)

            rel_head = _clamp_euler_xyz(_clamp_relative(r_upper_torso.T @ r_head), (-50, 50), (-75, 75), (-35, 35))

            poses = {
                "Torso": {
                    "pos": root_pos,
                    "quat": _mat_to_quat(_clamp_relative(r_upper_torso)),
                },
                "Head": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(rel_head),
                },
                "Left Arm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(_clamp_relative(r_upper_torso.T @ l_arm_full)),
                },
                "Right Arm": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": _mat_to_quat(_clamp_relative(r_upper_torso.T @ r_arm_full)),
                },
                "Left Leg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(_clamp_relative(r_upper_torso.T @ l_leg_full)),
                },
                "Right Leg": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": IDENTITY_QUAT.copy() if upper_body_only else _mat_to_quat(_clamp_relative(r_upper_torso.T @ r_leg_full)),
                },
            }

        frames_out.append({
            "time": round(float(seq.timestamps[i]), 4),
            "poses": poses,
        })

        skel_pts = lm.copy()
        skel_pts[:, 1] += rest_hip_height
        skeleton_frames.append([[round(float(c), 4) for c in pt] for pt in skel_pts])

    _stabilize_quaternions(frames_out)

    return {
        "rig_type": rig_type,
        "fps": seq.fps,
        "duration": round(float(seq.timestamps[-1]), 4) if len(seq.timestamps) > 0 else 0.0,
        "frame_count": len(frames_out),
        "frames": frames_out,
        "skeleton_edges": SKELETON_EDGES,
        "skeleton_frames": skeleton_frames,
    }
