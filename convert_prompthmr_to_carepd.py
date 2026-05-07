import argparse
import os
from pathlib import Path

import joblib
import numpy as np


def _assert_no_nan(name: str, arr: np.ndarray) -> None:
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"{name} contains NaN or Inf")


def _moving_average_1d(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    if window % 2 == 0:
        window += 1
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(xp, kernel, mode="valid")


def smooth_pose_axis_angle(pose24: np.ndarray, window: int = 5) -> np.ndarray:
    """
    Light temporal smoothing on gait-sensitive lower-body joints only.
    Keeps upper-body detail untouched to avoid over-smoothing style cues.

    pose24: (T, 24, 3)
    """
    # SMPL lower-body oriented joints (pelvis + legs/feet chain).
    lower_body_joints = [0, 1, 2, 4, 5, 7, 8, 10, 11]
    out = pose24.copy()
    for j in lower_body_joints:
        for c in range(3):
            out[:, j, c] = _moving_average_1d(out[:, j, c], window)
    return out


def axis_angle_to_matrix_np(axis_angle: np.ndarray) -> np.ndarray:
    """
    Rodrigues formula.
    Input: (..., 3)
    Output: (..., 3, 3)
    """
    orig_shape = axis_angle.shape[:-1]
    aa = axis_angle.reshape(-1, 3).astype(np.float64)

    theta = np.linalg.norm(aa, axis=1, keepdims=True)
    small = theta < 1e-8

    k = np.zeros_like(aa)
    k[~small[:, 0]] = aa[~small[:, 0]] / theta[~small[:, 0]]

    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = np.zeros_like(kx)
    K = np.stack(
        [
            zeros, -kz, ky,
            kz, zeros, -kx,
            -ky, kx, zeros,
        ],
        axis=1,
    ).reshape(-1, 3, 3)

    I = np.eye(3, dtype=np.float64)[None, :, :]
    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]

    R = I + sin_t * K + (1.0 - cos_t) * (K @ K)
    # Stable fallback when angle ~= 0.
    R[small[:, 0]] = I[0]
    return R.reshape(*orig_shape, 3, 3).astype(np.float32)


def matrix_to_rotation_6d_np(matrix: np.ndarray) -> np.ndarray:
    """
    Input: (..., 3, 3)
    Output: (..., 6) taking first two rows (CARE-PD preprocessing style).
    """
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6).astype(np.float32)


def build_carepd_entry_from_track(track: dict, fps: int, smooth_window: int) -> dict:
    required = ["smplx_world", "frames"]
    for k in required:
        if k not in track:
            raise KeyError(f"missing key in person track: {k}")

    smplx_world = track["smplx_world"]
    for k in ["pose", "shape", "trans"]:
        if k not in smplx_world:
            raise KeyError(f"missing key in smplx_world: {k}")

    pose = np.asarray(smplx_world["pose"], dtype=np.float32)
    shape = np.asarray(smplx_world["shape"], dtype=np.float32)
    trans = np.asarray(smplx_world["trans"], dtype=np.float32)
    frames = np.asarray(track["frames"])  # for checks/report only

    if pose.ndim != 2 or pose.shape[1] < 22 * 3:
        raise ValueError(f"expected pose shape (T, >=66), got {pose.shape}")
    if trans.ndim != 2 or trans.shape[1] != 3:
        raise ValueError(f"expected trans shape (T, 3), got {trans.shape}")
    if shape.ndim != 2 or shape.shape[1] < 10:
        raise ValueError(f"expected shape shape (T, >=10), got {shape.shape}")
    if not (pose.shape[0] == trans.shape[0] == shape.shape[0] == frames.shape[0]):
        raise ValueError(
            "inconsistent lengths: "
            f"pose={pose.shape[0]}, trans={trans.shape[0]}, "
            f"shape={shape.shape[0]}, frames={frames.shape[0]}"
        )

    _assert_no_nan("pose", pose)
    _assert_no_nan("shape", shape)
    _assert_no_nan("trans", trans)

    # PromptHMR body export keeps first 22 axis-angle joints from SMPL-X body stream.
    pose22 = pose[:, : 22 * 3].reshape(-1, 22, 3)

    # CARE-PD preprocessing expects 24 joints axis-angle in SMPL format.
    # We keep 22 available joints and pad the last 2 as zeros (minimal-assumption strategy).
    T = pose22.shape[0]
    pose24 = np.zeros((T, 24, 3), dtype=np.float32)
    pose24[:, :22, :] = pose22

    if smooth_window > 1:
        pose24 = smooth_pose_axis_angle(pose24, window=smooth_window)

    entry = {
        "pose": pose24.reshape(T, 24 * 3).astype(np.float32),
        "trans": trans.astype(np.float32),
        "beta": shape[:, :10].astype(np.float32),
        "fps": int(fps),
        "UPDRS_GAIT": None,
        "medication": None,
        "other": "converted_from_prompthmr",
    }
    return entry


def convert_results_to_carepd(
    input_results_pkl: str,
    output_carepd_pkl: str,
    fps: int,
    subject_prefix: str,
    walk_prefix: str,
    smooth_window: int,
    export_6d_npz: str | None,
    updrs_gait: int | None,
    medication: str | None,
    other: str,
) -> None:
    results = joblib.load(input_results_pkl)
    if "people" not in results or not isinstance(results["people"], dict):
        raise KeyError("input results.pkl has no 'people' dict")

    people = results["people"]
    if len(people) == 0:
        raise ValueError("no people found in input results.pkl")

    out = {}
    sixd_dict = {}

    for pid, track in people.items():
        subject_id = f"{subject_prefix}_{pid}"
        walk_id = f"{walk_prefix}_track{pid}"

        entry = build_carepd_entry_from_track(track, fps=fps, smooth_window=smooth_window)
        entry["UPDRS_GAIT"] = updrs_gait
        entry["medication"] = medication
        entry["other"] = other
        out.setdefault(subject_id, {})[walk_id] = entry

        if export_6d_npz:
            pose24 = entry["pose"].reshape(-1, 24, 3)
            pose_m = axis_angle_to_matrix_np(pose24)
            pose6d = matrix_to_rotation_6d_np(pose_m)
            # CARE-PD MotionCLIP-style: append one 6D "translation slot" filled with zeros.
            pose6d = np.pad(pose6d, ((0, 0), (0, 1), (0, 0)))
            sixd_dict[f"{subject_id}__{walk_id}"] = pose6d.astype(np.float32)

        print(
            f"[OK] pid={pid} | frames={entry['pose'].shape[0]} | "
            f"pose={entry['pose'].shape} | trans={entry['trans'].shape} | beta={entry['beta'].shape}"
        )

    out_path = Path(output_carepd_pkl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, str(out_path))
    print(f"Saved CARE-PD style pkl: {out_path}")

    if export_6d_npz:
        npz_path = Path(export_6d_npz)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(npz_path), **sixd_dict)
        print(f"Saved CARE-PD 6D npz: {npz_path} | sequences={len(sixd_dict)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PromptHMR results.pkl to CARE-PD trainable input format (pkl + optional 6D npz)."
    )
    parser.add_argument(
        "--input-results",
        type=str,
        required=True,
        help="Path to PromptHMR output results.pkl (e.g., results/video2/results.pkl)",
    )
    parser.add_argument(
        "--output-pkl",
        type=str,
        required=True,
        help="Output CARE-PD style pkl path",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="FPS written into output entries",
    )
    parser.add_argument(
        "--subject-prefix",
        type=str,
        default="prompthmr",
        help="Top-level subject id prefix",
    )
    parser.add_argument(
        "--walk-prefix",
        type=str,
        default="video",
        help="Walk id prefix",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Odd moving-average window for lower-body joints. 1 means disabled.",
    )
    parser.add_argument(
        "--export-6d-npz",
        type=str,
        default="",
        help="Optional path to export CARE-PD 6D npz",
    )
    parser.add_argument(
        "--updrs-gait",
        type=int,
        default=None,
        help="Optional UPDRS_GAIT label (0-3). Keep empty for unlabeled inference-style data.",
    )
    parser.add_argument(
        "--medication",
        type=str,
        default="",
        help="Optional medication status label (e.g., on/off). Keep empty for unlabeled data.",
    )
    parser.add_argument(
        "--other",
        type=str,
        default="converted_from_prompthmr",
        help="Optional free-text metadata field.",
    )

    args = parser.parse_args()

    export_6d_npz = args.export_6d_npz.strip() or None
    medication = args.medication.strip() or None
    convert_results_to_carepd(
        input_results_pkl=args.input_results,
        output_carepd_pkl=args.output_pkl,
        fps=args.fps,
        subject_prefix=args.subject_prefix,
        walk_prefix=args.walk_prefix,
        smooth_window=args.smooth_window,
        export_6d_npz=export_6d_npz,
        updrs_gait=args.updrs_gait,
        medication=medication,
        other=args.other,
    )


if __name__ == "__main__":
    main()
