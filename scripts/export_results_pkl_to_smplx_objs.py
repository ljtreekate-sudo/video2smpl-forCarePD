import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from smplx import SMPLX


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write one mesh to OBJ using 1-based face indices."""
    with path.open("w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def build_smplx_model(model_dir: str, gender: str, num_betas: int, device: torch.device) -> SMPLX:
    model = SMPLX(
        model_path=model_dir,
        gender=gender,
        use_pca=False,
        flat_hand_mean=True,
        num_betas=num_betas,
    )
    return model.to(device)


def export_track_objs(
    model: SMPLX,
    faces: np.ndarray,
    person_id: str,
    person_data: dict,
    output_dir: Path,
) -> int:
    frames = np.asarray(person_data["frames"])
    smplx_world = person_data["smplx_world"]

    pose = np.asarray(smplx_world["pose"], dtype=np.float32)
    shape = np.asarray(smplx_world["shape"], dtype=np.float32)
    trans = np.asarray(smplx_world["trans"], dtype=np.float32)

    if pose.ndim != 2 or pose.shape[1] < 165:
        raise ValueError(f"person {person_id}: expected pose shape [T, >=165], got {pose.shape}")
    if trans.shape[1] != 3:
        raise ValueError(f"person {person_id}: expected trans shape [T, 3], got {trans.shape}")

    T = min(len(frames), pose.shape[0], shape.shape[0], trans.shape[0])
    if T == 0:
        return 0

    pose_t = torch.from_numpy(pose[:T]).to(next(model.parameters()).device)
    shape_t = torch.from_numpy(shape[:T, : model.num_betas]).to(next(model.parameters()).device)
    trans_t = torch.from_numpy(trans[:T]).to(next(model.parameters()).device)

    with torch.no_grad():
        out = model(
            global_orient=pose_t[:, 0:3],
            body_pose=pose_t[:, 3:66],
            jaw_pose=pose_t[:, 66:69],
            leye_pose=pose_t[:, 69:72],
            reye_pose=pose_t[:, 72:75],
            left_hand_pose=pose_t[:, 75:120],
            right_hand_pose=pose_t[:, 120:165],
            betas=shape_t,
            transl=trans_t,
            pose2rot=True,
        )

    verts = out.vertices.detach().cpu().numpy()
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for i in range(T):
        frame_idx = int(frames[i])
        # Keep a flat folder because transfer_model expects one mesh folder.
        fname = f"person{person_id}_frame{frame_idx:06d}.obj"
        write_obj(output_dir / fname, verts[i], faces)
        count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export PromptHMR results.pkl SMPL-X tracks to OBJ meshes for official transfer_model."
    )
    parser.add_argument(
        "--input-results",
        required=True,
        help="Path to PromptHMR results.pkl (joblib format).",
    )
    parser.add_argument(
        "--smplx-model-dir",
        default="data/body_models/smplx",
        help="Directory containing SMPLX_NEUTRAL.npz / SMPLX_MALE.npz / SMPLX_FEMALE.npz.",
    )
    parser.add_argument(
        "--output-mesh-folder",
        required=True,
        help="Output folder where OBJ files will be written.",
    )
    parser.add_argument(
        "--gender",
        default="neutral",
        choices=["neutral", "male", "female"],
        help="SMPL-X gender model used for export.",
    )
    parser.add_argument(
        "--person-id",
        default=None,
        help="Optional: export only one person id key from results['people'].",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
        help="Device for SMPL-X forward pass.",
    )
    args = parser.parse_args()

    input_results = Path(args.input_results)
    output_mesh_folder = Path(args.output_mesh_folder)

    if not input_results.is_file():
        raise FileNotFoundError(f"input results file not found: {input_results}")

    results = joblib.load(str(input_results))
    if "people" not in results or not isinstance(results["people"], dict):
        raise KeyError("results.pkl missing 'people' dict")

    device = torch.device(args.device)
    model = build_smplx_model(args.smplx_model_dir, args.gender, num_betas=10, device=device)
    faces = np.asarray(model.faces, dtype=np.int32)

    people = results["people"]
    person_keys = [args.person_id] if args.person_id is not None else list(people.keys())

    total = 0
    for pid in person_keys:
        if pid not in people:
            raise KeyError(f"person id not found in results['people']: {pid}")
        n = export_track_objs(model, faces, str(pid), people[pid], output_mesh_folder)
        print(f"exported person {pid}: {n} meshes")
        total += n

    print(f"done. total exported meshes: {total}")
    print(f"output folder: {output_mesh_folder.resolve()}")


if __name__ == "__main__":
    main()
