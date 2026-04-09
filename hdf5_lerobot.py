#!/usr/bin/env python3
"""
Bidirectional converter between Policy Data Tools HDF5 format
and HuggingFace LeRobot v3.0 dataset format.
"""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def peek_hdf5_schema(hdf5_path):
    """Inspect an HDF5 episode file to discover shapes and available fields."""
    schema = {}
    with h5py.File(hdf5_path, "r") as f:
        schema["action_shape"] = f["action"].shape[1:]
        schema["qpos_shape"] = f["observations/qpos"].shape[1:]
        schema["has_qvel"] = "qvel" in f["observations"]
        if schema["has_qvel"]:
            schema["qvel_shape"] = f["observations/qvel"].shape[1:]

        img_keys = sorted(f["observations/images"].keys())
        schema["camera_keys"] = img_keys
        schema["image_shapes"] = {
            cam: f[f"observations/images/{cam}"].shape[1:] for cam in img_keys
        }
    return schema


def _tensor_to_uint8_numpy(img_tensor):
    """Convert a (C, H, W) tensor to (H, W, C) uint8 numpy array."""
    img = img_tensor.permute(1, 2, 0).numpy()
    if img.dtype in (np.float32, np.float64):
        if img.max() <= 1.0:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        else:
            img = img.clip(0, 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)
    return img


# ---------------------------------------------------------------------------
# HDF5 -> LeRobot
# ---------------------------------------------------------------------------

def convert_hdf5_to_lerobot(task_dir, output_dir, repo_id=None,
                            robot_type=None, vcodec="auto"):
    """Convert a Policy Data Tools HDF5 task directory to LeRobot v3.0."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    metadata_path = os.path.join(task_dir, "dataset_metadata.json")
    if not os.path.exists(metadata_path):
        print(f"Error: dataset_metadata.json not found in {task_dir}")
        return False

    with open(metadata_path) as f:
        metadata = json.load(f)

    task_name = metadata.get("task_name", "unknown_task")
    fps = int(metadata.get("data_frequency", 30))
    episodes = metadata.get("episodes", [])

    if not episodes:
        print("Error: no episodes found in metadata")
        return False

    if repo_id is None:
        safe_name = task_name.replace(" ", "_").lower()
        repo_id = f"local/{safe_name}"

    print(f"Task:       {task_name}")
    print(f"FPS:        {fps}")
    print(f"Episodes:   {len(episodes)}")
    print(f"Repo ID:    {repo_id}")
    print(f"Output:     {output_dir}")

    # Discover shapes from first episode
    first_ep = os.path.join(task_dir, episodes[0]["file_name"])
    schema = peek_hdf5_schema(first_ep)

    print(f"Action shape:  {schema['action_shape']}")
    print(f"State shape:   {schema['qpos_shape']}")
    for cam, shape in schema["image_shapes"].items():
        print(f"Camera {cam}:  {shape}")
    if schema["has_qvel"]:
        print(f"Velocity shape: {schema['qvel_shape']}")

    # Build features dict
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": tuple(schema["qpos_shape"]),
        },
        "action": {
            "dtype": "float32",
            "shape": tuple(schema["action_shape"]),
        },
    }
    for cam in schema["camera_keys"]:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": tuple(schema["image_shapes"][cam]),
            "names": ["height", "width", "channel"],
        }
    if schema["has_qvel"]:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": tuple(schema["qvel_shape"]),
        }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=output_dir,
        robot_type=robot_type or "unknown",
        use_videos=True,
        vcodec=vcodec,
    )

    for ep_info in tqdm(episodes, desc="Episodes"):
        ep_path = os.path.join(task_dir, ep_info["file_name"])
        if not os.path.exists(ep_path):
            tqdm.write(f"  Warning: {ep_info['file_name']} not found, skipping")
            continue

        with h5py.File(ep_path, "r") as f:
            actions = f["action"][:]
            qpos = f["observations/qpos"][:]
            cameras = {
                cam: f[f"observations/images/{cam}"][:]
                for cam in schema["camera_keys"]
            }
            qvel = f["observations/qvel"][:] if schema["has_qvel"] else None

        for t in tqdm(range(actions.shape[0]),
                      desc=f"  Frames (ep {ep_info.get('episode_id', '?')})",
                      leave=False):
            frame = {
                "observation.state": qpos[t].astype(np.float32),
                "action": actions[t].astype(np.float32),
                "task": task_name,
            }
            for cam in schema["camera_keys"]:
                frame[f"observation.images.{cam}"] = Image.fromarray(
                    cameras[cam][t].astype(np.uint8)
                )
            if qvel is not None:
                frame["observation.velocity"] = qvel[t].astype(np.float32)

            dataset.add_frame(frame)

        dataset.save_episode()

    dataset.finalize()
    print(f"\nDone! LeRobot dataset saved to: {output_dir}")
    return True


# ---------------------------------------------------------------------------
# LeRobot -> HDF5
# ---------------------------------------------------------------------------

def convert_lerobot_to_hdf5(lerobot_dir, output_dir, repo_id):
    """Convert a local LeRobot v3.0 dataset to Policy Data Tools HDF5."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading LeRobot dataset from: {lerobot_dir}")
    dataset = LeRobotDataset(repo_id=repo_id, root=lerobot_dir)

    fps = dataset.fps
    features = dataset.features
    print(f"FPS:        {fps}")
    print(f"Episodes:   {dataset.num_episodes}")
    print(f"Frames:     {dataset.num_frames}")
    print(f"Features:   {list(features.keys())}")

    state_key = "observation.state" if "observation.state" in features else None
    velocity_key = "observation.velocity" if "observation.velocity" in features else None
    camera_keys = sorted(k for k in features if k.startswith("observation.images."))

    # Episode boundaries from the underlying parquet data
    hf = dataset.hf_dataset
    all_ep_indices = np.array(hf["episode_index"])
    episode_list = sorted(set(all_ep_indices.tolist()))

    # Try to recover task name from LeRobot metadata
    task_name = "unknown_task"
    try:
        tasks = dataset.meta.tasks
        if tasks is not None and len(tasks) > 0:
            task_name = str(tasks.iloc[0]["task"])
    except Exception:
        pass

    episodes_metadata = []

    for ep_idx in tqdm(episode_list, desc="Episodes"):
        mask = all_ep_indices == ep_idx
        global_indices = np.where(mask)[0]
        global_indices.sort()

        states, actions, velocities = [], [], []
        camera_data = {k: [] for k in camera_keys}

        for gidx in tqdm(global_indices,
                         desc=f"  Frames (ep {ep_idx})", leave=False):
            frame = dataset[int(gidx)]

            if state_key:
                states.append(frame[state_key].numpy())
            actions.append(frame["action"].numpy())
            if velocity_key:
                velocities.append(frame[velocity_key].numpy())
            for cam_key in camera_keys:
                camera_data[cam_key].append(
                    _tensor_to_uint8_numpy(frame[cam_key])
                )

        actions_arr = np.stack(actions)
        states_arr = np.stack(states) if states else None
        velocities_arr = np.stack(velocities) if velocities else None

        ep_filename = f"episode_{ep_idx}.h5"
        ep_path = os.path.join(output_dir, ep_filename)

        with h5py.File(ep_path, "w") as f:
            f.create_dataset("action", data=actions_arr)
            obs = f.create_group("observations")
            if states_arr is not None:
                obs.create_dataset("qpos", data=states_arr)
            if velocities_arr is not None:
                obs.create_dataset("qvel", data=velocities_arr)
            imgs = obs.create_group("images")
            for cam_key in camera_keys:
                cam_name = cam_key.split(".")[-1]
                imgs.create_dataset(cam_name, data=np.stack(camera_data[cam_key]))

        episodes_metadata.append({
            "episode_id": int(ep_idx),
            "file_name": ep_filename,
            "start_timestamp": "",
            "end_timestamp": "",
        })

    ds_metadata = {
        "task_name": task_name,
        "task_description": task_name,
        "mobile_task": False,
        "data_frequency": fps,
        "number_of_episodes": len(episodes_metadata),
        "episodes": episodes_metadata,
    }

    metadata_path = os.path.join(output_dir, "dataset_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(ds_metadata, f, indent=2)

    print(f"\nDone! HDF5 files saved to: {output_dir}")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Bidirectional converter between Policy Data Tools HDF5 "
                    "and HuggingFace LeRobot v3.0 dataset format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              %(prog)s to-lerobot --task-dir ./my_task --output-dir ./lerobot_out
              %(prog)s to-hdf5 --lerobot-dir ./lerobot_ds --output-dir ./hdf5_out --repo-id local/my_dataset
        """),
    )
    sub = parser.add_subparsers(dest="command", help="conversion direction")
    sub.required = True

    # -- to-lerobot --------------------------------------------------------
    p_lr = sub.add_parser(
        "to-lerobot",
        help="Convert HDF5 task directory to LeRobot v3.0 format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_lr.add_argument(
        "--task-dir", required=True,
        help="Path to task directory (contains dataset_metadata.json + episode_*.h5)",
    )
    p_lr.add_argument(
        "--output-dir", required=True,
        help="Output directory for the LeRobot dataset",
    )
    p_lr.add_argument(
        "--repo-id", default=None,
        help="Dataset identifier (default: auto-generated from task_name)",
    )
    p_lr.add_argument(
        "--robot-type", default=None,
        help='Robot type string stored in metadata (default: "unknown")',
    )
    p_lr.add_argument(
        "--vcodec", default="auto",
        help='Video codec for MP4 encoding (default: "auto")',
    )

    # -- to-hdf5 -----------------------------------------------------------
    p_h5 = sub.add_parser(
        "to-hdf5",
        help="Convert LeRobot v3.0 dataset to HDF5 task directory",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_h5.add_argument(
        "--lerobot-dir", required=True,
        help="Path to the local LeRobot dataset directory",
    )
    p_h5.add_argument(
        "--output-dir", required=True,
        help="Output directory for HDF5 episode files + dataset_metadata.json",
    )
    p_h5.add_argument(
        "--repo-id", required=True,
        help="Repo ID that was used when the LeRobot dataset was created",
    )

    args = parser.parse_args()

    if args.command == "to-lerobot":
        ok = convert_hdf5_to_lerobot(
            task_dir=args.task_dir,
            output_dir=args.output_dir,
            repo_id=args.repo_id,
            robot_type=args.robot_type,
            vcodec=args.vcodec,
        )
    else:
        ok = convert_lerobot_to_hdf5(
            lerobot_dir=args.lerobot_dir,
            output_dir=args.output_dir,
            repo_id=args.repo_id,
        )

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
