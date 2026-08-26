"""Convert the recorded UR3 LeRobot v3 dataset to OpenPI's pinned v2.1 format."""

import argparse
import json
from pathlib import Path

import av
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq

REPO_ID = "quanth238/ur3_vanilla_demo_v21"
VIDEO_KEY = "observation.images.front"
ARRAY_KEYS = ("observation.state", "observation.ee_pose", "action")


def _read_json(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def _features(info: dict) -> dict:
    result = {}
    for key in (VIDEO_KEY, *ARRAY_KEYS):
        feature = info["features"][key]
        result[key] = {
            "dtype": feature["dtype"],
            "shape": tuple(feature["shape"]),
            "names": feature["names"],
        }
    return result


def _episode_rows(source_root: Path) -> list[dict]:
    table = pads.dataset(source_root / "meta" / "episodes", format="parquet").to_table()
    return sorted(table.to_pylist(), key=lambda row: row["episode_index"])


def _path_from_template(source_root: Path, template: str, *, chunk: int, file: int, **kwargs) -> Path:
    return source_root / template.format(chunk_index=chunk, file_index=file, **kwargs)


def _frames(video_path: Path):
    with av.open(str(video_path)) as container:
        yield from (frame.to_ndarray(format="rgb24") for frame in container.decode(video=0))


def convert(source_root: Path, output_root: Path, repo_id: str) -> dict:
    info = _read_json(source_root / "meta" / "info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 source, got {info.get('codebase_version')!r}")
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")

    episodes = _episode_rows(source_root)
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Episode metadata count does not match info.json")

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_root,
        robot_type=info["robot_type"],
        fps=info["fps"],
        features=_features(info),
        use_videos=True,
        image_writer_threads=4,
    )

    data_cache = {}
    written_frames = 0
    for expected_index, episode in enumerate(episodes):
        episode_index = int(episode["episode_index"])
        if episode_index != expected_index:
            raise ValueError(f"Episode indices must be contiguous; got {episode_index} after {expected_index - 1}")
        if len(episode["tasks"]) != 1:
            raise ValueError(f"Episode {episode_index} must contain exactly one task")

        data_path = _path_from_template(
            source_root,
            info["data_path"],
            chunk=int(episode["data/chunk_index"]),
            file=int(episode["data/file_index"]),
        )
        if data_path not in data_cache:
            data_cache[data_path] = pq.read_table(data_path)
        episode_table = data_cache[data_path].filter(
            pc.equal(data_cache[data_path]["episode_index"], episode_index)
        ).sort_by("frame_index")
        rows = episode_table.to_pylist()
        if len(rows) != int(episode["length"]):
            raise ValueError(f"Episode {episode_index} metadata says {episode['length']} frames, found {len(rows)}")

        video_path = _path_from_template(
            source_root,
            info["video_path"],
            chunk=int(episode[f"videos/{VIDEO_KEY}/chunk_index"]),
            file=int(episode[f"videos/{VIDEO_KEY}/file_index"]),
            video_key=VIDEO_KEY,
        )
        frame_iter = iter(_frames(video_path))
        for row in rows:
            expected_timestamp = int(row["frame_index"]) / info["fps"]
            if not np.isclose(float(row["timestamp"]), expected_timestamp, atol=1e-4):
                raise ValueError(
                    f"Episode {episode_index} frame {row['frame_index']} has a non-nominal timestamp"
                )
            try:
                image = next(frame_iter)
            except StopIteration as exc:
                raise ValueError(f"Video for episode {episode_index} ended before its parquet rows") from exc
            dataset.add_frame(
                {
                    VIDEO_KEY: image,
                    "observation.state": np.asarray(row["observation.state"], dtype=np.float32),
                    "observation.ee_pose": np.asarray(row["observation.ee_pose"], dtype=np.float32),
                    "action": np.asarray(row["action"], dtype=np.float32),
                    "task": episode["tasks"][0],
                }
            )
        if next(frame_iter, None) is not None:
            raise ValueError(f"Video for episode {episode_index} has more frames than its parquet rows")
        dataset.save_episode()
        written_frames += len(rows)
        print(f"Converted episode {episode_index}: {len(rows)} frames")

    metadata = LeRobotDatasetMetadata(repo_id, root=output_root)
    if metadata.total_episodes != info["total_episodes"] or metadata.total_frames != info["total_frames"]:
        raise ValueError("Converted LeRobot metadata does not match the source counts")
    if written_frames != info["total_frames"]:
        raise ValueError("Written frame count does not match info.json")

    # Force one real sample decode through the pinned v2.1 implementation.
    converted = LeRobotDataset(repo_id, root=output_root, download_videos=False)
    sample = converted[0]
    if tuple(sample["observation.state"].shape) != (7,) or tuple(sample["action"].shape) != (7,):
        raise ValueError("Converted state/action shape is not seven-dimensional")

    summary = {
        "source_version": info["codebase_version"],
        "output_version": metadata.info["codebase_version"],
        "episodes": metadata.total_episodes,
        "frames": metadata.total_frames,
        "fps": metadata.fps,
        "repo_id": repo_id,
        "output_root": str(output_root),
    }
    (output_root / ".openpi_conversion.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", default=REPO_ID)
    args = parser.parse_args()
    print(json.dumps(convert(args.source_root.resolve(), args.output_root.resolve(), args.repo_id), indent=2))


if __name__ == "__main__":
    main()
