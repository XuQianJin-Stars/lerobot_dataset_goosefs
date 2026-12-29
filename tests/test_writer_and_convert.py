# Copyright 2026 The lerobot_dataset_goosefs authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for GoosefsDatasetWriter (create, resume, recovery, fencing, reference mode) and converter CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from lerobot_dataset_goosefs import (
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsDatasetWriter,
    convert_dataset_to_goosefs,
    create_remote_dataset_store,
)
from lerobot_dataset_goosefs.convert import main as convert_main
from lerobot_dataset_goosefs.storage import INFO_REL_PATH, WRITING_MARKER_REL_PATH, find_latest_commit

from .conftest import create_constant_fps_mp4


def test_writer_create_resume_video_shard_rolling_and_auto_heal(
    mock_goosefs_cluster: Path, tmp_path: Path
) -> None:
    """Create with video, simulate interrupted v3 projection + orphan shard, resume, and read back."""
    del mock_goosefs_cluster
    gfs_uri = "gfs://mock:9200/datasets/writer_resume"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        "observation.images.cam": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channels"],
        },
    }

    # Session 1: write episode 0 with retained staging.
    w1 = GoosefsDatasetWriter.create(
        repo_id="local/writer_resume",
        fps=10,
        features=features,
        root=gfs_uri,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        storage_options={"goosefs_keep_staging": "true"},
        staging_dir=tmp_path / "staging_1",
    )
    for i in range(4):
        img = np.full((48, 64, 3), i * 30, dtype=np.uint8)
        w1.add_frame(
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(-i), dtype=np.float32),
                "observation.images.cam": img,
                "task": "ep0",
            }
        )
    w1.save_episode()
    m1 = w1.finalize()
    assert m1.version == 1

    # Simulate a crashed session: leave stale lock, corrupt v3 meta/info.json, and drop an orphan shard.
    store = create_remote_dataset_store(gfs_uri)
    store.put_bytes(b'{"session_id": "crashed"}', WRITING_MARKER_REL_PATH, overwrite=True, atomic=False)
    store.delete(INFO_REL_PATH)
    store.put_bytes(b"orphan-bytes", "data/chunk-000/file-099.parquet", overwrite=True, atomic=False)

    # strict_lock=true must refuse takeover.
    with pytest.raises(FileExistsError, match="active writer lock"):
        GoosefsDatasetWriter.resume(
            repo_id="local/writer_resume",
            root=gfs_uri,
            storage_options={"goosefs_strict_lock": "true"},
        )

    # Default resume takes over stale lock, auto-heals v3 meta/info.json from meta/commits/, cleans orphan,
    # and rolls video shard so episode 1 does not collide with committed file-000.mp4.
    w2 = GoosefsDatasetWriter.resume(
        repo_id="local/writer_resume",
        root=gfs_uri,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        staging_dir=tmp_path / "staging_1",
    )
    assert not store.exists("data/chunk-000/file-099.parquet")
    assert store.exists(INFO_REL_PATH)

    for i in range(4):
        img = np.full((48, 64, 3), 120 + i * 20, dtype=np.uint8)
        w2.add_frame(
            {
                "observation.state": np.full(2, float(10 + i), dtype=np.float32),
                "action": np.full(2, float(-(10 + i)), dtype=np.float32),
                "observation.images.cam": img,
                "task": "ep1",
            }
        )
    w2.save_episode()
    m2 = w2.finalize()
    assert m2.version == 2
    assert m2.total_episodes == 2
    assert m2.total_frames == 8

    # Both original and rolled video shards exist on GooseFS.
    video_files = store.list_files("videos", recursive=True)
    assert len(video_files) == 2
    store.close()

    # Read back all 8 frames through stock LeRobotDataset (#4576).
    ds = LeRobotDataset("local/writer_resume", root=gfs_uri)
    assert len(ds) == 8
    assert ds.num_episodes == 2
    assert torch.allclose(ds[0]["observation.state"], torch.zeros(2))
    assert torch.allclose(ds[5]["observation.state"], torch.full((2,), 11.0))
    assert ds[5]["observation.images.cam"].shape == (3, 48, 64)


def test_writer_fencing_blocks_stale_writer_commit(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    """A writer that loses .lerobot_writing to a newer session is fenced with GoosefsCommitConflictError."""
    del mock_goosefs_cluster
    gfs_uri = "gfs://mock:9200/datasets/fencing_demo"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }

    w1 = GoosefsDatasetWriter.create(
        repo_id="local/fencing_demo",
        fps=10,
        features=features,
        root=gfs_uri,
        use_videos=False,
        staging_dir=tmp_path / "s1",
    )
    for i in range(3):
        w1.add_frame(
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.zeros(2, dtype=np.float32),
                "task": "t0",
            }
        )
    w1.save_episode()
    w1.sync_checkpoint()  # commits v1 while holding lock

    # Another session takes over lock and commits v2.
    w2 = GoosefsDatasetWriter.resume(
        repo_id="local/fencing_demo",
        root=gfs_uri,
        staging_dir=tmp_path / "s2",
    )
    for _ in range(2):
        w2.add_frame(
            {
                "observation.state": np.full(2, 99.0, dtype=np.float32),
                "action": np.zeros(2, dtype=np.float32),
                "task": "t1",
            }
        )
    w2.save_episode()
    m2 = w2.finalize()
    assert m2.version == 2

    # Stale w1 must be fenced when attempting to finalize.
    with pytest.raises(GoosefsCommitConflictError):
        w1.finalize()

    store = create_remote_dataset_store(gfs_uri)
    latest = find_latest_commit(store)
    assert latest is not None and latest.version == 2
    store.close()


def test_writer_reference_video_mode_end_to_end(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    """Reference video mode indexes existing MP4s on GooseFS without re-encoding and reads back via #4576."""
    del mock_goosefs_cluster
    raw_mp4 = create_constant_fps_mp4(tmp_path / "raw.mp4", num_frames=20, fps=10, width=64, height=48)

    video_root = "gfs://mock:9200/raw-videos"
    vstore = create_remote_dataset_store(video_root)
    vstore.put_file(raw_mp4, "front/clip0.mp4", overwrite=True, atomic=False)
    vstore.close()

    ds_uri = "gfs://mock:9200/datasets/ref_video_ds"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        "observation.images.front": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channels"],
        },
    }

    writer = GoosefsDatasetWriter.create(
        repo_id="local/ref_video_ds",
        fps=10,
        features=features,
        root=ds_uri,
        video_mode="reference",
        video_root=video_root,
        staging_dir=tmp_path / "ref_staging",
    )
    for i in range(5):
        writer.add_frame(
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(-i), dtype=np.float32),
                "task": "ref-task",
            }
        )
    writer.save_episode(
        video_refs={
            "observation.images.front": ExternalVideoReference(
                source_path="front/clip0.mp4",
                from_timestamp=0.5,
                to_timestamp=1.0,
            )
        }
    )
    manifest = writer.finalize()
    assert manifest.total_episodes == 1
    assert manifest.total_frames == 5

    # No videos/ directory should have been created inside the dataset root.
    dstore = create_remote_dataset_store(ds_uri)
    assert dstore.list_files("videos", recursive=True) == []
    info = json.loads(dstore.read_bytes(INFO_REL_PATH).decode("utf-8"))
    assert info["storage_format"] == "goosefs"
    assert info["video_mode"] == "reference"
    assert info["video_root"] == video_root
    dstore.close()

    # Stock LeRobotDataset reads reference frames directly from video_root!
    ds = LeRobotDataset("local/ref_video_ds", root=ds_uri, return_uint8=True)
    assert len(ds) == 5
    sample = ds[2]
    assert sample["observation.images.front"].shape == (3, 48, 64)
    assert sample["observation.images.front"].dtype == torch.uint8


def test_convert_cli_publishes_local_v3_dataset(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    del mock_goosefs_cluster
    local_root = tmp_path / "src_v3"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    src = LeRobotDataset.create("local/conv", fps=10, features=features, root=local_root, use_videos=False)
    for i in range(4):
        src.add_frame(
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(i * 2), dtype=np.float32),
                "task": "convert-task",
            }
        )
    src.save_episode()
    src.finalize()

    out_uri = "gfs://mock:9200/datasets/converted_cli"
    rc = convert_main(
        [
            "--root",
            str(local_root),
            "--out",
            out_uri,
            "--storage-option",
            "goosefs_write_type=CACHE_THROUGH",
        ]
    )
    assert rc == 0

    # Refuses overwrite without --overwrite.
    with pytest.raises(FileExistsError):
        convert_dataset_to_goosefs(out_root=out_uri, local_root=local_root, overwrite=False)

    ds = LeRobotDataset("local/conv", root=out_uri)
    assert len(ds) == 4
    assert torch.allclose(ds[3]["action"], torch.full((2,), 6.0))
