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
"""Tests for GoosefsDistributedWriter (preallocated, dynamic, restart, reference video)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from lerobot.datasets import LeRobotDataset

from lerobot_dataset_goosefs import (
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsDistributedWriter,
    create_remote_dataset_store,
)

from .conftest import create_constant_fps_mp4


def test_distributed_preallocated_zero_rewrite_and_readback(mock_goosefs_cluster: Path) -> None:
    del mock_goosefs_cluster
    gfs_uri = "gfs://mock:9200/datasets/dist_prealloc"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }

    driver = GoosefsDistributedWriter(gfs_uri, job_id="job-pre")
    driver.init_job(
        repo_id="local/dist_prealloc",
        fps=10,
        features=features,
        mode="preallocated",
        tasks=["pick", "place"],
        episode_lengths=[4, 6],
    )
    assert driver.pending_episodes() == [0, 1]

    # Independent worker instances write out-of-order with zero shared locks.
    w1 = GoosefsDistributedWriter(gfs_uri, job_id="job-pre")
    w1.write_episode(
        1,
        [
            {
                "observation.state": np.full(2, float(10 + i), dtype=np.float32),
                "action": np.full(2, float(-i), dtype=np.float32),
                "task": "place",
            }
            for i in range(6)
        ],
    )
    assert driver.completed_episodes() == {1}
    assert driver.pending_episodes() == [0]

    # Re-running episode 1 skips cleanly via receipt idempotency.
    rec1 = w1.write_episode(1, [], skip_if_completed=True)
    assert rec1.length == 6

    w0 = GoosefsDistributedWriter(gfs_uri, job_id="job-pre")
    w0.write_episode(
        0,
        [
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(i), dtype=np.float32),
                "task": "pick",
            }
            for i in range(4)
        ],
    )

    info = driver.commit()
    assert info.total_episodes == 2
    assert info.total_frames == 10
    assert info.storage_format == "goosefs"

    # Duplicate commit must fail with GoosefsCommitConflictError.
    with pytest.raises((FileNotFoundError, GoosefsCommitConflictError)):
        driver.commit()

    ds = LeRobotDataset("local/dist_prealloc", root=gfs_uri)
    assert len(ds) == 10
    assert ds[0]["task"] == "pick"
    assert ds[4]["task"] == "place"
    assert torch.allclose(ds[6]["observation.state"], torch.full((2,), 12.0))


def test_distributed_dynamic_remap_on_commit(mock_goosefs_cluster: Path) -> None:
    del mock_goosefs_cluster
    gfs_uri = "gfs://mock:9200/datasets/dist_dynamic"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }

    driver = GoosefsDistributedWriter(gfs_uri, job_id="job-dyn")
    driver.init_job(
        repo_id="local/dist_dynamic",
        fps=10,
        features=features,
        mode="dynamic",
    )

    # Workers write disjoint episodes with different local task vocabularies.
    w = GoosefsDistributedWriter(gfs_uri, job_id="job-dyn")
    w.write_episode(
        0,
        [
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.zeros(2, dtype=np.float32),
                "task": "task-alpha",
            }
            for i in range(3)
        ],
    )
    w.write_episode(
        1,
        [
            {
                "observation.state": np.full(2, float(100 + i), dtype=np.float32),
                "action": np.ones(2, dtype=np.float32),
                "task": "task-beta",
            }
            for i in range(4)
        ],
    )

    info = driver.commit()
    assert info.total_episodes == 2
    assert info.total_frames == 7
    assert info.total_tasks == 2

    ds = LeRobotDataset("local/dist_dynamic", root=gfs_uri)
    assert len(ds) == 7
    assert [int(ds[i]["index"]) for i in range(7)] == list(range(7))
    assert ds[2]["task"] == "task-alpha"
    assert ds[3]["task"] == "task-beta"
    assert torch.allclose(ds[5]["observation.state"], torch.full((2,), 102.0))


def test_distributed_reference_video_mode_end_to_end(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    del mock_goosefs_cluster
    raw_mp4 = create_constant_fps_mp4(tmp_path / "dist_raw.mp4", num_frames=20, fps=10, width=64, height=48)
    video_root = "gfs://mock:9200/dist-raw-videos"
    vstore = create_remote_dataset_store(video_root)
    vstore.put_file(raw_mp4, "cam/ep0.mp4", overwrite=True, atomic=False)
    vstore.close()

    gfs_uri = "gfs://mock:9200/datasets/dist_ref_video"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        "observation.images.cam": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channels"],
        },
    }

    driver = GoosefsDistributedWriter(gfs_uri, job_id="job-ref")
    driver.init_job(
        repo_id="local/dist_ref_video",
        fps=10,
        features=features,
        mode="preallocated",
        video_mode="reference",
        video_root=video_root,
        tasks=["dist-ref"],
        episode_lengths=[5],
    )
    driver.write_episode(
        0,
        [
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(-i), dtype=np.float32),
                "task": "dist-ref",
            }
            for i in range(5)
        ],
        video_refs={
            "observation.images.cam": ExternalVideoReference(
                source_path="cam/ep0.mp4",
                from_timestamp=0.2,
                to_timestamp=0.7,
            )
        },
    )
    driver.commit()

    ds = LeRobotDataset("local/dist_ref_video", root=gfs_uri, return_uint8=True)
    assert len(ds) == 5
    sample = ds[1]
    assert sample["observation.images.cam"].shape == (3, 48, 64)
    assert sample["observation.images.cam"].dtype == torch.uint8
