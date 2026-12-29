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
"""Tests for GoosefsDatasetReader (#4576), localize_root, and fsspec StreamingLeRobotDataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset, StreamingLeRobotDataset
from lerobot.utils.constants import PAD_TIME

from lerobot_dataset_goosefs import (
    GoosefsDatasetReader,
    convert_dataset_to_goosefs,
    create_remote_dataset_store,
    localize_root,
)


def _create_local_video_dataset(
    local_root: Path, *, num_episodes: int = 2, ep_len: int = 6
) -> LeRobotDataset:
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
        "observation.images.front": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channels"],
        },
    }
    ds = LeRobotDataset.create(
        repo_id="local/video_parity",
        fps=10,
        features=features,
        root=local_root,
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    for ep in range(num_episodes):
        for i in range(ep_len):
            img = np.zeros((48, 64, 3), dtype=np.uint8)
            img[:, :, 0] = (ep * 60 + i * 20) % 256
            img[:, :, 1] = 100
            img[:, :, 2] = 200
            ds.add_frame(
                {
                    "observation.state": np.full(3, float(ep * 10 + i), dtype=np.float32),
                    "action": np.full(2, float(-(ep * 10 + i)), dtype=np.float32),
                    "observation.images.front": img,
                    "task": f"task-{ep}",
                }
            )
        ds.save_episode()
    ds.finalize()
    return ds


def test_localize_root_ignores_non_goosefs_and_foreign_formats(mock_goosefs_cluster: Path) -> None:
    del mock_goosefs_cluster
    with pytest.raises(FileNotFoundError, match="Not a GooseFS URI"):
        localize_root("local/x", "s3://bucket/dataset")

    # A dataset on GooseFS declaring storage_format="lance" must not be claimed by goosefs.
    lance_uri = "gfs://mock:9200/datasets/lance_on_gfs"
    store = create_remote_dataset_store(lance_uri)
    store.put_bytes(
        json.dumps({"codebase_version": "v3.0", "storage_format": "lance"}).encode("utf-8"),
        "meta/info.json",
        overwrite=True,
        atomic=False,
    )
    store.close()
    with pytest.raises(FileNotFoundError, match="storage_format='lance'"):
        localize_root("local/lance", lance_uri)


def test_reader_full_parity_with_stock_lerobot_dataset_including_videos_and_deltas(
    mock_goosefs_cluster: Path, tmp_path: Path
) -> None:
    """GoosefsDatasetReader matches stock DatasetReader on tabular, video, delta_timestamps, and episodes."""
    del mock_goosefs_cluster
    local_root = tmp_path / "local_ds"
    _create_local_video_dataset(local_root, num_episodes=2, ep_len=6)

    gfs_uri = "gfs://mock:9200/datasets/video_parity"
    convert_dataset_to_goosefs(out_root=gfs_uri, local_root=local_root)

    delta_timestamps = {
        "observation.state": [-0.1, 0.0],
        "observation.images.front": [-0.1, 0.0],
        "action": [0.0, 0.1],
    }

    ref_ds = LeRobotDataset(
        "local/video_parity",
        root=local_root,
        episodes=[1],
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
        return_uint8=True,
    )
    gfs_ds = LeRobotDataset(
        "local/video_parity",
        root=gfs_uri,
        episodes=[1],
        delta_timestamps=delta_timestamps,
        return_uint8=True,
    )

    assert isinstance(gfs_ds.reader, GoosefsDatasetReader)
    assert len(gfs_ds) == len(ref_ds) == 6
    assert gfs_ds.num_episodes == 1
    assert gfs_ds.reader.absolute_to_relative_idx == ref_ds.reader.absolute_to_relative_idx

    # Compare single-item and batched get_items() parity.
    for idx in [0, 3, 5]:
        ref_item = ref_ds[idx]
        gfs_item = gfs_ds[idx]
        assert torch.allclose(gfs_item["observation.state"], ref_item["observation.state"])
        assert torch.allclose(gfs_item["action"], ref_item["action"])
        assert torch.equal(
            gfs_item[f"{PAD_TIME}.observation.state"], ref_item[f"{PAD_TIME}.observation.state"]
        )
        assert torch.equal(gfs_item[f"{PAD_TIME}.action"], ref_item[f"{PAD_TIME}.action"])
        assert gfs_item["task"] == ref_item["task"]
        assert gfs_item["observation.images.front"].shape == ref_item["observation.images.front"].shape
        assert gfs_item["observation.images.front"].dtype == torch.uint8
        assert torch.equal(gfs_item["observation.images.front"], ref_item["observation.images.front"])

    batch = gfs_ds.reader.get_items([0, 2, 2, 5])
    assert len(batch) == 4
    assert torch.equal(batch[1]["observation.images.front"], batch[2]["observation.images.front"])


def test_reader_handles_plain_v3_dataset_uploaded_without_storage_format(
    mock_goosefs_cluster: Path, tmp_path: Path
) -> None:
    """A plain LeRobot v3 dataset (no storage_format) copied onto GooseFS is readable in place."""
    del mock_goosefs_cluster
    local_root = tmp_path / "plain_v3"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    ds_local = LeRobotDataset.create(
        "local/plain_v3", fps=10, features=features, root=local_root, use_videos=False
    )
    for i in range(4):
        ds_local.add_frame(
            {
                "observation.state": np.full(2, float(i), dtype=np.float32),
                "action": np.full(2, float(-i), dtype=np.float32),
                "task": "plain",
            }
        )
    ds_local.save_episode()
    ds_local.finalize()

    # Copy raw v3 files to GooseFS WITHOUT stamping storage_format.
    gfs_uri = "gfs://mock:9200/datasets/plain_v3"
    store = create_remote_dataset_store(gfs_uri)
    for fpath in sorted(local_root.rglob("*")):
        if fpath.is_file():
            store.put_file(fpath, fpath.relative_to(local_root).as_posix(), overwrite=True, atomic=False)
    store.close()

    ds_remote = LeRobotDataset("local/plain_v3", root=gfs_uri)
    assert isinstance(ds_remote.reader, GoosefsDatasetReader)
    assert len(ds_remote) == 4
    assert torch.allclose(ds_remote[3]["observation.state"], torch.full((2,), 3.0))


def test_streaming_lerobot_dataset_reads_goosefs_via_fsspec_entry_point(
    mock_goosefs_cluster: Path, tmp_path: Path
) -> None:
    """Stock StreamingLeRobotDataset streams Parquet + MP4 byte ranges from gfs:// via fsspec.specs."""
    del mock_goosefs_cluster
    local_root = tmp_path / "stream_src"
    _create_local_video_dataset(local_root, num_episodes=2, ep_len=5)

    gfs_uri = "gfs://mock:9200/datasets/stream_target"
    store = create_remote_dataset_store(gfs_uri)
    for fpath in sorted(local_root.rglob("*")):
        if fpath.is_file():
            store.put_file(fpath, fpath.relative_to(local_root).as_posix(), overwrite=True, atomic=False)
    store.close()

    # Copy only meta/ locally (no local data/ or videos/) so StreamingLeRobotDataset must fetch from gfs://.
    meta_only = tmp_path / "meta_only"
    (meta_only / "meta").mkdir(parents=True)
    for fpath in (local_root / "meta").rglob("*"):
        if fpath.is_file():
            dest = meta_only / fpath.relative_to(local_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(fpath.read_bytes())

    stream_ds = StreamingLeRobotDataset(
        "local/video_parity",
        root=meta_only,
        data_root=gfs_uri,
        shuffle=False,
        buffer_size=2,
        video_backend="pyav",
        decode_threads=1,
    )
    samples = list(stream_ds)
    assert len(samples) == 10
    assert sorted(int(s["index"]) for s in samples) == list(range(10))
    assert samples[0]["observation.images.front"].shape == (3, 48, 64)
