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
"""End-to-end tests for LeRobot PR #4576 plugin discovery and fsspec.specs entry points."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset

from lerobot_dataset_goosefs import GoosefsDatasetReader, GoosefsDatasetWriter


def test_fresh_process_lerobot_4576_auto_discovery_and_thin_init() -> None:
    """Stock lerobot discovers lerobot_dataset_goosefs automatically without importing heavy SDKs."""
    script = textwrap.dedent(
        """
        import sys
        from importlib.metadata import distributions
        from lerobot.datasets import storage

        names = [d.metadata.get("Name", "") for d in distributions()]
        assert "lerobot_dataset_goosefs" in names, f"Missing exact underscore dist name: {names}"

        assert "lerobot_dataset_goosefs" not in sys.modules
        storage._discover_plugin_readers()
        assert storage._DATASET_READER_MODULES.get("goosefs") == "lerobot_dataset_goosefs.reader"
        # Thin __init__.py contract: discovery must not eagerly import heavy reader/SDK modules.
        assert "lerobot_dataset_goosefs.reader" not in sys.modules
        assert "lerobot_dataset_goosefs.storage" not in sys.modules
        assert "goosefs" not in sys.modules
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_fresh_process_fsspec_entry_points_auto_discovery() -> None:
    """fsspec automatically resolves gfs:// and goosefs:// from [project.entry-points."fsspec.specs"]."""
    script = textwrap.dedent(
        """
        import sys
        import fsspec

        assert "lerobot_dataset_goosefs" not in sys.modules
        cls_gfs = fsspec.get_filesystem_class("gfs")
        cls_goosefs = fsspec.get_filesystem_class("goosefs")
        assert cls_gfs is cls_goosefs
        assert cls_gfs.__module__ == "lerobot_dataset_goosefs.fsspec_fs"
        assert cls_gfs.__name__ == "GoosefsFsspecFileSystem"
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_stock_lerobot_dataset_loads_goosefs_via_4576_plugin(mock_goosefs_cluster: Path) -> None:
    """Writing via GoosefsDatasetWriter and opening via stock LeRobotDataset works end-to-end."""
    del mock_goosefs_cluster
    root_uri = "gfs://mock-master:9200/datasets/plugin_demo"
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }

    writer = GoosefsDatasetWriter.create(
        repo_id="local/plugin_demo",
        fps=10,
        features=features,
        root=root_uri,
        use_videos=False,
    )
    for ep in range(2):
        for i in range(5):
            val = float(ep * 10 + i)
            writer.add_frame(
                {
                    "observation.state": np.full(3, val, dtype=np.float32),
                    "action": np.full(2, -val, dtype=np.float32),
                    "task": f"task-{ep}",
                }
            )
        writer.save_episode()
    manifest = writer.finalize()
    assert manifest.version == 1
    assert manifest.total_episodes == 2
    assert manifest.total_frames == 10

    # Open through stock LeRobotDataset with the remote gfs:// URI.
    ds = LeRobotDataset("local/plugin_demo", root=root_uri)
    assert isinstance(ds.reader, GoosefsDatasetReader)
    assert len(ds) == 10
    assert ds.num_episodes == 2

    item0 = ds[0]
    assert torch.allclose(item0["observation.state"], torch.zeros(3))
    assert item0["task"] == "task-0"

    item7 = ds[7]
    assert torch.allclose(item7["observation.state"], torch.full((3,), 12.0))
    assert torch.allclose(item7["action"], torch.full((2,), -12.0))
    assert item7["task"] == "task-1"


def test_reader_pickling_for_dataloader_workers(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    """GoosefsDatasetReader round-trips through pickle cleanly for DataLoader workers."""
    import pickle

    del mock_goosefs_cluster
    root_uri = "gfs://mock-master:9200/datasets/pickle_demo"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    writer = GoosefsDatasetWriter.create(
        repo_id="local/pickle_demo",
        fps=10,
        features=features,
        root=root_uri,
        use_videos=False,
        staging_dir=tmp_path / "staging",
    )
    for i in range(6):
        writer.add_frame(
            {
                "observation.state": np.array([float(i), float(i + 1)], dtype=np.float32),
                "action": np.array([float(-i), 0.0], dtype=np.float32),
                "task": "pick",
            }
        )
    writer.save_episode()
    writer.finalize()

    ds = LeRobotDataset("local/pickle_demo", root=root_uri)
    # Touch reader before pickling to populate runtime caches/handles.
    before = ds[3]
    restored_reader = pickle.loads(pickle.dumps(ds.reader))
    after = restored_reader.get_item(3)
    assert torch.equal(before["observation.state"], after["observation.state"])
    assert torch.equal(before["action"], after["action"])
    assert before["task"] == after["task"]
    restored_reader.close()
