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
"""Shared mocks and dataset builders for lerobot_dataset_goosefs tests."""

from __future__ import annotations

import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest


class MockURIStatus:
    """Mimics real GooseFS SDK URIStatus (with both bool fields and bound methods)."""

    def __init__(self, path: str, local_path: Path, *, completed: bool = True) -> None:
        self.path = path
        self._is_dir = local_path.is_dir()
        self._completed = completed
        self.folder = self._is_dir
        self.completed = completed
        stat = local_path.stat()
        self.length = 0 if self._is_dir else stat.st_size
        self.last_modification_time_ms = int(stat.st_mtime * 1000)
        self.file_id = stat.st_ino

    def is_folder(self) -> bool:
        return self._is_dir

    def is_completed(self) -> bool:
        return self._completed


class _MockFileWriter:
    def __init__(self, target: Path, incomplete_set: set[Path]) -> None:
        self._target = target
        self._incomplete = incomplete_set
        self._target.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._target.open("wb")
        self._incomplete.add(self._target)

    def write(self, data: bytes) -> int:
        return self._fh.write(data)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
        self._incomplete.discard(self._target)

    def cancel(self) -> None:
        if not self._fh.closed:
            self._fh.close()
        self._incomplete.discard(self._target)
        if self._target.exists():
            self._target.unlink()

    def __enter__(self) -> _MockFileWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.cancel()
        else:
            self.close()


class _MockFileReader:
    def __init__(self, target: Path) -> None:
        if not target.is_file():
            raise FileNotFoundError(str(target))
        self._fh = target.open("rb")

    def read(self, size: int = -1) -> bytes:
        return self._fh.read(size)

    def read_at(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> _MockFileReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class MockGoosefs:
    """In-process local-disk mock of the ``goosefs.Goosefs`` PyO3 client."""

    backing_root: Path | None = None
    incomplete_paths: set[Path] = set()

    def __init__(self, config: Any) -> None:
        self.config = config
        assert self.backing_root is not None, "MockGoosefs.backing_root must be configured by fixture"
        self._root = self.backing_root

    def _resolve(self, full_path: str) -> Path:
        clean = full_path.lstrip("/")
        return self._root / clean if clean else self._root

    def exists(self, full_path: str) -> bool:
        return self._resolve(full_path).exists()

    def mkdir(self, full_path: str, *, recursive: bool = True) -> None:
        self._resolve(full_path).mkdir(parents=recursive, exist_ok=True)

    def get_status(self, full_path: str) -> MockURIStatus:
        target = self._resolve(full_path)
        if not target.exists():
            raise FileNotFoundError(full_path)
        return MockURIStatus(full_path, target, completed=(target not in self.incomplete_paths))

    def list_status(self, full_path: str) -> list[MockURIStatus]:
        target = self._resolve(full_path)
        if not target.exists():
            return []
        if target.is_file():
            return [MockURIStatus(full_path, target, completed=(target not in self.incomplete_paths))]
        out: list[MockURIStatus] = []
        base = full_path.rstrip("/")
        for child in sorted(target.iterdir()):
            child_uri = f"{base}/{child.name}" if base else f"/{child.name}"
            out.append(MockURIStatus(child_uri, child, completed=(child not in self.incomplete_paths)))
        return out

    def list_status_grouped(
        self, full_path: str, *, recursive: bool = True
    ) -> dict[str, list[MockURIStatus]]:
        target = self._resolve(full_path)
        if not target.exists():
            return {}
        out: list[MockURIStatus] = []
        for path in sorted(target.rglob("*") if recursive else target.iterdir()):
            rel = path.relative_to(self._root).as_posix()
            out.append(MockURIStatus(f"/{rel}", path, completed=(path not in self.incomplete_paths)))
        return {full_path: out}

    def create_file(
        self,
        full_path: str,
        *,
        write_type: str = "CACHE_THROUGH",
        block_size_bytes: int = 64 * 1024 * 1024,
        recursive: bool = True,
    ) -> _MockFileWriter:
        del write_type, block_size_bytes, recursive
        target = self._resolve(full_path)
        if target.exists():
            raise MockAlreadyExists(f"AlreadyExists: {full_path}")
        return _MockFileWriter(target, self.incomplete_paths)

    def open_file(self, full_path: str) -> _MockFileReader:
        return _MockFileReader(self._resolve(full_path))

    def read_range(self, full_path: str, offset: int, length: int) -> bytes:
        target = self._resolve(full_path)
        if not target.is_file():
            raise FileNotFoundError(full_path)
        with target.open("rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    def rename(self, src: str, dst: str) -> None:
        src_p = self._resolve(src)
        dst_p = self._resolve(dst)
        if not src_p.exists():
            raise FileNotFoundError(src)
        # GooseFS Master rename is strictly atomic no-replace.
        if dst_p.exists():
            raise MockAlreadyExists(f"AlreadyExists: {dst}")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        os.link(src_p, dst_p)
        src_p.unlink()

    def delete(self, full_path: str, *, recursive: bool = False, unchecked: bool = False) -> None:
        del unchecked
        target = self._resolve(full_path)
        if not target.exists():
            return
        if target.is_dir():
            if recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            target.unlink()

    def batch_delete(self, full_paths: list[str]) -> None:
        for p in full_paths:
            self.delete(p, recursive=False, unchecked=True)


class MockRpcError(OSError):
    pass


class MockIoError(OSError):
    pass


class MockMasterUnavailable(OSError):
    pass


class MockNoWorkerAvailable(OSError):
    pass


class MockAlreadyExists(OSError):
    pass


class MockConfig:
    def __init__(self, master_addr: str, *, properties: dict[str, str] | None = None) -> None:
        self.master_addr = master_addr
        self.properties = dict(properties or {})


@pytest.fixture
def mock_goosefs_cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a local-disk mock ``goosefs`` SDK module and isolate ``HF_LEROBOT_HOME``."""
    backing = tmp_path / "goosefs_cluster"
    backing.mkdir(parents=True, exist_ok=True)
    MockGoosefs.backing_root = backing
    MockGoosefs.incomplete_paths = set()

    import importlib.machinery

    exc_mod = types.ModuleType("goosefs.exceptions")
    exc_mod.__spec__ = importlib.machinery.ModuleSpec("goosefs.exceptions", None)
    exc_mod.RpcError = MockRpcError  # type: ignore[attr-defined]
    exc_mod.IoError = MockIoError  # type: ignore[attr-defined]
    exc_mod.MasterUnavailable = MockMasterUnavailable  # type: ignore[attr-defined]
    exc_mod.NoWorkerAvailable = MockNoWorkerAvailable  # type: ignore[attr-defined]
    exc_mod.AlreadyExists = MockAlreadyExists  # type: ignore[attr-defined]

    gfs_mod = types.ModuleType("goosefs")
    gfs_mod.__spec__ = importlib.machinery.ModuleSpec("goosefs", None)
    gfs_mod.Goosefs = MockGoosefs  # type: ignore[attr-defined]
    gfs_mod.Config = MockConfig  # type: ignore[attr-defined]
    gfs_mod.exceptions = exc_mod  # type: ignore[attr-defined]
    gfs_mod.enable_tracing = lambda level="info": None  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "goosefs", gfs_mod)
    monkeypatch.setitem(sys.modules, "goosefs.exceptions", exc_mod)

    # Isolate HF_LEROBOT_HOME so cached metadata/staging never collides across tests.
    lerobot_home = tmp_path / "lerobot_home"
    lerobot_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(lerobot_home))
    import lerobot.utils.constants as lr_const

    monkeypatch.setattr(lr_const, "HF_LEROBOT_HOME", lerobot_home)
    import lerobot_dataset_goosefs.reader as gfs_reader
    import lerobot_dataset_goosefs.storage as gfs_storage

    monkeypatch.setattr(gfs_storage, "HF_LEROBOT_HOME", lerobot_home)
    monkeypatch.setattr(gfs_reader, "HF_LEROBOT_HOME", lerobot_home)

    # Clear fsspec instance cache so fresh cluster backing roots are always picked up.
    import fsspec

    from lerobot_dataset_goosefs.fsspec_fs import GoosefsFsspecFileSystem

    GoosefsFsspecFileSystem.clear_instance_cache()
    fsspec.register_implementation("gfs", GoosefsFsspecFileSystem, clobber=True)
    fsspec.register_implementation("goosefs", GoosefsFsspecFileSystem, clobber=True)

    return backing


def create_constant_fps_mp4(
    output_path: Path,
    *,
    num_frames: int = 20,
    fps: int = 10,
    width: int = 64,
    height: int = 48,
) -> Path:
    """Create a deterministic zero-based constant-FPS MP4 file for video tests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output_path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "5", "crf": "18"}
        for idx in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (idx * 12) % 256
            img[:, :, 1] = 80
            img[:, :, 2] = 255 - ((idx * 10) % 256)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output_path
