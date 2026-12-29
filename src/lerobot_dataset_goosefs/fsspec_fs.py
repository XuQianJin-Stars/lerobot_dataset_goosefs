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
"""``fsspec`` filesystem implementation for ``gfs://`` and ``goosefs://`` URIs.

Registered automatically via the ``[project.entry-points."fsspec.specs"]`` table
in ``pyproject.toml`` so ``fsspec.core.url_to_fs("gfs://...")`` and LeRobot's
``StreamingLeRobotDataset(..., data_root="gfs://...")`` work without explicit
registration imports.
"""

from __future__ import annotations

import io
import threading
from typing import Any

import fsspec
from fsspec.spec import AbstractBufferedFile, AbstractFileSystem

from .storage import (
    KNOWN_STORAGE_OPTION_KEYS,
    GoosefsSdkAdapter,
    RemoteDatasetStore,
    create_remote_dataset_store,
)
from .uri import parse_goosefs_uri

_fsspec_registered = False
_fsspec_register_lock = threading.Lock()


class GoosefsFsspecFile(AbstractBufferedFile):
    """Read-only seekable file backed by :meth:`RemoteDatasetStore.read_range`."""

    def __init__(
        self,
        fs: GoosefsFsspecFileSystem,
        path: str,
        mode: str = "rb",
        block_size: int | str = "default",
        autocommit: bool = True,
        cache_type: str = "readahead",
        **kwargs: Any,
    ) -> None:
        if "w" in mode or "a" in mode or "+" in mode:
            raise NotImplementedError(
                "GoosefsFsspecFile is read-only; write datasets via GoosefsDatasetWriter "
                "or GoosefsDistributedWriter."
            )
        super().__init__(
            fs,
            path,
            mode=mode,
            block_size=block_size,
            autocommit=autocommit,
            cache_type=cache_type,
            **kwargs,
        )

    def _fetch_range(self, start: int, end: int) -> bytes:
        length = max(0, end - start)
        if length == 0:
            return b""
        rel = self.fs._strip_protocol_to_rel(self.path)
        return self.fs._store.read_range(rel, start, length)


class GoosefsFsspecFileSystem(AbstractFileSystem):
    """Read-only ``fsspec`` filesystem bridging ``gfs://`` and ``goosefs://`` to GooseFS."""

    protocol = ("gfs", "goosefs")

    def __init__(
        self,
        *args: Any,
        store: RemoteDatasetStore | None = None,
        root_uri: str | None = None,
        **storage_options: Any,
    ) -> None:
        super().__init__(*args, **storage_options)
        # Injected stores are already rooted at the dataset. URL-created stores are rooted at
        # goosefs_root, and URL paths are cluster-absolute, so only that root prefix is removed.
        self._dataset_rooted = store is not None
        if store is not None:
            self._store = store
        else:
            gfs_opts = {
                k: str(v)
                for k, v in storage_options.items()
                if k in KNOWN_STORAGE_OPTION_KEYS and v is not None
            }
            target_uri = root_uri or "goosefs:///"
            self._store = create_remote_dataset_store(target_uri, storage_options=gfs_opts)

    @classmethod
    def _strip_protocol(cls, path: str | list[str]) -> Any:
        if isinstance(path, list):
            return [cls._strip_protocol(p) for p in path]
        text = str(path)
        if text.startswith(("gfs://", "goosefs://")):
            _, _, norm_path = parse_goosefs_uri(text)
            return norm_path
        return "/" + text.lstrip("/")

    @staticmethod
    def _get_kwargs_from_urls(path: str) -> dict[str, Any]:
        if path.startswith(("gfs://", "goosefs://")):
            scheme, authority, _ = parse_goosefs_uri(path)
            root_uri = f"{scheme}://{authority or ''}/"
            return {"root_uri": root_uri}
        return {}

    def _strip_protocol_to_rel(self, path: str) -> str:
        stripped = str(self._strip_protocol(path))
        if self._dataset_rooted:
            prefix = self._store.config.base_path.rstrip("/")
        else:
            prefix = self._store.config.goosefs_root.rstrip("/")
        if prefix and prefix != "/" and stripped.startswith(prefix + "/"):
            return stripped[len(prefix) + 1 :]
        if prefix and stripped == prefix:
            return ""
        return stripped.lstrip("/")

    def exists(self, path: str, **kwargs: Any) -> bool:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        return self._store.exists(rel)

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        if isinstance(self._store, GoosefsSdkAdapter):
            return self._store.stat_info(rel)
        if not self._store.exists(rel):
            raise FileNotFoundError(path)
        size = self._store.stat_size(rel)
        return {"name": self._strip_protocol(path), "size": size, "type": "file"}

    def ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        files = self._store.list_files(rel, recursive=False)
        if not detail:
            return ["/" + f.lstrip("/") for f in files]
        return [self.info(f) for f in files]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **kwargs: Any) -> bytes:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        if start is None and end is None:
            return self._store.read_bytes(rel)
        size = self._store.stat_size(rel)
        s = 0 if start is None else (max(0, size + start) if start < 0 else start)
        e = size if end is None else (max(0, size + end) if end < 0 else min(end, size))
        return self._store.read_range(rel, s, max(0, e - s))

    def _open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        autocommit: bool = True,
        cache_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> io.BufferedIOBase | AbstractBufferedFile:
        return GoosefsFsspecFile(
            self,
            path,
            mode=mode,
            block_size=block_size or "default",
            autocommit=autocommit,
            cache_options=cache_options,
            **kwargs,
        )


def register_goosefs_fsspec() -> None:
    """Explicitly register ``gfs://`` and ``goosefs://`` with ``fsspec`` (idempotent)."""
    global _fsspec_registered
    if _fsspec_registered:
        return
    with _fsspec_register_lock:
        if _fsspec_registered:
            return
        for scheme in ("gfs", "goosefs"):
            fsspec.register_implementation(scheme, GoosefsFsspecFileSystem, clobber=True)
        _fsspec_registered = True
