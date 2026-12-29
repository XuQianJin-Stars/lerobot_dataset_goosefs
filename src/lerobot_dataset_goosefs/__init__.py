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
"""LeRobot dataset storage plugin (PR #4576) and fsspec integration for GooseFS.

Keep this initializer thin per LeRobot's plugin discovery contract: only register
the ``"goosefs"`` storage format here and lazily resolve all other public symbols
via PEP 562 ``__getattr__``.
"""

from __future__ import annotations

import importlib
from typing import Any

from lerobot.datasets.storage import register_dataset_reader

GOOSEFS_STORAGE_FORMAT = "goosefs"

register_dataset_reader(GOOSEFS_STORAGE_FORMAT, "lerobot_dataset_goosefs.reader")

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # URI utilities
    "DEFAULT_GOOSEFS_MASTER_PORT": ("lerobot_dataset_goosefs.uri", "DEFAULT_GOOSEFS_MASTER_PORT"),
    "GOOSEFS_URI_PREFIXES": ("lerobot_dataset_goosefs.uri", "GOOSEFS_URI_PREFIXES"),
    "is_goosefs_uri": ("lerobot_dataset_goosefs.uri", "is_goosefs_uri"),
    "normalize_goosefs_uri": ("lerobot_dataset_goosefs.uri", "normalize_goosefs_uri"),
    "parse_goosefs_uri": ("lerobot_dataset_goosefs.uri", "parse_goosefs_uri"),
    # Storage, adapters, commit log, and uploader
    "ExternalVideoReference": ("lerobot_dataset_goosefs.storage", "ExternalVideoReference"),
    "GoosefsCommitConflictError": ("lerobot_dataset_goosefs.storage", "GoosefsCommitConflictError"),
    "GoosefsCommitManifest": ("lerobot_dataset_goosefs.storage", "GoosefsCommitManifest"),
    "GoosefsOpenDalAdapter": ("lerobot_dataset_goosefs.storage", "GoosefsOpenDalAdapter"),
    "GoosefsSdkAdapter": ("lerobot_dataset_goosefs.storage", "GoosefsSdkAdapter"),
    "GoosefsStorageConfig": ("lerobot_dataset_goosefs.storage", "GoosefsStorageConfig"),
    "RemoteDatasetStore": ("lerobot_dataset_goosefs.storage", "RemoteDatasetStore"),
    "RemoteShardUploader": ("lerobot_dataset_goosefs.storage", "RemoteShardUploader"),
    "create_remote_dataset_store": ("lerobot_dataset_goosefs.storage", "create_remote_dataset_store"),
    # fsspec integration
    "GoosefsFsspecFile": ("lerobot_dataset_goosefs.fsspec_fs", "GoosefsFsspecFile"),
    "GoosefsFsspecFileSystem": ("lerobot_dataset_goosefs.fsspec_fs", "GoosefsFsspecFileSystem"),
    "register_goosefs_fsspec": ("lerobot_dataset_goosefs.fsspec_fs", "register_goosefs_fsspec"),
    # Reader (#4576)
    "GoosefsDatasetReader": ("lerobot_dataset_goosefs.reader", "GoosefsDatasetReader"),
    "localize_root": ("lerobot_dataset_goosefs.reader", "localize_root"),
    # Writer & distributed production
    "GoosefsDatasetWriter": ("lerobot_dataset_goosefs.writer", "GoosefsDatasetWriter"),
    "DistributedJobSpec": ("lerobot_dataset_goosefs.distributed", "DistributedJobSpec"),
    "EpisodeReceipt": ("lerobot_dataset_goosefs.distributed", "EpisodeReceipt"),
    "GoosefsDistributedWriter": ("lerobot_dataset_goosefs.distributed", "GoosefsDistributedWriter"),
    # Converter
    "convert_dataset_to_goosefs": ("lerobot_dataset_goosefs.convert", "convert_dataset_to_goosefs"),
}

__all__ = ["GOOSEFS_STORAGE_FORMAT", *_LAZY_EXPORTS]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
