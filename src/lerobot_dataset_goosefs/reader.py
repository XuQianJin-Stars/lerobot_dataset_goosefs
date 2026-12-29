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
"""LeRobot #4576 storage backend reader and remote metadata localization for GooseFS.

Exposes the two module-level names required by ``lerobot.datasets.storage``:

- :data:`DATASET_READER` (:class:`GoosefsDatasetReader`, implementing ``BaseDatasetReader``)
- :func:`localize_root` (materializing ``meta/`` from a ``gfs://`` or ``goosefs://`` URI)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import posixpath
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import datasets
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.configs import DEFAULT_DEPTH_UNIT
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_reader import BaseDatasetReader
from lerobot.datasets.feature_utils import (
    check_delta_timestamps,
    get_delta_indices,
    get_hf_features_from_features,
)
from lerobot.datasets.io_utils import hf_transform_to_torch
from lerobot.datasets.utils import delta_window, resolve_episode_indices, shift_timestamps, task_name
from lerobot.datasets.video_utils import (
    FrameTimestampError,
    apply_rgb_transforms,
    convert_image_depth_units,
    decode_video_frames,
    depth_encoder_configs,
    dequantize_depth_frames,
    image_depth_units,
    normalize_rgb_frames,
)
from lerobot.utils.constants import HF_LEROBOT_HOME, LANGUAGE_COLUMNS, PAD_TIME
from lerobot.utils.import_utils import get_safe_default_video_backend

from .fsspec_fs import GoosefsFsspecFileSystem, register_goosefs_fsspec
from .storage import (
    INFO_REL_PATH,
    RemoteDatasetStore,
    create_remote_dataset_store,
    find_latest_commit,
    materialize_committed_metadata,
)
from .uri import is_goosefs_uri

logger = logging.getLogger(__name__)

GOOSEFS_STORAGE_FORMAT = "goosefs"
DEFAULT_PARQUET_CACHE_SIZE = 16
DEFAULT_VIDEO_DECODER_CACHE_SIZE = 64


def localize_root(
    repo_id: str | None,
    root: str | Path,
    revision: str | None = None,
    *,
    token: str | bool | None = None,
    force_cache_sync: bool = False,
    storage_options: dict[str, str] | None = None,
) -> Path:
    """Materialize ``meta/`` from a GooseFS dataset URI into a local cache directory.

    Conforms to LeRobot's PR #4576 plugin contract: raises ``FileNotFoundError``
    when ``root`` is not a GooseFS URI or holds a dataset with a different
    non-default ``storage_format`` (e.g. ``"lance"``), so other registered
    backends can probe it.
    """
    del repo_id, revision, token
    if not is_goosefs_uri(root):
        raise FileNotFoundError(f"Not a GooseFS URI: {root!r}")

    store = create_remote_dataset_store(root, storage_options=storage_options)
    try:
        latest_commit = find_latest_commit(store)
        if latest_commit is None and not store.exists(INFO_REL_PATH):
            raise FileNotFoundError(f"GooseFS dataset metadata not found at {store.root_uri}/{INFO_REL_PATH}")

        digest = hashlib.sha256(f"{store.config.master_addr}:{store.config.base_path}".encode()).hexdigest()[
            :16
        ]
        local_dir = HF_LEROBOT_HOME / "cache" / "goosefs" / digest
        info_local = local_dir / INFO_REL_PATH
        version_marker = local_dir / ".goosefs_commit_version"

        cached_version: int | None = None
        if version_marker.is_file():
            with contextlib.suppress(ValueError, OSError):
                cached_version = int(version_marker.read_text(encoding="utf-8").strip())

        needs_sync = force_cache_sync or not info_local.is_file()
        if latest_commit is not None and cached_version != latest_commit.version:
            needs_sync = True

        if needs_sync:
            local_dir.mkdir(parents=True, exist_ok=True)
            manifest = materialize_committed_metadata(store, local_dir, latest_commit=latest_commit)
            if manifest is not None:
                version_marker.write_text(str(manifest.version), encoding="utf-8")
            elif version_marker.is_file():
                version_marker.unlink()

        raw_info = json.loads(info_local.read_text(encoding="utf-8"))
        declared_format = raw_info.get("storage_format")
        if declared_format not in (None, "lerobot", GOOSEFS_STORAGE_FORMAT):
            raise FileNotFoundError(
                f"Dataset at {store.root_uri!r} declares storage_format={declared_format!r}, "
                f"not {GOOSEFS_STORAGE_FORMAT!r}."
            )
        if declared_format != GOOSEFS_STORAGE_FORMAT:
            # Stamp the localized cache copy only (remote meta/info.json stays untouched)
            # so plain v3 Parquet/MP4 datasets stored on GooseFS dispatch to this reader.
            raw_info["storage_format"] = GOOSEFS_STORAGE_FORMAT
            info_local.write_text(json.dumps(raw_info, indent=4), encoding="utf-8")

        return local_dir
    finally:
        store.close()


def _decode_frames_from_av_container(
    container: av.container.InputContainer,
    timestamps: list[float],
    tolerance_s: float,
    *,
    video_label: str,
    return_uint8: bool = False,
    is_depth: bool = False,
) -> torch.Tensor:
    """Decode requested timestamps from an open PyAV container with LeRobot timestamp semantics."""
    if not timestamps:
        raise ValueError("timestamps must be non-empty")

    first_ts = min(timestamps)
    last_ts = max(timestamps)
    stream = container.streams.video[0]
    time_base = stream.time_base
    if time_base is None:
        raise FrameTimestampError(f"Video stream in {video_label} has no time_base.")

    # Seek slightly before first_ts to land on the preceding keyframe.
    seek_pts = max(0, int(first_ts / float(time_base)))
    container.seek(seek_pts, any_frame=False, backward=True, stream=stream)

    loaded_frames: list[torch.Tensor] = []
    loaded_ts: list[float] = []
    for frame in container.decode(video=0):
        if frame.pts is None:
            continue
        current_ts = float(frame.pts * time_base)
        if current_ts < first_ts - tolerance_s - 0.5:
            continue
        if is_depth:
            arr = frame.to_ndarray(format="gray16le")
            loaded_frames.append(torch.from_numpy(arr).unsqueeze(0).contiguous())
        else:
            arr = frame.to_ndarray(format="rgb24")
            loaded_frames.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
        loaded_ts.append(current_ts)
        if current_ts >= last_ts + tolerance_s:
            break

    if not loaded_frames:
        raise FrameTimestampError(
            f"No frames could be decoded from {video_label} in the timestamp range [{first_ts}, {last_ts}]."
        )

    query_ts = torch.tensor(timestamps, dtype=torch.float64)
    loaded_ts_t = torch.tensor(loaded_ts, dtype=torch.float64)
    dist = torch.cdist(query_ts[:, None], loaded_ts_t[:, None], p=1)
    min_, argmin_ = dist.min(1)

    is_within_tol = min_ <= tolerance_s
    if not is_within_tol.all():
        raise FrameTimestampError(
            f"One or several query timestamps violate tolerance ({min_[~is_within_tol]} >= {tolerance_s=}).\n"
            f"queried timestamps: {query_ts}\nloaded timestamps: {loaded_ts_t}\nvideo: {video_label}"
        )

    closest_frames = torch.stack([loaded_frames[int(idx)] for idx in argmin_])
    return normalize_rgb_frames(closest_frames, return_uint8 or is_depth)


class GoosefsDatasetReader(BaseDatasetReader):
    """In-place map-style reader for LeRobot datasets stored on GooseFS (or local disk).

    Implements LeRobot's :class:`~lerobot.datasets.dataset_reader.BaseDatasetReader`
    contract for PR #4576:

    - Reads Parquet shards on demand from GooseFS via ``RemoteDatasetStore`` /
      ``GoosefsFsspecFileSystem`` (LRU-cached per DataLoader worker, zero full download).
    - Decodes video frames in place over seekable GooseFS range streams via PyAV
      (with per-worker LRU container caching and batched multi-camera decoding).
    - Supports both standard v3 sharded MP4s and ``video_mode="reference"`` datasets.
    - Fully picklable so ``torch.utils.data.DataLoader(num_workers > 0)`` workers
      lazily open independent GooseFS connections.
    """

    def __init__(
        self,
        *,
        meta: LeRobotDatasetMetadata,
        root: str | Path,
        episodes: list[int] | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        image_transforms: Callable | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        return_uint8: bool = False,
        depth_output_unit: str = DEFAULT_DEPTH_UNIT,
        token: str | bool | None = None,
        video_backend: str | None = None,
        video_decoder_cache_size: int | None = None,
        storage_options: dict[str, str] | None = None,
        parquet_cache_size: int = DEFAULT_PARQUET_CACHE_SIZE,
    ) -> None:
        del revision, token
        self._meta = meta
        self._root_str = str(root)
        self._is_remote = is_goosefs_uri(self._root_str)
        self._storage_options = dict(storage_options) if storage_options else None
        self.episodes = resolve_episode_indices(episodes, meta.total_episodes)
        self._tolerance_s = tolerance_s
        self._return_uint8 = return_uint8
        self._depth_output_unit = depth_output_unit
        self.set_image_transforms(image_transforms)

        configured_vb = (
            video_backend
            or (self._storage_options.get("goosefs_video_backend") if self._storage_options else None)
            or get_safe_default_video_backend()
        )
        self._video_backend = configured_vb
        self._decoder_cache_size = (
            video_decoder_cache_size
            if video_decoder_cache_size is not None
            else DEFAULT_VIDEO_DECODER_CACHE_SIZE
        )
        self._parquet_cache_size = max(1, parquet_cache_size)

        self.delta_indices: dict[str, list[int]] | None = None
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, meta.fps, tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, meta.fps)

        self._hf_features = get_hf_features_from_features(meta.features)
        self._depth_encoder_configs = depth_encoder_configs(meta)
        self._image_depth_units = image_depth_units(meta)

        # Read optional reference-video fields directly from localized meta/info.json
        # (stock LeRobot DatasetInfo ignores unknown fields on load).
        self._video_mode: str | None = None
        self._video_root: str | None = None
        info_path = Path(meta.root) / INFO_REL_PATH
        if info_path.is_file():
            with contextlib.suppress(Exception):
                raw_info = json.loads(info_path.read_text(encoding="utf-8"))
                self._video_mode = raw_info.get("video_mode")
                self._video_root = raw_info.get("video_root")

        # Build compact episode boundary index from materialized metadata.
        self._meta.ensure_readable()
        selected_eps = (
            list(range(self._meta.total_episodes)) if self.episodes is None else list(self.episodes)
        )
        self._selected_episodes: list[int] = selected_eps
        self._ep_from: dict[int, int] = {}
        self._ep_to: dict[int, int] = {}
        self._ep_data_path: dict[int, str] = {}
        lengths: list[int] = []
        for ep_idx in selected_eps:
            ep = self._meta.episodes[ep_idx]
            ds_from = int(ep["dataset_from_index"])
            ds_to = int(ep["dataset_to_index"])
            self._ep_from[ep_idx] = ds_from
            self._ep_to[ep_idx] = ds_to
            self._ep_data_path[ep_idx] = str(self._meta.get_data_file_path(ep_idx))
            lengths.append(ds_to - ds_from)

        self._cum_lengths = np.cumsum(lengths, dtype=np.int64) if lengths else np.zeros(0, dtype=np.int64)
        self._total_frames = int(self._cum_lengths[-1]) if len(self._cum_lengths) > 0 else 0
        self._abs_to_rel_cache: dict[int, int] | None = None

        # Runtime worker-local state (never pickled).
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self._lock = threading.RLock()
        self._store: RemoteDatasetStore | None = None
        self._fs: GoosefsFsspecFileSystem | None = None
        self._video_stores: dict[str, tuple[RemoteDatasetStore, GoosefsFsspecFileSystem]] = {}
        self._parquet_cache: OrderedDict[str, tuple[datasets.Dataset, dict[int, int]]] = OrderedDict()
        self._av_cache: OrderedDict[str, tuple[av.container.InputContainer, Any, threading.Lock]] = (
            OrderedDict()
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for key in (
            "_lock",
            "_store",
            "_fs",
            "_video_stores",
            "_parquet_cache",
            "_av_cache",
            "_abs_to_rel_cache",
        ):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._abs_to_rel_cache = None
        self._init_runtime_state()

    def close(self) -> None:
        """Close open video decoders and GooseFS client connections."""
        with self._lock:
            for container, fh, entry_lock in self._av_cache.values():
                with entry_lock:
                    with contextlib.suppress(Exception):
                        container.close()
                    with contextlib.suppress(Exception):
                        fh.close()
            self._av_cache.clear()
            self._parquet_cache.clear()
            if self._store is not None:
                with contextlib.suppress(Exception):
                    self._store.close()
                self._store = None
                self._fs = None
            for store, _ in self._video_stores.values():
                with contextlib.suppress(Exception):
                    store.close()
            self._video_stores.clear()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    @property
    def num_frames(self) -> int:
        return self._total_frames

    @property
    def num_episodes(self) -> int:
        return len(self._selected_episodes)

    @property
    def absolute_to_relative_idx(self) -> Mapping[int, int] | None:
        if self.episodes is None:
            return None
        if self._abs_to_rel_cache is None:
            mapping: dict[int, int] = {}
            rel = 0
            for ep_idx in self._selected_episodes:
                for abs_i in range(self._ep_from[ep_idx], self._ep_to[ep_idx]):
                    mapping[abs_i] = rel
                    rel += 1
            self._abs_to_rel_cache = mapping
        return self._abs_to_rel_cache

    def _get_store_and_fs(self) -> tuple[RemoteDatasetStore, GoosefsFsspecFileSystem]:
        if self._store is not None and self._fs is not None:
            return self._store, self._fs
        with self._lock:
            if self._store is None or self._fs is None:
                self._store = create_remote_dataset_store(
                    self._root_str, storage_options=self._storage_options
                )
                self._fs = GoosefsFsspecFileSystem(store=self._store)
            return self._store, self._fs

    def _get_video_store_and_fs(self, root_uri: str) -> tuple[RemoteDatasetStore, GoosefsFsspecFileSystem]:
        clean = root_uri.rstrip("/")
        if self._is_remote and clean == self._root_str.rstrip("/"):
            return self._get_store_and_fs()
        with self._lock:
            cached = self._video_stores.get(clean)
            if cached is not None:
                return cached
            store = create_remote_dataset_store(clean, storage_options=self._storage_options)
            fs = GoosefsFsspecFileSystem(store=store)
            self._video_stores[clean] = (store, fs)
            return store, fs

    def _resolve_relative_index(self, rel_idx: int) -> tuple[int, int]:
        """Map a relative dataset index to ``(episode_index, absolute_index)``."""
        if rel_idx < 0:
            rel_idx += self._total_frames
        if rel_idx < 0 or rel_idx >= self._total_frames:
            raise IndexError(f"Index {rel_idx} out of range for dataset of length {self._total_frames}")
        pos = int(np.searchsorted(self._cum_lengths, rel_idx, side="right"))
        ep_idx = self._selected_episodes[pos]
        ep_start_rel = int(self._cum_lengths[pos - 1]) if pos > 0 else 0
        offset_in_ep = rel_idx - ep_start_rel
        abs_idx = self._ep_from[ep_idx] + offset_in_ep
        return ep_idx, abs_idx

    def _load_parquet_shard(self, data_rel_path: str) -> tuple[datasets.Dataset, dict[int, int]]:
        """Load one Parquet shard (from GooseFS or local disk) into an LRU cache."""
        with self._lock:
            cached = self._parquet_cache.get(data_rel_path)
            if cached is not None:
                self._parquet_cache.move_to_end(data_rel_path)
                return cached

        if self._is_remote:
            store, fs = self._get_store_and_fs()
            full_path = posixpath.join(store.config.base_path.rstrip("/"), data_rel_path.lstrip("/"))
            with fs.open(full_path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                schema_names = set(pf.schema_arrow.names)
                self._validate_language_columns(schema_names)
                table = pf.read()
        else:
            local_pq = Path(self._root_str) / data_rel_path
            pf = pq.ParquetFile(local_pq)
            schema_names = set(pf.schema_arrow.names)
            self._validate_language_columns(schema_names)
            table = pf.read()

        # Cast/align table to HF features schema when compatible.
        target_schema = self._hf_features.arrow_schema
        available_cols = set(table.column_names)
        select_cols = [field.name for field in target_schema if field.name in available_cols]
        table = table.select(select_cols)
        if set(select_cols) == set(target_schema.names):
            with contextlib.suppress(pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
                table = table.cast(target_schema)

        hf_ds = datasets.Dataset(table, info=datasets.DatasetInfo(features=self._hf_features))
        hf_ds.set_transform(hf_transform_to_torch)

        abs_indices = table.column("index").to_pylist()
        abs_to_row = {int(abs_i): row_i for row_i, abs_i in enumerate(abs_indices)}

        entry = (hf_ds, abs_to_row)
        with self._lock:
            self._parquet_cache[data_rel_path] = entry
            self._parquet_cache.move_to_end(data_rel_path)
            while len(self._parquet_cache) > self._parquet_cache_size:
                self._parquet_cache.popitem(last=False)
        return entry

    def _validate_language_columns(self, schema_names: set[str]) -> None:
        missing = sorted(set(LANGUAGE_COLUMNS) & schema_names - set(self._hf_features))
        if missing:
            raise ValueError(
                f"Dataset Parquet files contain language feature(s) missing from metadata: {missing}."
            )

    def _get_query_indices(
        self, abs_idx: int, ep_idx: int
    ) -> tuple[dict[str, list[int]], dict[str, torch.Tensor]]:
        ep_start = self._ep_from[ep_idx]
        ep_end = self._ep_to[ep_idx]
        assert self.delta_indices is not None
        query_indices: dict[str, list[int]] = {}
        padding: dict[str, torch.Tensor] = {}
        for key, delta_idx in self.delta_indices.items():
            query_indices[key], padding[f"{PAD_TIME}.{key}"] = delta_window(
                abs_idx, delta_idx, ep_start, ep_end
            )
        return query_indices, padding

    def _resolve_video_spec(self, ep_idx: int, vid_key: str) -> tuple[str, str]:
        """Return ``(kind, location)`` where kind is ``'gfs'``, ``'fsspec'``, or ``'local'``."""
        ep = self._meta.episodes[ep_idx]
        if self._video_mode == "reference" and f"videos/{vid_key}/source_path" in ep:
            rel = str(ep[f"videos/{vid_key}/source_path"]).lstrip("/")
            video_root = self._video_root or self._root_str
            if is_goosefs_uri(video_root):
                return "gfs", f"{video_root.rstrip('/')}/{rel}"
            if "://" in video_root:
                return "fsspec", f"{video_root.rstrip('/')}/{rel}"
            return "local", str(Path(video_root).expanduser() / rel)

        rel = str(self._meta.get_video_file_path(ep_idx, vid_key)).lstrip("/")
        if self._is_remote:
            return "gfs", f"{self._root_str.rstrip('/')}/{rel}"
        return "local", str(Path(self._root_str) / rel)

    def _open_cached_av_container(
        self, kind: str, location: str
    ) -> tuple[av.container.InputContainer, threading.Lock]:
        with self._lock:
            cached = self._av_cache.get(location)
            if cached is not None:
                self._av_cache.move_to_end(location)
                return cached[0], cached[2]

        if kind == "gfs":
            # Split dataset/video root vs relative path.
            if self._is_remote and location.startswith(self._root_str.rstrip("/") + "/"):
                store, fs = self._get_store_and_fs()
                rel = location[len(self._root_str.rstrip("/")) + 1 :]
                full_path = posixpath.join(store.config.base_path.rstrip("/"), rel)
                fh = fs.open(full_path, "rb")
            elif (
                self._video_root
                and is_goosefs_uri(self._video_root)
                and location.startswith(self._video_root.rstrip("/") + "/")
            ):
                store, fs = self._get_video_store_and_fs(self._video_root)
                rel = location[len(self._video_root.rstrip("/")) + 1 :]
                full_path = posixpath.join(store.config.base_path.rstrip("/"), rel)
                fh = fs.open(full_path, "rb")
            else:
                register_goosefs_fsspec()
                fs_obj, fs_path = fsspec.core.url_to_fs(location, **(self._storage_options or {}))
                fh = fs_obj.open(fs_path, "rb")
        else:
            fs_obj, fs_path = fsspec.core.url_to_fs(location)
            fh = fs_obj.open(fs_path, "rb")

        container = av.open(fh, mode="r")
        entry_lock = threading.Lock()
        with self._lock:
            self._av_cache[location] = (container, fh, entry_lock)
            self._av_cache.move_to_end(location)
            while len(self._av_cache) > self._decoder_cache_size:
                _, (old_container, old_fh, old_lock) = self._av_cache.popitem(last=False)
                with old_lock:
                    with contextlib.suppress(Exception):
                        old_container.close()
                    with contextlib.suppress(Exception):
                        old_fh.close()
        return container, entry_lock

    def _decode_video_cluster(
        self,
        kind: str,
        location: str,
        timestamps: list[float],
        *,
        vid_key: str,
        is_depth: bool,
    ) -> torch.Tensor:
        if kind == "local":
            decoded = decode_video_frames(
                Path(location),
                timestamps,
                self._tolerance_s,
                self._video_backend,
                return_uint8=self._return_uint8,
                is_depth=is_depth,
            )
        else:
            container, entry_lock = self._open_cached_av_container(kind, location)
            with entry_lock:
                decoded = _decode_frames_from_av_container(
                    container,
                    timestamps,
                    self._tolerance_s,
                    video_label=location,
                    return_uint8=self._return_uint8,
                    is_depth=is_depth,
                )
        if is_depth:
            decoded = dequantize_depth_frames(
                decoded, self._depth_encoder_configs[vid_key], self._depth_output_unit
            )
        return decoded

    def _query_videos_batch(
        self,
        query_timestamps_list: list[dict[str, list[float]]],
        ep_idxs: list[int],
        *,
        max_working_set_bytes: int = 64 * 1024 * 1024,
    ) -> list[dict[str, torch.Tensor]]:
        n = len(query_timestamps_list)
        results: list[dict[str, torch.Tensor]] = [{} for _ in range(n)]
        video_keys = list(self._meta.video_keys)
        if not video_keys:
            return results

        def _estimate_frame_bytes(vid_key: str) -> int:
            shape = self._meta.features[vid_key].get("shape", (480, 640, 3))
            elems = 1
            for dim in shape:
                elems *= int(dim)
            return max(1, elems * (1 if self._return_uint8 else 4))

        def _decode_camera_batch(vid_key: str) -> tuple[str, dict[int, torch.Tensor]]:
            is_depth = vid_key in self._meta.depth_keys
            max_frames_per_chunk = max(1, max_working_set_bytes // _estimate_frame_bytes(vid_key))

            by_spec: dict[tuple[str, str], list[tuple[int, list[float]]]] = {}
            for item_i, (q_map, ep_idx) in enumerate(zip(query_timestamps_list, ep_idxs, strict=True)):
                if vid_key not in q_map:
                    continue
                ep = self._meta.episodes[ep_idx]
                shifted = shift_timestamps(q_map[vid_key], ep[f"videos/{vid_key}/from_timestamp"])
                spec = self._resolve_video_spec(ep_idx, vid_key)
                by_spec.setdefault(spec, []).append((item_i, shifted))

            per_item: dict[int, torch.Tensor] = {}
            for (kind, location), reqs in by_spec.items():
                unique_key_to_ts: dict[int, float] = {}
                for _, ts_list in reqs:
                    for ts in ts_list:
                        k = round(ts * 1_000_000)
                        if k not in unique_key_to_ts:
                            unique_key_to_ts[k] = ts

                sorted_keys = sorted(unique_key_to_ts, key=lambda k: unique_key_to_ts[k])
                clusters: list[list[int]] = []
                current: list[int] = []
                for key in sorted_keys:
                    if current and (
                        len(current) >= max_frames_per_chunk
                        or unique_key_to_ts[key] - unique_key_to_ts[current[-1]] > 1.0
                    ):
                        clusters.append(current)
                        current = []
                    current.append(key)
                if current:
                    clusters.append(current)

                decoded_by_key: dict[int, torch.Tensor] = {}
                for cluster in clusters:
                    decoded = self._decode_video_cluster(
                        kind,
                        location,
                        [unique_key_to_ts[key] for key in cluster],
                        vid_key=vid_key,
                        is_depth=is_depth,
                    )
                    for key, frame in zip(cluster, decoded, strict=True):
                        decoded_by_key[key] = frame

                for item_i, ts_list in reqs:
                    frames = [decoded_by_key[round(ts * 1_000_000)] for ts in ts_list]
                    per_item[item_i] = frames[0] if len(frames) == 1 else torch.stack(frames)

            return vid_key, per_item

        if len(video_keys) == 1:
            vk, mapping = _decode_camera_batch(video_keys[0])
            for item_i, tensor in mapping.items():
                results[item_i][vk] = tensor
        else:
            with ThreadPoolExecutor(max_workers=len(video_keys)) as pool:
                futures = [pool.submit(_decode_camera_batch, vk) for vk in video_keys]
                for fut in futures:
                    vk, mapping = fut.result()
                    for item_i, tensor in mapping.items():
                        results[item_i][vk] = tensor

        return results

    def get_item(self, idx: int) -> dict[str, Any]:
        return self.get_items([idx])[0]

    def get_items(self, indices: list[int]) -> list[dict[str, Any]]:
        if not indices:
            return []

        n = len(indices)
        resolved = [self._resolve_relative_index(i) for i in indices]
        ep_idxs = [ep_idx for ep_idx, _ in resolved]
        abs_idxs = [abs_idx for _, abs_idx in resolved]

        # Group base-row fetches by Parquet shard so each shard is touched once per batch.
        items: list[dict[str, Any]] = [{} for _ in range(n)]
        by_shard: dict[str, list[tuple[int, int]]] = {}
        for item_i, (ep_idx, abs_idx) in enumerate(resolved):
            by_shard.setdefault(self._ep_data_path[ep_idx], []).append((item_i, abs_idx))

        for shard_path, reqs in by_shard.items():
            hf_ds, abs_to_row = self._load_parquet_shard(shard_path)
            row_ids = [abs_to_row[abs_i] for _, abs_i in reqs]
            batch = hf_ds[row_ids]
            for local_pos, (item_i, _) in enumerate(reqs):
                items[item_i] = {key: batch[key][local_pos] for key in batch}

        # Delta windows: tabular gather + timestamp lookup.
        query_indices_per_item: list[dict[str, list[int]] | None] = [None] * n
        video_key_set = set(self._meta.video_keys)
        if self.delta_indices is not None:
            for i in range(n):
                q_idx, padding = self._get_query_indices(abs_idxs[i], ep_idxs[i])
                query_indices_per_item[i] = q_idx
                items[i].update(padding)

                # Gather tabular delta windows from the episode's shard (all delta indices are clamped to the episode).
                non_video = {k: v for k, v in q_idx.items() if k not in video_key_set}
                if non_video:
                    hf_ds, abs_to_row = self._load_parquet_shard(self._ep_data_path[ep_idxs[i]])
                    for key, q_abs_list in non_video.items():
                        row_ids = [abs_to_row[a] for a in q_abs_list]
                        col_vals = hf_ds.select_columns(key)[row_ids][key]
                        items[i][key] = torch.stack(col_vals)

        # Video decoding.
        if self._meta.video_keys:
            query_timestamps_list: list[dict[str, list[float]]] = []
            for i in range(n):
                q_idx = query_indices_per_item[i]
                cur_ts = float(items[i]["timestamp"])
                q_ts_map: dict[str, list[float]] = {}
                hf_ds_for_ts: tuple[datasets.Dataset, dict[int, int]] | None = None
                for vid_key in self._meta.video_keys:
                    if q_idx is not None and vid_key in q_idx:
                        if hf_ds_for_ts is None:
                            hf_ds_for_ts = self._load_parquet_shard(self._ep_data_path[ep_idxs[i]])
                        hf_ds, abs_to_row = hf_ds_for_ts
                        row_ids = [abs_to_row[a] for a in q_idx[vid_key]]
                        ts_vals = hf_ds.select_columns("timestamp")[row_ids]["timestamp"]
                        q_ts_map[vid_key] = [float(t) for t in ts_vals]
                    else:
                        q_ts_map[vid_key] = [cur_ts]
                query_timestamps_list.append(q_ts_map)

            batch_videos = self._query_videos_batch(query_timestamps_list, ep_idxs)
            for item, vid_dict in zip(items, batch_videos, strict=True):
                item.update(vid_dict)

        for item in items:
            apply_rgb_transforms(item, self._image_transforms, self._meta.camera_keys, self._meta.depth_keys)
            convert_image_depth_units(item, self._image_depth_units, self._depth_output_unit)
            item["task"] = task_name(self._meta.tasks, item["task_index"])

        return items


DATASET_READER = GoosefsDatasetReader
