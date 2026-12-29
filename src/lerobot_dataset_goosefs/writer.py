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
"""Crash-safe GooseFS dataset writer (create, record, resume, reference video mode, atomic commits).

Wraps LeRobot's local :class:`~lerobot.datasets.dataset_metadata.LeRobotDatasetMetadata`
and :class:`~lerobot.datasets.dataset_writer.DatasetWriter` on a local staging directory,
uploads sealed Parquet/MP4 shards asynchronously via :class:`RemoteShardUploader`, and
publishes metadata atomically via the GooseFS commit log (``meta/commits/{version:012d}.json``)
with ``"storage_format": "goosefs"`` so resulting datasets open directly in stock
``LeRobotDataset(repo_id, root="gfs://...")`` via PR #4576 plugin discovery.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import shutil
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import av
import datasets
import numpy as np
import pyarrow.parquet as pq
from lerobot.configs import DepthEncoderConfig, RGBEncoderConfig
from lerobot.datasets.compute_stats import compute_episode_stats, get_feature_stats, sample_indices
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_writer import DatasetWriter
from lerobot.datasets.feature_utils import get_hf_features_from_features, validate_frame
from lerobot.datasets.image_writer import write_image
from lerobot.datasets.io_utils import embed_images
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_IMAGE_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
)
from lerobot.datasets.video_utils import StreamingVideoEncoder
from lerobot.streaming.mp4 import Mp4Index, fetch_mp4_index, synthesize_mp4

from .reader import GOOSEFS_STORAGE_FORMAT
from .storage import (
    DEFAULT_RETAINED_GENERATIONS,
    INFO_REL_PATH,
    STATS_REL_PATH,
    TASKS_REL_PATH,
    TMP_PREFIX,
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsCommitManifest,
    RemoteDatasetStore,
    RemoteShardUploader,
    acquire_writer_lock,
    commit_rel_path,
    create_remote_dataset_store,
    find_latest_commit,
    generation_rel_dir,
    materialize_committed_metadata,
    project_v3_metadata_view,
    prune_old_generations,
    release_writer_lock,
    verify_writer_lock,
)
from .uri import is_goosefs_uri

logger = logging.getLogger(__name__)

VideoMode = Literal["encode", "reference"]


class GoosefsDatasetWriter:
    """High-level sequential dataset writer targeting a ``gfs://`` or ``goosefs://`` URI.

    Records frames on local staging disk, uploads sealed Parquet/MP4 shards in the
    background, and commits dataset metadata atomically with writer lock fencing.
    """

    def __init__(
        self,
        *,
        meta: LeRobotDatasetMetadata,
        writer: DatasetWriter,
        store: RemoteDatasetStore,
        uploader: RemoteShardUploader,
        staging_root: Path,
        session_id: str,
        base_commit_version: int,
        video_mode: VideoMode = "encode",
        video_root: str | None = None,
        tolerance_s: float = 1e-4,
        storage_options: dict[str, str] | None = None,
        owns_store: bool = True,
        retained_generations: int = DEFAULT_RETAINED_GENERATIONS,
    ) -> None:
        self.meta = meta
        self._writer = writer
        self._store = store
        self._uploader = uploader
        self.staging_root = staging_root
        self.root_uri = store.root_uri
        self._session_id = session_id
        self._commit_version = base_commit_version
        self._video_mode = video_mode
        self._video_root = video_root
        self._tolerance_s = tolerance_s
        self._storage_options = dict(storage_options) if storage_options else None
        self._owns_store = owns_store
        self._retained_generations = retained_generations
        self._uploaded_rel_paths: set[str] = set()
        self._episodes_since_meta_sync = 0
        self._finalized = False
        self._mp4_index_cache: dict[str, Mp4Index] = {}
        self._ref_episode_frames: list[dict[str, Any]] = []

    @property
    def num_episodes(self) -> int:
        return self.meta.total_episodes

    @property
    def num_frames(self) -> int:
        return self.meta.total_frames

    @property
    def commit_version(self) -> int:
        return self._commit_version

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict[str, dict[str, Any]],
        root: str | Path,
        *,
        robot_type: str | None = None,
        use_videos: bool = True,
        tolerance_s: float = 1e-4,
        batch_encoding_size: int = 1,
        rgb_encoder: RGBEncoderConfig | None = None,
        depth_encoder: DepthEncoderConfig | None = None,
        encoder_threads: int | None = None,
        streaming_encoding: bool = False,
        encoder_queue_maxsize: int = 30,
        video_mode: VideoMode = "encode",
        video_root: str | None = None,
        storage_options: Mapping[str, str] | None = None,
        staging_dir: str | Path | None = None,
        chunks_size: int = DEFAULT_CHUNK_SIZE,
        data_files_size_in_mb: int = DEFAULT_DATA_FILE_SIZE_IN_MB,
        video_files_size_in_mb: int = DEFAULT_VIDEO_FILE_SIZE_IN_MB,
        _remote_store: RemoteDatasetStore | None = None,
    ) -> GoosefsDatasetWriter:
        """Create a new GooseFS-backed LeRobot dataset at ``root``."""
        if not is_goosefs_uri(root) and _remote_store is None:
            raise ValueError(
                f"GoosefsDatasetWriter.create() requires a gfs:// or goosefs:// URI, got {root!r}"
            )
        if video_mode not in ("encode", "reference"):
            raise ValueError(f"Unsupported video_mode={video_mode!r}; expected 'encode' or 'reference'.")
        if video_mode == "reference":
            if not video_root:
                raise ValueError("video_mode='reference' requires a non-empty `video_root`.")
            for fkey, fval in features.items():
                if fval.get("dtype") == "video" and (fval.get("info") or {}).get("is_depth_map"):
                    raise NotImplementedError(
                        f"Reference video mode does not support depth video key {fkey!r}."
                    )

        opts = dict(storage_options) if storage_options else None
        owns_store = _remote_store is None
        store = (
            _remote_store
            if _remote_store is not None
            else create_remote_dataset_store(root, storage_options=opts, staging_dir=staging_dir)
        )
        session_id = uuid.uuid4().hex[:12]

        try:
            if find_latest_commit(store) is not None or store.exists(INFO_REL_PATH):
                raise FileExistsError(
                    f"GooseFS dataset already exists at {store.root_uri}. "
                    "Use GoosefsDatasetWriter.resume() to append episodes."
                )

            acquire_writer_lock(store, session_id=session_id, base_version=0, allow_takeover=False)

            staging_root = (
                Path(staging_dir).expanduser()
                if staging_dir is not None
                else store.config.default_staging_root()
            )
            if staging_root.exists():
                shutil.rmtree(staging_root)

            # In reference mode, metadata still declares video features (`use_videos=True`),
            # while the writer skips encoding into local MP4s.
            writer_use_videos = use_videos and video_mode != "reference"
            meta = LeRobotDatasetMetadata.create(
                repo_id=repo_id,
                fps=fps,
                features=features,
                robot_type=robot_type,
                root=staging_root,
                use_videos=use_videos or video_mode == "reference",
                chunks_size=chunks_size,
                data_files_size_in_mb=data_files_size_in_mb,
                video_files_size_in_mb=video_files_size_in_mb,
            )
            meta.info.storage_format = GOOSEFS_STORAGE_FORMAT

            streaming_enc = (
                StreamingVideoEncoder(
                    fps=fps,
                    rgb_encoder=rgb_encoder,
                    depth_encoder=depth_encoder,
                    queue_maxsize=encoder_queue_maxsize,
                    encoder_threads=encoder_threads,
                )
                if streaming_encoding and writer_use_videos and len(meta.video_keys) > 0
                else None
            )
            writer = DatasetWriter(
                meta=meta,
                root=staging_root,
                rgb_encoder=rgb_encoder,
                depth_encoder=depth_encoder,
                encoder_threads=encoder_threads,
                batch_encoding_size=batch_encoding_size,
                streaming_encoder=streaming_enc,
                initial_frames=0,
            )
            uploader = RemoteShardUploader(
                store,
                delete_after_upload=not store.config.keep_staging,
            )
            return cls(
                meta=meta,
                writer=writer,
                store=store,
                uploader=uploader,
                staging_root=staging_root,
                session_id=session_id,
                base_commit_version=0,
                video_mode=video_mode,
                video_root=video_root,
                tolerance_s=tolerance_s,
                storage_options=opts,
                owns_store=owns_store,
            )
        except BaseException:
            with contextlib.suppress(Exception):
                release_writer_lock(store, session_id=session_id)
            if owns_store:
                with contextlib.suppress(Exception):
                    store.close()
            raise

    @classmethod
    def resume(
        cls,
        repo_id: str,
        root: str | Path,
        *,
        tolerance_s: float = 1e-4,
        batch_encoding_size: int = 1,
        rgb_encoder: RGBEncoderConfig | None = None,
        depth_encoder: DepthEncoderConfig | None = None,
        encoder_threads: int | None = None,
        streaming_encoding: bool = False,
        encoder_queue_maxsize: int = 30,
        storage_options: Mapping[str, str] | None = None,
        staging_dir: str | Path | None = None,
        _remote_store: RemoteDatasetStore | None = None,
    ) -> GoosefsDatasetWriter:
        """Resume recording onto an existing GooseFS dataset with crash recovery and shard rolling."""
        if not is_goosefs_uri(root) and _remote_store is None:
            raise ValueError(
                f"GoosefsDatasetWriter.resume() requires a gfs:// or goosefs:// URI, got {root!r}"
            )

        opts = dict(storage_options) if storage_options else None
        owns_store = _remote_store is None
        store = (
            _remote_store
            if _remote_store is not None
            else create_remote_dataset_store(root, storage_options=opts, staging_dir=staging_dir)
        )
        session_id = uuid.uuid4().hex[:12]

        try:
            latest_commit = find_latest_commit(store)
            base_version = latest_commit.version if latest_commit is not None else 0
            took_over = acquire_writer_lock(
                store,
                session_id=session_id,
                base_version=base_version,
                allow_takeover=not store.config.strict_lock,
            )

            staging_root = (
                Path(staging_dir).expanduser()
                if staging_dir is not None
                else store.config.default_staging_root()
            )
            staging_root.mkdir(parents=True, exist_ok=True)

            manifest = materialize_committed_metadata(store, staging_root, latest_commit=latest_commit)

            # Auto-heal interrupted v3 projection if commit log is ahead of v3 meta/* view.
            if manifest is not None:
                project_v3_metadata_view(store, staging_root, manifest, session_id=session_id)

            raw_info = json.loads((staging_root / INFO_REL_PATH).read_text(encoding="utf-8"))
            video_mode_raw = raw_info.get("video_mode")
            video_mode: VideoMode = "reference" if video_mode_raw == "reference" else "encode"
            video_root: str | None = raw_info.get("video_root")

            meta = LeRobotDatasetMetadata(repo_id=repo_id, root=staging_root)
            meta.info.storage_format = GOOSEFS_STORAGE_FORMAT

            # Clean orphan remote shards & residual temp files after taking over a crashed lock.
            if took_over:
                cls._cleanup_orphans(store, meta, base_version=base_version)

            # Ensure resuming starts on fresh Parquet and video shards so already-committed
            # immutable remote shards are never overwritten or concatenated onto.
            writer_use_videos = len(meta.video_keys) > 0 and video_mode != "reference"
            streaming_enc = (
                StreamingVideoEncoder(
                    fps=meta.fps,
                    rgb_encoder=rgb_encoder,
                    depth_encoder=depth_encoder,
                    queue_maxsize=encoder_queue_maxsize,
                    encoder_threads=encoder_threads,
                )
                if streaming_encoding and writer_use_videos
                else None
            )
            writer = DatasetWriter(
                meta=meta,
                root=staging_root,
                rgb_encoder=rgb_encoder,
                depth_encoder=depth_encoder,
                encoder_threads=encoder_threads,
                batch_encoding_size=batch_encoding_size,
                streaming_encoder=streaming_enc,
                initial_frames=meta.total_frames,
            )

            # Roll video shards on resume if retained local staging still holds committed MP4s.
            cls._roll_committed_shards_in_staging(staging_root, meta, writer)

            uploader = RemoteShardUploader(
                store,
                delete_after_upload=not store.config.keep_staging,
            )
            instance = cls(
                meta=meta,
                writer=writer,
                store=store,
                uploader=uploader,
                staging_root=staging_root,
                session_id=session_id,
                base_commit_version=base_version,
                video_mode=video_mode,
                video_root=video_root,
                tolerance_s=tolerance_s,
                storage_options=opts,
                owns_store=owns_store,
            )
            # Track already-committed remote files so we don't re-upload them.
            for rel in store.list_files("data", recursive=True):
                instance._uploaded_rel_paths.add(rel)
            for rel in store.list_files("videos", recursive=True):
                instance._uploaded_rel_paths.add(rel)
            return instance
        except BaseException:
            with contextlib.suppress(Exception):
                release_writer_lock(store, session_id=session_id)
            if owns_store:
                with contextlib.suppress(Exception):
                    store.close()
            raise

    @staticmethod
    def _cleanup_orphans(
        store: RemoteDatasetStore,
        meta: LeRobotDatasetMetadata,
        *,
        base_version: int,
    ) -> None:
        """Delete uncommitted temp files and orphan data/video shards not referenced by metadata."""
        meta.ensure_readable()
        referenced: set[str] = set()
        for ep_idx in range(meta.total_episodes):
            referenced.add(str(meta.get_data_file_path(ep_idx)))
            for vk in meta.video_keys:
                with contextlib.suppress(KeyError):
                    referenced.add(str(meta.get_video_file_path(ep_idx, vk)))

        to_delete: list[str] = []
        for prefix in ("data", "videos"):
            for rel in store.list_files(prefix, recursive=True):
                if rel not in referenced:
                    to_delete.append(rel)
        for rel in store.list_files("meta", recursive=True):
            name = Path(rel).name
            if name.startswith(TMP_PREFIX) or name.endswith(".bak"):
                to_delete.append(rel)
        if to_delete:
            logger.info("Cleaning %d orphan/temp remote file(s) on GooseFS resume.", len(to_delete))
            store.batch_delete(to_delete)
        if base_version > 0:
            prune_old_generations(store, latest_version=base_version)

    @staticmethod
    def _roll_committed_shards_in_staging(
        staging_root: Path,
        meta: LeRobotDatasetMetadata,
        writer: DatasetWriter,
    ) -> None:
        """Prevent resumed episodes from mutating/concatenating onto already-uploaded shards.

        Stock ``DatasetWriter`` automatically advances both ``data/file_index`` and
        ``videos/{key}/file_index`` from ``meta.episodes[-1]`` when ``writer._latest_episode``
        and ``meta.latest_episode`` are ``None``.
        """
        del staging_root
        if meta.total_episodes <= 0:
            return
        meta.ensure_readable()
        writer._latest_episode = None
        meta.latest_episode = None

    # ── Recording API ─────────────────────────────────────────────────────────

    def add_frame(self, frame: dict[str, Any]) -> None:
        """Add one frame to the current episode buffer."""
        if self._finalized:
            raise RuntimeError("Cannot call add_frame() after finalize().")
        if self._video_mode == "reference":
            frame_copy = dict(frame)
            ts = frame_copy.pop("timestamp", None)
            tabular_features = {k: v for k, v in self.meta.features.items() if v.get("dtype") != "video"}
            validate_frame(frame_copy, tabular_features)
            if ts is not None:
                frame_copy["timestamp"] = float(ts)
            self._ref_episode_frames.append(frame_copy)
            return
        self._writer.add_frame(frame)

    def save_episode(
        self,
        *,
        video_refs: Mapping[str, ExternalVideoReference] | None = None,
        compute_video_stats: bool = True,
    ) -> None:
        """Finalize the buffered episode, stage shards, and queue sealed shards for GooseFS upload."""
        if self._finalized:
            raise RuntimeError("Cannot call save_episode() after finalize().")

        if self._video_mode == "reference":
            self._save_reference_episode(video_refs=video_refs, compute_video_stats=compute_video_stats)
        else:
            if video_refs is not None:
                raise ValueError("video_refs is only supported when video_mode='reference'.")
            self._writer.save_episode()

        # Queue any newly sealed shards immediately; in encode mode, the active Parquet writer stays
        # open until shard roll or finalize().
        self._submit_sealed_shards(include_open_parquet=(self._video_mode == "reference"))

        self._episodes_since_meta_sync += 1
        interval = self._store.config.meta_sync_interval
        if interval > 0 and self._episodes_since_meta_sync >= interval:
            self.sync_checkpoint()
            self._episodes_since_meta_sync = 0

    def _save_reference_episode(
        self,
        *,
        video_refs: Mapping[str, ExternalVideoReference] | None,
        compute_video_stats: bool,
    ) -> None:
        if video_refs is None:
            raise ValueError("video_mode='reference' requires `video_refs` in save_episode().")
        if not self._ref_episode_frames:
            raise ValueError("Cannot save an empty episode; call add_frame() first.")

        video_keys = list(self.meta.video_keys)
        missing = [k for k in video_keys if k not in video_refs]
        extra = [k for k in video_refs if k not in video_keys]
        if missing or extra:
            raise ValueError(f"video_refs key mismatch: missing={missing}, unexpected={extra}")

        frames = self._ref_episode_frames
        ep_len = len(frames)
        ep_idx = self.meta.total_episodes
        ds_from = self.meta.total_frames
        ds_to = ds_from + ep_len

        ref_meta, ref_stats = self._validate_and_stat_reference_videos(
            video_refs=video_refs,
            episode_length=ep_len,
            compute_video_stats=compute_video_stats,
        )

        # Register tasks and assemble tabular columns.
        ep_tasks: list[str] = list(dict.fromkeys(str(f["task"]) for f in frames))
        self.meta.save_episode_tasks(ep_tasks)

        buf: dict[str, list[Any]] = {
            "timestamp": [],
            "frame_index": [],
            "episode_index": [],
            "index": [],
            "task_index": [],
        }
        image_keys = [k for k, v in self.meta.features.items() if v.get("dtype") == "image"]
        for fkey, fval in self.meta.features.items():
            if fkey in buf or fval.get("dtype") == "video":
                continue
            buf[fkey] = []

        for step_i, raw in enumerate(frames):
            ts = float(raw.get("timestamp", step_i / float(self.meta.fps)))
            t_idx = self.meta.get_task_index(str(raw["task"]))
            assert t_idx is not None
            buf["timestamp"].append(ts)
            buf["frame_index"].append(step_i)
            buf["episode_index"].append(ep_idx)
            buf["index"].append(ds_from + step_i)
            buf["task_index"].append(int(t_idx))
            for fkey, fval in self.meta.features.items():
                if fkey in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
                    continue
                dtype = fval.get("dtype")
                if dtype == "video":
                    continue
                if dtype == "image":
                    img_path = self.staging_root / DEFAULT_IMAGE_PATH.format(
                        image_key=fkey, episode_index=ep_idx, frame_index=step_i
                    )
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                    write_image(raw[fkey], img_path)
                    buf[fkey].append(str(img_path))
                else:
                    buf[fkey].append(raw[fkey])

        # Compute tabular stats and merge reference video stats.
        ep_data_for_stats: dict[str, list[str] | np.ndarray] = {}
        for k, vals in buf.items():
            dtype = self.meta.features[k].get("dtype")
            if dtype == "image":
                ep_data_for_stats[k] = [str(p) for p in vals]
            elif dtype in ("string", "language"):
                continue
            else:
                arr = np.asarray(vals)
                if arr.ndim == 1:
                    arr = arr[:, None]
                ep_data_for_stats[k] = arr
        ep_stats = compute_episode_stats(ep_data_for_stats, self.meta.features)
        ep_stats.update(ref_stats)

        # Write episode Parquet shard to a fresh chunk/file coordinate.
        data_chunk = ep_idx // self.meta.chunks_size
        data_file = ep_idx % self.meta.chunks_size
        data_rel = DEFAULT_DATA_PATH.format(chunk_index=data_chunk, file_index=data_file)
        hf_features = get_hf_features_from_features(self.meta.features)
        ep_ds = datasets.Dataset.from_dict(
            {k: buf[k] for k in hf_features}, features=hf_features, split="train"
        )
        if image_keys:
            ep_ds = embed_images(ep_ds)
        local_pq = self.staging_root / data_rel
        local_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(ep_ds.data.table, local_pq)

        ep_metadata: dict[str, Any] = {
            "data/chunk_index": data_chunk,
            "data/file_index": data_file,
            "dataset_from_index": ds_from,
            "dataset_to_index": ds_to,
            **ref_meta,
        }
        self.meta.save_episode(ep_idx, ep_len, ep_tasks, ep_stats, ep_metadata)
        self._ref_episode_frames.clear()

    def _validate_and_stat_reference_videos(
        self,
        *,
        video_refs: Mapping[str, ExternalVideoReference],
        episode_length: int,
        compute_video_stats: bool,
    ) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
        assert self._video_root is not None
        video_root = self._video_root
        owns_vstore = False
        vstore: RemoteDatasetStore | None = None
        if is_goosefs_uri(video_root):
            if video_root.rstrip("/") == self._store.root_uri.rstrip("/"):
                vstore = self._store
            else:
                vstore = create_remote_dataset_store(video_root, storage_options=self._storage_options)
                owns_vstore = True

        def _read_range(rel_path: str, offset: int, length: int) -> bytes:
            if vstore is not None:
                return vstore.read_range(rel_path, offset, length)
            local_file = Path(video_root).expanduser() / rel_path
            with local_file.open("rb") as fh:
                fh.seek(offset)
                return fh.read(length)

        def _stat_size(rel_path: str) -> int:
            if vstore is not None:
                return vstore.stat_size(rel_path)
            local_file = Path(video_root).expanduser() / rel_path
            if not local_file.is_file():
                raise FileNotFoundError(f"Reference video not found: {local_file}")
            return local_file.stat().st_size

        fps = float(self.meta.fps)
        ep_metadata: dict[str, Any] = {}
        vid_stats: dict[str, dict[str, np.ndarray]] = {}
        try:
            for vid_key in self.meta.video_keys:
                ref = video_refs[vid_key]
                file_size = _stat_size(ref.source_path)
                cache_key = f"{video_root}::{ref.source_path}"
                index = self._mp4_index_cache.get(cache_key)
                if index is None:
                    index = fetch_mp4_index(ref.source_path, _read_range, file_size=file_size)
                    self._mp4_index_cache[cache_key] = index

                pts = np.sort(index.sample_pts)
                expected_pts = np.arange(len(pts), dtype=np.float64) / fps
                if len(pts) == 0 or not np.allclose(pts, expected_pts, atol=self._tolerance_s, rtol=0.0):
                    raise ValueError(
                        f"Reference video {ref.source_path!r} violates zero-based constant FPS ({self.meta.fps} fps)."
                    )

                expected_shape = self.meta.features[vid_key]["shape"]
                if (index.height, index.width) != (expected_shape[0], expected_shape[1]):
                    raise ValueError(
                        f"Reference video {ref.source_path!r} resolution {(index.height, index.width)} "
                        f"does not match feature {vid_key!r} shape {expected_shape[:2]}."
                    )

                video_duration = float(len(pts)) / fps
                nearest_start_err = float(np.min(np.abs(pts - ref.from_timestamp)))
                if nearest_start_err > self._tolerance_s:
                    raise ValueError(
                        f"Reference video {ref.source_path!r} from_timestamp={ref.from_timestamp} is not aligned "
                        f"to a frame (nearest error={nearest_start_err:.6f}s > tolerance={self._tolerance_s}s)."
                    )
                if ref.to_timestamp > video_duration + self._tolerance_s:
                    raise ValueError(
                        f"Reference to_timestamp={ref.to_timestamp} exceeds video duration {video_duration:.4f}s."
                    )
                min_span = (episode_length - 1) / fps - self._tolerance_s if episode_length > 1 else 0.0
                if (ref.to_timestamp - ref.from_timestamp) < min_span:
                    raise ValueError(
                        f"Reference window [{ref.from_timestamp}, {ref.to_timestamp}) too short for "
                        f"{episode_length} frames at {self.meta.fps} fps."
                    )

                if compute_video_stats:
                    sampled = sample_indices(episode_length)
                    decoded: list[np.ndarray] = []
                    for frame_i in sampled:
                        ts = ref.from_timestamp + frame_i / fps
                        sl = index.sample_slice(ts, ts)
                        payload = _read_range(ref.source_path, sl.byte_offset, sl.byte_length)
                        mp4_bytes = synthesize_mp4(index, sl, payload)
                        with av.open(io.BytesIO(mp4_bytes), mode="r") as container:
                            best: np.ndarray | None = None
                            best_err = float("inf")
                            for frame in container.decode(video=0):
                                if frame.pts is None or frame.time_base is None:
                                    continue
                                err = abs(float(frame.pts * frame.time_base) - (ts - sl.source_start_pts))
                                if err < best_err:
                                    best_err = err
                                    best = frame.to_ndarray(format="rgb24")
                            if best is not None:
                                decoded.append(best)
                    if not decoded:
                        raise RuntimeError(f"Failed to decode reference frames from {ref.source_path!r}.")
                    arr = np.stack(decoded, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
                    st = get_feature_stats(arr, axis=(0, 2, 3), keepdims=True)
                    st["count"] = np.array([episode_length])
                    vid_stats[vid_key] = {
                        k: v if k == "count" else np.squeeze(v, axis=0) for k, v in st.items()
                    }

                ep_metadata[f"videos/{vid_key}/source_path"] = ref.source_path
                ep_metadata[f"videos/{vid_key}/from_timestamp"] = float(ref.from_timestamp)
                ep_metadata[f"videos/{vid_key}/to_timestamp"] = float(ref.to_timestamp)
        finally:
            if owns_vstore and vstore is not None:
                vstore.close()
        return ep_metadata, vid_stats

    def _submit_sealed_shards(self, *, include_open_parquet: bool) -> None:
        """Queue any newly finalized local data/video shards to the background uploader."""
        active_pq_path: Path | None = None
        if (
            not include_open_parquet
            and getattr(self._writer, "_pq_writer", None) is not None
            and self.meta.total_episodes > 0
            and self._writer._latest_episode is not None
        ):
            # Avoid uploading the currently open Parquet file while rows are still being appended.
            dc = int(self._writer._latest_episode.get("data/chunk_index", 0))
            df = int(self._writer._latest_episode.get("data/file_index", 0))
            active_pq_path = self.staging_root / self.meta.data_path.format(chunk_index=dc, file_index=df)

        data_dir = self.staging_root / "data"
        if data_dir.is_dir():
            for pq_file in sorted(data_dir.rglob("*.parquet")):
                if active_pq_path is not None and pq_file == active_pq_path:
                    continue
                rel = pq_file.relative_to(self.staging_root).as_posix()
                if rel not in self._uploaded_rel_paths:
                    self._uploaded_rel_paths.add(rel)
                    self._uploader.submit(pq_file, rel, overwrite=False, atomic=False)

        videos_dir = self.staging_root / "videos"
        if videos_dir.is_dir():
            for mp4_file in sorted(videos_dir.rglob("*.mp4")):
                rel = mp4_file.relative_to(self.staging_root).as_posix()
                if rel not in self._uploaded_rel_paths:
                    self._uploaded_rel_paths.add(rel)
                    self._uploader.submit(mp4_file, rel, overwrite=False, atomic=False)

    def _write_enriched_info_json(self) -> Path:
        """Ensure staged ``meta/info.json`` carries ``storage_format='goosefs'`` and reference video fields."""
        info_path = self.staging_root / INFO_REL_PATH
        info_dict = self.meta.info.to_dict()
        info_dict["storage_format"] = GOOSEFS_STORAGE_FORMAT
        if self._video_mode == "reference":
            info_dict["video_mode"] = "reference"
            if self._video_root is not None:
                info_dict["video_root"] = self._video_root
        info_path.parent.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(info_dict, indent=4), encoding="utf-8")
        return info_path

    def _publish_metadata_commit(self) -> GoosefsCommitManifest:
        """Atomically publish a new metadata generation and monotonic commit manifest."""
        verify_writer_lock(self._store, session_id=self._session_id)

        next_version = self._commit_version + 1
        gen_dir = generation_rel_dir(next_version, self._session_id)
        manifest_files: dict[str, str] = {}

        # 1. Upload episode metadata parquet files (canonical if absent, else generation copy).
        ep_dir = self.staging_root / "meta" / "episodes"
        if ep_dir.is_dir():
            for ep_pq in sorted(ep_dir.rglob("*.parquet")):
                canonical_rel = ep_pq.relative_to(self.staging_root).as_posix()
                if not self._store.exists(canonical_rel):
                    self._store.put_file(ep_pq, canonical_rel, overwrite=False, atomic=False)
                    manifest_files[canonical_rel] = canonical_rel
                else:
                    remote_rel = f"{gen_dir}/{canonical_rel}"
                    self._store.put_file(ep_pq, remote_rel, overwrite=False, atomic=False)
                    manifest_files[canonical_rel] = remote_rel

        # 2. Upload meta/tasks.parquet into immutable generation dir.
        tasks_local = self.staging_root / TASKS_REL_PATH
        if tasks_local.is_file():
            tasks_remote = f"{gen_dir}/tasks.parquet"
            self._store.put_file(tasks_local, tasks_remote, overwrite=False, atomic=False)
            manifest_files[TASKS_REL_PATH] = tasks_remote

        # 3. Upload meta/stats.json into immutable generation dir.
        stats_local = self.staging_root / STATS_REL_PATH
        if stats_local.is_file():
            stats_remote = f"{gen_dir}/stats.json"
            self._store.put_file(stats_local, stats_remote, overwrite=False, atomic=False)
            manifest_files[STATS_REL_PATH] = stats_remote

        # 4. Upload meta/info.json into immutable generation dir.
        info_local = self._write_enriched_info_json()
        info_remote = f"{gen_dir}/info.json"
        self._store.put_file(info_local, info_remote, overwrite=False, atomic=False)
        manifest_files[INFO_REL_PATH] = info_remote

        # 5. Atomically publish meta/commits/{next_version:012d}.json (fences stale writers!).
        manifest = GoosefsCommitManifest(
            version=next_version,
            parent_version=self._commit_version,
            session_id=self._session_id,
            committed_at=time.time(),
            total_episodes=self.meta.total_episodes,
            total_frames=self.meta.total_frames,
            files=manifest_files,
        )
        c_rel = commit_rel_path(next_version)
        try:
            self._store.put_bytes_if_not_exists(manifest.to_bytes(), c_rel)
        except FileExistsError as exc:
            with contextlib.suppress(Exception):
                self._store.delete(gen_dir, recursive=True)
            raise GoosefsCommitConflictError(
                f"GooseFS metadata commit conflict at {self.root_uri}: {c_rel} already exists. "
                "Another writer advanced this dataset; reload and resume before committing."
            ) from exc

        self._commit_version = next_version

        # 6. Project standard v3 meta/* view (meta/info.json published last).
        project_v3_metadata_view(self._store, self.staging_root, manifest, session_id=self._session_id)

        # 7. Prune old generations while retaining all commit manifests.
        prune_old_generations(
            self._store,
            latest_version=next_version,
            keep_versions=self._retained_generations,
        )
        return manifest

    def sync_checkpoint(self) -> GoosefsCommitManifest:
        """Flush buffered shards/metadata and publish an intermediate atomic commit."""
        if self._finalized:
            raise RuntimeError("Cannot sync_checkpoint() after finalize().")
        self._writer.finalize()
        self.meta._flush_metadata_buffer()
        self._submit_sealed_shards(include_open_parquet=True)
        self._uploader.wait_all(shutdown=False)
        return self._publish_metadata_commit()

    def finalize(self) -> GoosefsCommitManifest:
        """Flush all data/video shards, atomically commit metadata, and release writer lock."""
        if self._finalized:
            raise RuntimeError("finalize() has already been called.")
        try:
            self._writer.finalize()
            self.meta.finalize()
            self._submit_sealed_shards(include_open_parquet=True)
            self._uploader.wait_all(shutdown=True)
            manifest = self._publish_metadata_commit()
            self._finalized = True
            return manifest
        except BaseException:
            self._uploader.cancel_all()
            raise
        finally:
            with contextlib.suppress(Exception):
                release_writer_lock(self._store, session_id=self._session_id)
            if not self._store.config.keep_staging and self.staging_root.exists():
                with contextlib.suppress(OSError):
                    shutil.rmtree(self.staging_root)
            if self._owns_store:
                with contextlib.suppress(Exception):
                    self._store.close()

    def __enter__(self) -> GoosefsDatasetWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._finalized:
            if exc_type is None:
                self.finalize()
            else:
                self._uploader.cancel_all()
                with contextlib.suppress(Exception):
                    release_writer_lock(self._store, session_id=self._session_id)
                if self._owns_store:
                    with contextlib.suppress(Exception):
                        self._store.close()
