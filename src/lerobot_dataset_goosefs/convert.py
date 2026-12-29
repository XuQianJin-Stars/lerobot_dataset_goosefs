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
"""Convert/upload a local or Hub LeRobot v3 dataset onto GooseFS with atomic commit metadata."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

from lerobot.datasets import LeRobotDataset

from .reader import GOOSEFS_STORAGE_FORMAT
from .storage import (
    INFO_REL_PATH,
    STATS_REL_PATH,
    TASKS_REL_PATH,
    GoosefsCommitConflictError,
    GoosefsCommitManifest,
    RemoteDatasetStore,
    RemoteShardUploader,
    commit_rel_path,
    create_remote_dataset_store,
    find_latest_commit,
    generation_rel_dir,
    project_v3_metadata_view,
)
from .uri import is_goosefs_uri

logger = logging.getLogger(__name__)


def convert_dataset_to_goosefs(
    *,
    out_root: str | Path,
    local_root: str | Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    storage_options: Mapping[str, str] | None = None,
    overwrite: bool = False,
    _remote_store: RemoteDatasetStore | None = None,
) -> GoosefsCommitManifest:
    """Publish a local or Hub LeRobot v3 dataset to GooseFS with ``storage_format='goosefs'``.

    Data and video shards are copied verbatim (zero re-encoding), and metadata is
    published atomically via ``meta/commits/000000000001.json`` plus the projected
    v3 ``meta/*`` view.
    """
    if local_root is None and repo_id is None:
        raise ValueError("Provide either `local_root` or `repo_id`.")
    if not is_goosefs_uri(out_root) and _remote_store is None:
        raise ValueError(f"`out_root` must be a gfs:// or goosefs:// URI, got {out_root!r}")

    if local_root is not None:
        src_root = Path(local_root).expanduser().resolve()
    else:
        assert repo_id is not None
        ds = LeRobotDataset(repo_id, revision=revision)
        src_root = Path(ds.root).resolve()

    src_info_path = src_root / INFO_REL_PATH
    if not src_info_path.is_file():
        raise FileNotFoundError(f"Source dataset is missing {src_info_path}")

    owns_store = _remote_store is None
    store = (
        _remote_store
        if _remote_store is not None
        else create_remote_dataset_store(out_root, storage_options=storage_options)
    )
    session_id = f"convert-{uuid.uuid4().hex[:8]}"

    try:
        if find_latest_commit(store) is not None or store.exists(INFO_REL_PATH):
            if not overwrite:
                raise FileExistsError(
                    f"Destination GooseFS dataset already exists at {store.root_uri}. "
                    "Pass overwrite=True to replace it."
                )
            store.delete("", recursive=True)

        # 1. Upload data/ and videos/ shards concurrently (zero re-encoding).
        uploader = RemoteShardUploader(store, delete_after_upload=False)
        for subdir in ("data", "videos", "scores"):
            base = src_root / subdir
            if not base.is_dir():
                continue
            for fpath in sorted(base.rglob("*")):
                if fpath.is_file():
                    rel = fpath.relative_to(src_root).as_posix()
                    uploader.submit(fpath, rel, overwrite=overwrite, atomic=False, delete_local=False)
        uploader.wait_all(shutdown=True)

        # 2. Prepare stamped metadata in a temporary directory and atomically commit v1.
        with tempfile.TemporaryDirectory(prefix="lerobot-gfs-convert-") as tmp_s:
            tmp_dir = Path(tmp_s)
            shutil.copytree(src_root / "meta", tmp_dir / "meta")

            info_dict = json.loads((tmp_dir / INFO_REL_PATH).read_text(encoding="utf-8"))
            info_dict["storage_format"] = GOOSEFS_STORAGE_FORMAT
            (tmp_dir / INFO_REL_PATH).write_text(json.dumps(info_dict, indent=4), encoding="utf-8")

            commit_version = 1
            gen_dir = generation_rel_dir(commit_version, session_id)
            manifest_files: dict[str, str] = {}

            ep_dir = tmp_dir / "meta" / "episodes"
            if ep_dir.is_dir():
                for ep_pq in sorted(ep_dir.rglob("*.parquet")):
                    canonical_rel = ep_pq.relative_to(tmp_dir).as_posix()
                    store.put_file(ep_pq, canonical_rel, overwrite=True, atomic=False)
                    manifest_files[canonical_rel] = canonical_rel

            for rel_path, gen_name in (
                (TASKS_REL_PATH, "tasks.parquet"),
                (STATS_REL_PATH, "stats.json"),
                (INFO_REL_PATH, "info.json"),
            ):
                local_f = tmp_dir / rel_path
                if local_f.is_file():
                    remote_rel = f"{gen_dir}/{gen_name}"
                    store.put_file(local_f, remote_rel, overwrite=False, atomic=False)
                    manifest_files[rel_path] = remote_rel

            manifest = GoosefsCommitManifest(
                version=commit_version,
                parent_version=0,
                session_id=session_id,
                committed_at=time.time(),
                total_episodes=int(info_dict.get("total_episodes", 0)),
                total_frames=int(info_dict.get("total_frames", 0)),
                files=manifest_files,
            )
            c_rel = commit_rel_path(commit_version)
            try:
                store.put_bytes_if_not_exists(manifest.to_bytes(), c_rel)
            except FileExistsError as exc:
                with contextlib.suppress(Exception):
                    store.delete(gen_dir, recursive=True)
                raise GoosefsCommitConflictError(
                    f"Concurrent conversion conflict at {store.root_uri}: {c_rel} already exists."
                ) from exc

            project_v3_metadata_view(store, tmp_dir, manifest)
            return manifest
    finally:
        if owns_store:
            store.close()


def _parse_storage_options(items: list[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    opts: dict[str, str] = {}
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"Expected KEY=VALUE for --storage-option, got {entry!r}")
        key, value = entry.split("=", 1)
        opts[key.strip()] = value.strip()
    return opts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot-goosefs-convert",
        description="Upload/convert a local or Hub LeRobot v3 dataset to GooseFS.",
    )
    parser.add_argument(
        "--out", required=True, help="Target GooseFS URI (e.g. gfs://master:9200/datasets/foo)"
    )
    parser.add_argument("--root", default=None, help="Path to a local LeRobot v3 dataset directory")
    parser.add_argument("--repo-id", default=None, help="Hub dataset repo_id (downloaded if --root omitted)")
    parser.add_argument("--revision", default=None, help="Optional Hub revision")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing GooseFS target")
    parser.add_argument(
        "--storage-option",
        action="append",
        default=None,
        help="GooseFS storage option KEY=VALUE (repeatable, e.g. goosefs_write_type=CACHE_THROUGH)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    manifest = convert_dataset_to_goosefs(
        out_root=args.out,
        local_root=args.root,
        repo_id=args.repo_id,
        revision=args.revision,
        storage_options=_parse_storage_options(args.storage_option),
        overwrite=args.overwrite,
    )
    print(
        f"Published GooseFS dataset to {args.out} "
        f"(commit v{manifest.version}, episodes={manifest.total_episodes}, frames={manifest.total_frames})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
