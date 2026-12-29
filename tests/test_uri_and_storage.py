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
"""Unit tests for GooseFS URI parsing, storage config, adapters, commit log, and uploader."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import fsspec
import pytest

from lerobot_dataset_goosefs.storage import (
    INFO_REL_PATH,
    WRITING_MARKER_REL_PATH,
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsCommitManifest,
    GoosefsOpenDalAdapter,
    GoosefsSdkAdapter,
    GoosefsStorageConfig,
    RemoteShardUploader,
    acquire_writer_lock,
    commit_rel_path,
    create_remote_dataset_store,
    find_latest_commit,
    generation_rel_dir,
    materialize_committed_metadata,
    parse_space_size,
    project_v3_metadata_view,
    prune_old_generations,
    release_writer_lock,
    verify_writer_lock,
)
from lerobot_dataset_goosefs.uri import is_goosefs_uri, normalize_goosefs_uri, parse_goosefs_uri

from .conftest import MockGoosefs, MockRpcError


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("gfs://master/datasets/demo", ("gfs", "master:9200", "/datasets/demo")),
        ("gfs://master:19998/datasets/demo/", ("gfs", "master:19998", "/datasets/demo")),
        ("gfs://m1:9200,m2:9201/a/b", ("gfs", "m1:9200,m2:9201", "/a/b")),
        ("goosefs:///datasets/demo", ("goosefs", None, "/datasets/demo")),
        ("gfs://[::1]/datasets/demo", ("gfs", "[::1]:9200", "/datasets/demo")),
        ("gfs://[::1]:9205/datasets/demo", ("gfs", "[::1]:9205", "/datasets/demo")),
    ],
)
def test_parse_goosefs_uri_valid(uri: str, expected: tuple[str, str | None, str]) -> None:
    assert parse_goosefs_uri(uri) == expected
    assert is_goosefs_uri(uri)
    assert normalize_goosefs_uri(uri).startswith(("gfs://", "goosefs://"))


@pytest.mark.parametrize(
    "bad_uri",
    [
        "s3://bucket/path",
        "gfs://master:99999/path",
        "gfs://m1:9200,/path",
        "gfs://master:9200/a/../b",
    ],
)
def test_parse_goosefs_uri_invalid(bad_uri: str) -> None:
    with pytest.raises(ValueError):
        parse_goosefs_uri(bad_uri)


def test_parse_space_size_and_video_reference() -> None:
    assert parse_space_size(1024) == 1024
    assert parse_space_size("64MB") == 64 * 1024 * 1024
    assert parse_space_size("4MiB") == 4 * 1024 * 1024
    assert parse_space_size("1GB") == 1024**3
    with pytest.raises(ValueError):
        parse_space_size(True)
    with pytest.raises(ValueError):
        parse_space_size("-10MB")

    ref = ExternalVideoReference(source_path="cam/ep0.mp4", from_timestamp=0.0, to_timestamp=2.5)
    assert ref.source_path == "cam/ep0.mp4"
    with pytest.raises(ValueError):
        ExternalVideoReference(source_path="../escape.mp4", from_timestamp=0.0, to_timestamp=1.0)
    with pytest.raises(ValueError):
        ExternalVideoReference(source_path="cam/ep0.mp4", from_timestamp=2.0, to_timestamp=1.0)


def test_config_precedence_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    props_file = tmp_path / "goosefs-site.properties"
    props_file.write_text(
        "goosefs.master.rpc.addresses=props-host:9200\n"
        "goosefs.user.file.writetype.default=THROUGH\n"
        "goosefs.user.block.size.bytes.default=32MB\n",
        encoding="utf-8",
    )

    # Clear GooseFS env vars first.
    for env_key in (
        "GOOSEFS_MASTER_ADDR",
        "GOOSEFS_WRITE_TYPE",
        "GOOSEFS_BLOCK_SIZE",
        "GOOSEFS_CONFIG_FILE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    cfg = GoosefsStorageConfig.from_uri(
        "gfs://uri-host:9200/datasets/foo",
        storage_options={
            "goosefs_config_file": str(props_file),
            "goosefs_write_type": "MUST_CACHE",
            "goosefs_block_size": "16MB",
        },
    )
    # properties beat URI authority for master_addr; storage_options beat properties for write_type/block_size.
    assert cfg.master_addr == "props-host:9200"
    assert cfg.write_type == "MUST_CACHE"
    assert cfg.block_size == 16 * 1024 * 1024

    monkeypatch.setenv("GOOSEFS_MASTER_ADDR", "env-host:9200")
    cfg2 = GoosefsStorageConfig.from_uri(
        "gfs://uri-host:9200/datasets/foo",
        storage_options={"goosefs_config_file": str(props_file)},
    )
    assert cfg2.master_addr == "env-host:9200"

    with pytest.raises(ValueError, match="must be lowercase"):
        GoosefsStorageConfig.from_uri("gfs://h:9200/a", storage_options={"Goosefs_Write_Type": "THROUGH"})
    with pytest.raises(ValueError, match="Unknown GooseFS storage_options key"):
        GoosefsStorageConfig.from_uri("gfs://h:9200/a", storage_options={"unknown_opt": "1"})


def test_sdk_adapter_crud_retry_and_atomic_if_not_exists(
    mock_goosefs_cluster: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del mock_goosefs_cluster
    store = create_remote_dataset_store("gfs://mock:9200/datasets/adapter_test")
    assert isinstance(store, GoosefsSdkAdapter)

    src = tmp_path / "payload.bin"
    payload = b"0123456789abcdef" * 1024
    src.write_bytes(payload)

    # Inject one transient RpcError on first create_file to verify retry succeeds.
    orig_create = MockGoosefs.create_file
    calls = {"n": 0}

    def flaky_create(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise MockRpcError("transient RPC error")
        return orig_create(self, *args, **kwargs)

    monkeypatch.setattr(MockGoosefs, "create_file", flaky_create)
    store._retry_base_delay_s = 0.001

    written = store.put_file(src, "data/chunk-000/file-000.parquet")
    assert written == len(payload)
    assert calls["n"] == 2
    assert store.exists("data/chunk-000/file-000.parquet")
    assert store.stat_size("data/chunk-000/file-000.parquet") == len(payload)
    assert store.read_range("data/chunk-000/file-000.parquet", 10, 12) == payload[10:22]

    # Atomic create-if-absent succeeds once, fails on duplicate.
    assert store.put_bytes_if_not_exists(b"commit-1", commit_rel_path(1)) == 8
    with pytest.raises(FileExistsError):
        store.put_bytes_if_not_exists(b"commit-1-dup", commit_rel_path(1))
    assert store.read_bytes(commit_rel_path(1)) == b"commit-1"

    store.close()


def test_fsspec_url_to_fs_and_range_reads(mock_goosefs_cluster: Path) -> None:
    del mock_goosefs_cluster
    uri = "gfs://mock:9200/datasets/fsspec_test"
    store = create_remote_dataset_store(uri)
    data = bytes(range(256)) * 64
    store.put_bytes(data, "videos/cam/file.bin", overwrite=True, atomic=False)
    store.close()

    fs, root_path = fsspec.core.url_to_fs(uri)
    full_file = f"{root_path}/videos/cam/file.bin"
    assert fs.exists(full_file)
    info = fs.info(full_file)
    assert info["size"] == len(data)
    assert info["type"] == "file"
    assert fs.cat_file(full_file, start=100, end=250) == data[100:250]

    with fs.open(full_file, "rb") as fh:
        fh.seek(500)
        assert fh.read(128) == data[500:628]


def test_commit_log_fencing_projection_and_pruning(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    del mock_goosefs_cluster
    store = create_remote_dataset_store("gfs://mock:9200/datasets/commit_test")

    assert acquire_writer_lock(store, session_id="s1", base_version=0, allow_takeover=False) is False
    with pytest.raises(FileExistsError):
        acquire_writer_lock(store, session_id="s2", base_version=0, allow_takeover=False)

    verify_writer_lock(store, session_id="s1")

    # Publish 4 versions and verify pruning retains only the newest 2 generations while keeping all commits.
    for v in range(1, 5):
        local_root = tmp_path / f"v{v}"
        (local_root / "meta").mkdir(parents=True, exist_ok=True)
        info_path = local_root / INFO_REL_PATH
        info_path.write_text(f'{{"total_episodes": {v}, "storage_format": "goosefs"}}', encoding="utf-8")
        gen = generation_rel_dir(v, "s1")
        remote_info = f"{gen}/info.json"
        store.put_file(info_path, remote_info, overwrite=False, atomic=False)
        manifest = GoosefsCommitManifest(
            version=v,
            parent_version=v - 1,
            session_id="s1",
            committed_at=float(v),
            total_episodes=v,
            total_frames=v * 10,
            files={INFO_REL_PATH: remote_info},
        )
        store.put_bytes_if_not_exists(manifest.to_bytes(), commit_rel_path(v))
        assert project_v3_metadata_view(store, local_root, manifest, session_id="s1") is True

    latest = find_latest_commit(store)
    assert latest is not None
    assert latest.version == 4

    pruned = prune_old_generations(store, latest_version=4, keep_versions=2)
    assert len(pruned) == 2
    # All 4 commit manifests remain intact.
    assert len(store.list_files("meta/commits", recursive=False)) == 4

    # Materialize into a fresh directory.
    restored = tmp_path / "restored"
    mat = materialize_committed_metadata(store, restored)
    assert mat is not None and mat.version == 4
    assert '"total_episodes": 4' in (restored / INFO_REL_PATH).read_text(encoding="utf-8")

    # Takeover fences s1.
    assert acquire_writer_lock(store, session_id="s2", base_version=4, allow_takeover=True) is True
    with pytest.raises(GoosefsCommitConflictError):
        verify_writer_lock(store, session_id="s1")

    release_writer_lock(store, session_id="s1")  # Must NOT delete s2's lock.
    assert store.exists(WRITING_MARKER_REL_PATH)
    release_writer_lock(store, session_id="s2")
    assert not store.exists(WRITING_MARKER_REL_PATH)
    store.close()


def test_remote_shard_uploader_backpressure_and_delete(mock_goosefs_cluster: Path, tmp_path: Path) -> None:
    del mock_goosefs_cluster
    store = create_remote_dataset_store("gfs://mock:9200/datasets/uploader_test")
    uploader = RemoteShardUploader(store, max_workers=2, max_pending=2, delete_after_upload=True)

    for i in range(5):
        f = tmp_path / f"shard_{i}.parquet"
        f.write_bytes(f"shard-{i}".encode())
        uploader.submit(f, f"data/chunk-000/file-{i:03d}.parquet")
    uploader.wait_all()

    assert uploader.total_uploaded_files == 5
    for i in range(5):
        assert not (tmp_path / f"shard_{i}.parquet").exists()
        assert store.read_bytes(f"data/chunk-000/file-{i:03d}.parquet") == f"shard-{i}".encode()
    store.close()


def test_opendal_adapter_if_not_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GoosefsOpenDalAdapter delegates atomic writes when OpenDAL supports if_not_exists."""
    backing = tmp_path / "opendal_root"
    backing.mkdir()

    class _FakeCap:
        write_with_if_not_exists = True

    class _FakeOp:
        def __init__(self, scheme: str, **opts: Any) -> None:
            self.scheme = scheme
            self.opts = opts

        def capability(self) -> _FakeCap:
            return _FakeCap()

        def exists(self, path: str) -> bool:
            return (backing / path).exists()

        def write(self, path: str, data: bytes, *, if_not_exists: bool = False) -> None:
            target = backing / path
            if if_not_exists and target.exists():
                raise FileExistsError("ConditionNotMatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        def read(self, path: str, *, offset: int | None = None, size: int | None = None) -> bytes:
            raw = (backing / path).read_bytes()
            if offset is not None and size is not None:
                return raw[offset : offset + size]
            return raw

    opendal_mod = types.ModuleType("opendal")
    opendal_mod.Operator = _FakeOp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opendal", opendal_mod)

    store = create_remote_dataset_store(
        "gfs://mock:9200/datasets/od_test",
        storage_options={"goosefs_backend": "opendal"},
    )
    assert isinstance(store, GoosefsOpenDalAdapter)
    store.put_bytes_if_not_exists(b"hello-opendal", "meta/commits/000000000001.json")
    with pytest.raises(FileExistsError):
        store.put_bytes_if_not_exists(b"dup", "meta/commits/000000000001.json")
    assert store.read_range("meta/commits/000000000001.json", 6, 7) == b"opendal"
    store.close()
