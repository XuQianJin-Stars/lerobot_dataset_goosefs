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
"""URI parsing and classification helpers for ``gfs://`` and ``goosefs://`` roots."""

from __future__ import annotations

from pathlib import Path

GOOSEFS_URI_PREFIXES = ("gfs://", "goosefs://")
DEFAULT_GOOSEFS_MASTER_PORT = 9200


def is_goosefs_uri(root: str | Path | None) -> bool:
    """Return ``True`` when ``root`` is a ``gfs://`` or ``goosefs://`` URI."""
    if root is None:
        return False
    return str(root).strip().startswith(GOOSEFS_URI_PREFIXES)


def parse_goosefs_uri(uri: str) -> tuple[str, str | None, str]:
    """Parse a ``gfs://`` or ``goosefs://`` URI without relying on ``urlparse.port``.

    Supports single-master (with or without port), comma-separated HA masters
    (``gfs://m1:9200,m2:9200/path``), IPv6 bracketed hosts, and hostless
    Hadoop-style URIs (``goosefs:///path``).

    Returns:
        ``(scheme, authority, normalized_path)`` where ``authority`` has default
        port ``9200`` appended for portless hosts (or ``None`` when omitted), and
        ``normalized_path`` always starts with ``"/"`` without trailing slash
        (except ``"/"``).
    """
    raw = uri.strip()
    scheme: str | None = None
    rest = ""
    for prefix in GOOSEFS_URI_PREFIXES:
        if raw.startswith(prefix):
            scheme = prefix[:-3]
            rest = raw[len(prefix) :]
            break
    if scheme is None:
        raise ValueError(f"Expected a GooseFS URI starting with gfs:// or goosefs://, got {uri!r}")

    slash_idx = rest.find("/")
    if slash_idx == -1:
        raw_authority = rest
        raw_path = "/"
    else:
        raw_authority = rest[:slash_idx]
        raw_path = rest[slash_idx:]

    authority: str | None
    if not raw_authority:
        authority = None
    else:
        normalized_nodes: list[str] = []
        for node in raw_authority.split(","):
            node = node.strip()
            if not node:
                raise ValueError(f"Invalid empty master node in GooseFS URI: {uri!r}")
            if node.startswith("["):
                if "]:" in node:
                    normalized_nodes.append(node)
                elif node.endswith("]"):
                    normalized_nodes.append(f"{node}:{DEFAULT_GOOSEFS_MASTER_PORT}")
                else:
                    raise ValueError(f"Invalid IPv6 master address in GooseFS URI: {uri!r}")
            elif ":" in node:
                host, _, port_str = node.rpartition(":")
                if not host or not port_str.isdigit() or not (1 <= int(port_str) <= 65535):
                    raise ValueError(f"Invalid master host:port {node!r} in GooseFS URI: {uri!r}")
                normalized_nodes.append(f"{host}:{int(port_str)}")
            else:
                normalized_nodes.append(f"{node}:{DEFAULT_GOOSEFS_MASTER_PORT}")
        authority = ",".join(normalized_nodes)

    parts = [part for part in raw_path.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise ValueError(f"GooseFS URI path must not contain '.' or '..' segments: {uri!r}")
    normalized_path = "/" + "/".join(parts) if parts else "/"
    return scheme, authority, normalized_path


def normalize_goosefs_uri(uri: str | Path) -> str:
    """Return a canonical normalized ``gfs://`` or ``goosefs://`` URI without trailing slash."""
    scheme, authority, normalized_path = parse_goosefs_uri(str(uri))
    clean_uri = f"{scheme}://{authority or ''}{normalized_path}".rstrip("/")
    if clean_uri in ("gfs:/", "goosefs:/") or clean_uri.endswith("://"):
        return f"{scheme}://{authority or ''}/"
    return clean_uri
