"""Resilient public CMS ingestion with retries, atomic writes, and validation."""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from engine.config import CMS_SOURCE_URL, RAW_DIR, RELEASES, ReleaseSpec

USER_AGENT = "plan-turnover/0.1 (public CMS research pipeline)"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_RETRIES = 4


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_zip(path: Path) -> bool:
    """Verify archive structure and readable member headers."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            return bad is None and len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def validate_pdf(path: Path) -> bool:
    """Verify file starts with PDF magic header."""
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as fh:
        return fh.read(5) == b"%PDF-"


def download_with_retry(
    url: str,
    dest: Path,
    *,
    kind: str = "zip",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = DEFAULT_RETRIES,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download URL atomically via `.part` temp file with retries and validation."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    own_client = client is None
    if own_client:
        client = httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=15.0),
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
    assert client is not None

    last_err: Exception | None = None
    try:
        for attempt in range(1, max_retries + 1):
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    expected_len = resp.headers.get("content-length")
                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 16):
                            fh.write(chunk)
                    actual_len = part_path.stat().st_size
                    if expected_len and actual_len != int(expected_len):
                        raise ValueError(
                            f"Truncated download for {url}: got {actual_len}, expected {expected_len}"
                        )
                    valid = validate_zip(part_path) if kind == "zip" else validate_pdf(part_path)
                    if not valid:
                        raise ValueError(f"Validation failed for downloaded {kind}: {url}")
                    os.replace(part_path, dest)
                    return {
                        "url": url,
                        "path": dest.name,
                        "size_bytes": actual_len,
                        "sha256": sha256_file(dest),
                        "last_modified": resp.headers.get("last-modified"),
                        "etag": resp.headers.get("etag"),
                        "status": "downloaded",
                        "fetched_at": datetime.now(UTC).isoformat(),
                    }
            except (httpx.HTTPError, ValueError, OSError) as exc:
                last_err = exc
                if part_path.exists():
                    part_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 8.0))
        raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}")
    finally:
        if own_client:
            client.close()


def _is_valid_cached(path: Path, kind: str) -> bool:
    if not path.exists():
        return False
    return validate_zip(path) if kind == "zip" else validate_pdf(path)


def ensure_raw_releases(
    raw_dir: Path = RAW_DIR,
    releases: tuple[ReleaseSpec, ...] = RELEASES,
    *,
    offline: bool = False,
    refresh: bool = False,
    include_tech_notes: bool = True,
) -> dict[str, Any]:
    """Ensure all configured CMS release archives are cached and validated in raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "manifest.json"
    existing_by_name: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old.get("files", []):
                if "path" in item:
                    existing_by_name[item["path"]] = item
        except (OSError, json.JSONDecodeError):
            existing_by_name = {}

    files_meta: list[dict[str, Any]] = []
    with httpx.Client(
        timeout=httpx.Timeout(DEFAULT_TIMEOUT_S, connect=15.0),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for spec in releases:
            targets: list[tuple[str, Path, str, str]] = [
                (spec.zip_url, raw_dir / spec.zip_filename, "zip", f"{spec.star_year}_data_zip")
            ]
            if include_tech_notes and spec.tech_notes_url and spec.tech_notes_filename:
                targets.append(
                    (
                        spec.tech_notes_url,
                        raw_dir / spec.tech_notes_filename,
                        "pdf",
                        f"{spec.star_year}_tech_notes_pdf",
                    )
                )
            for url, dest, kind, role in targets:
                if not refresh and _is_valid_cached(dest, kind):
                    cached = existing_by_name.get(dest.name, {})
                    meta = {
                        "star_year": spec.star_year,
                        "role": role,
                        "url": url,
                        "path": dest.name,
                        "size_bytes": dest.stat().st_size,
                        "sha256": cached.get("sha256") or sha256_file(dest),
                        "last_modified": cached.get("last_modified"),
                        "etag": cached.get("etag"),
                        "status": "cached",
                        "fetched_at": cached.get("fetched_at") or datetime.now(UTC).isoformat(),
                    }
                    files_meta.append(meta)
                    continue
                if offline:
                    raise FileNotFoundError(
                        f"Offline mode requested but valid raw file missing: {dest}"
                    )
                meta = download_with_retry(url, dest, kind=kind, client=client)
                meta["star_year"] = spec.star_year
                meta["role"] = role
                files_meta.append(meta)

    manifest = {
        "source_url": CMS_SOURCE_URL,
        "generated_at": datetime.now(UTC).isoformat(),
        "release_count": len(releases),
        "files": files_meta,
    }
    tmp = manifest_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest
