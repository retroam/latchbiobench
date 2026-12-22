"""Data manifest and sandbox provisioning helpers for latchbiobench.

All 59 tasks keep their raw datasets out of git and provision them on demand
inside the sample sandbox during task setup:
- Tier 1 (spatialbench, txbench_pp, variantbench, metagenomicsbench):
  HuggingFace dataset ``yxjia/latchbio-benchmarks-data`` pinned by commit SHA.
- AutoimmunityBench: GitHub Releases (``latchbio/autoimmunitybench`` ``data-v1``)
  verified by SHA-256.
- Other Harbor benchmarks: pinned ``raw.githubusercontent.com/latchbio/<repo>/<sha>``
  files (including split-part reassembly with SHA-256 verification for
  ``stibacterialbench/eval-240730``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).parent
DATA_DIR = PACKAGE_DIR / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
TASKS_DIR = DATA_DIR / "tasks"
DOCKER_DIR = PACKAGE_DIR / "docker"

HF_REPO_ID = "yxjia/latchbio-benchmarks-data"
HF_REVISION = "15b4c624a27e2a73bb70e07364790ba3677d2ed9"


@dataclass(frozen=True)
class DataAsset:
    """One downloadable data file required by a latchbiobench task."""

    source: str  # "huggingface" | "github_raw" | "github_release"
    target_path: str
    url: str = ""
    repo_id: str = ""
    revision: str = ""
    rfilename: str = ""
    latch_uri: str = ""
    sha256: str = ""
    size_bytes: int = 0


@dataclass(frozen=True)
class SplitPartAsset:
    """A large file split into GitHub-safe ``.part-NN`` chunks to reassemble."""

    filename: str
    target_path: str
    part_urls: tuple[str, ...]
    sha256: str = ""


def load_manifest() -> dict[str, Any]:
    """Load the bundled top-level manifest JSON."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def parse_data_assets(raw_files: list[dict[str, Any]] | None) -> list[DataAsset]:
    """Convert raw task JSON ``data_files`` entries into typed ``DataAsset`` objects."""
    if not raw_files:
        return []
    return [
        DataAsset(
            source=str(entry["source"]),
            target_path=str(entry["target_path"]),
            url=str(entry.get("url", "")),
            repo_id=str(entry.get("repo_id", "")),
            revision=str(entry.get("revision", "")),
            rfilename=str(entry.get("rfilename", "")),
            latch_uri=str(entry.get("latch_uri", "")),
            sha256=str(entry.get("sha256", "")),
            size_bytes=int(entry.get("size_bytes", 0) or 0),
        )
        for entry in raw_files
    ]


def parse_split_parts(raw_parts: list[dict[str, Any]] | None) -> list[SplitPartAsset]:
    """Convert raw task JSON ``split_parts`` entries into typed ``SplitPartAsset`` objects."""
    if not raw_parts:
        return []
    return [
        SplitPartAsset(
            filename=str(entry["filename"]),
            target_path=str(entry["target_path"]),
            part_urls=tuple(str(u) for u in entry.get("part_urls", [])),
            sha256=str(entry.get("sha256", "")),
        )
        for entry in raw_parts
    ]


def get_hf_download_url(rfilename: str) -> str:
    """Return the pinned HuggingFace resolve URL for a Tier 1 dataset file."""
    return f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/{HF_REVISION}/{rfilename}"


def get_sandbox_compose_path(sandbox_profile: str) -> Path:
    """Return the Docker Compose path for a given sandbox profile."""
    if sandbox_profile == "tier1":
        return DOCKER_DIR / "tier1" / "compose.yaml"
    return DOCKER_DIR / "harbor" / sandbox_profile / "compose.yaml"
