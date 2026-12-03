"""Cryptographic provenance manifest builder for reproducible CPU runs."""

from __future__ import annotations

import hashlib
import os
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tcell_approach import __version__
from tcell_approach.schemas import AlleleMappingRecord, RegimeType, RunManifest, RunTrackMode, TrackType


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a local file in streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_cpu_info() -> dict[str, Any]:
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cores": os.cpu_count() or 1,
    }


def build_run_manifest(
    track: TrackType | RunTrackMode,
    regime: RegimeType,
    allele_mappings: list[AlleleMappingRecord],
    funnel_counts: dict[str, int],
    regional_spc90: dict[str, float],
    input_paths: dict[str, str | Path] | None = None,
    backbone_versions: dict[str, str] | None = None,
    imgt_hla_version: str = "3.56.0",
    imgt_hla_sha256: str = "builtin-curated-v1",
    prng_seed: int = 42,
    engine_version: str = "auto",
) -> RunManifest:
    hashes: dict[str, str] = {}
    for label, p in (input_paths or {}).items():
        path_obj = Path(p)
        if path_obj.exists() and path_obj.is_file():
            hashes[label] = sha256_file(path_obj)
        else:
            hashes[label] = sha256_text(str(p))

    return RunManifest(
        run_id=str(uuid.uuid4()),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        package_version=__version__,
        engine_version=engine_version,
        track=track,
        regime=regime,
        imgt_hla_version=imgt_hla_version,
        imgt_hla_sha256=imgt_hla_sha256,
        input_hashes=hashes,
        backbone_versions=backbone_versions or {},
        allele_mappings=allele_mappings,
        funnel_counts=funnel_counts,
        regional_spc90=regional_spc90,
        cpu_info=collect_cpu_info(),
        prng_seed=prng_seed,
    )


def save_run_manifest(manifest: RunManifest, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out
