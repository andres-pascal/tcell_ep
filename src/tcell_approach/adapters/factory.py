"""Factory resolving configured academic (DTU/Gfeller) and open-source HLA adapters from backbones.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tcell_approach.config import load_backbones_config
from tcell_approach.schemas import TrackType

from .academic import (
    MixMHC2predAdapter,
    MixMHCpredAdapter,
    NetMHCIIpanAdapter,
    NetMHCpanAdapter,
    NetMHCstabpanAdapter,
)
from .base import HLABackboneAdapter, SubprocessRunner
from .opensource import BuiltInFastPWMAdapter, MHCflurryAdapter


def build_configured_adapters(
    track: TrackType,
    backbones_cfg_path: str | Path | None = None,
    use_fallback_only: bool = False,
) -> tuple[list[HLABackboneAdapter], dict[str, str]]:
    """Instantiate all enabled & available adapters for the requested track (with clean fallback)."""
    if use_fallback_only:
        fb = BuiltInFastPWMAdapter(track)
        return [fb], {fb.name: fb.version}

    cfg: dict[str, Any] = load_backbones_config(Path(backbones_cfg_path) if backbones_cfg_path else None)
    exec_cfg = cfg.get("execution", {})
    runner = SubprocessRunner(
        mode=str(exec_cfg.get("mode", "auto")),
        wsl_distro=str(exec_cfg.get("wsl_distro", "Ubuntu-24.04")),
        docker_image=exec_cfg.get("docker_image"),
        nice_level=int(exec_cfg.get("nice_level", 10)),
        max_workers=int(exec_cfg.get("threads", 4)),
    )

    acad = cfg.get("academic_backbones", {})
    oss = cfg.get("opensource_backbones", {})
    adapters: list[HLABackboneAdapter] = []
    versions: dict[str, str] = {}

    if track == TrackType.CD8:
        if acad.get("netmhcpan", {}).get("enabled"):
            a = NetMHCpanAdapter(
                binary_path=acad["netmhcpan"]["binary_path"],
                version=str(acad["netmhcpan"].get("version", "4.2")),
                runner=runner,
            )
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version

        if acad.get("netmhcstabpan", {}).get("enabled"):
            a = NetMHCstabpanAdapter(
                binary_path=acad["netmhcstabpan"]["binary_path"],
                version=str(acad["netmhcstabpan"].get("version", "1.0")),
                runner=runner,
            )
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version

        if acad.get("mixmhcpred", {}).get("enabled"):
            a = MixMHCpredAdapter(
                binary_path=acad["mixmhcpred"]["binary_path"],
                version=str(acad["mixmhcpred"].get("version", "3.0")),
                runner=runner,
            )
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version

        if oss.get("mhcflurry", {}).get("enabled"):
            a = MHCflurryAdapter()
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version
    else:
        if acad.get("netmhciipan", {}).get("enabled"):
            a = NetMHCIIpanAdapter(
                binary_path=acad["netmhciipan"]["binary_path"],
                version=str(acad["netmhciipan"].get("version", "4.3")),
                runner=runner,
            )
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version

        if acad.get("mixmhc2pred", {}).get("enabled"):
            a = MixMHC2predAdapter(
                binary_path=acad["mixmhc2pred"]["binary_path"],
                version=str(acad["mixmhc2pred"].get("version", "2.0")),
                runner=runner,
            )
            if a.is_available():
                adapters.append(a)
                versions[a.name] = a.version

    if not adapters:
        fb = BuiltInFastPWMAdapter(track)
        adapters.append(fb)
        versions[fb.name] = fb.version

    return adapters, versions
