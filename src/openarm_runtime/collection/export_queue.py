"""OpenArm background export queue built on ``embodied_ops.export_queue``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from embodied_ops.export_queue import (
    IdleExportWorker as SharedIdleExportWorker,
)
from embodied_ops.export_queue import (
    enqueue_saved_recording as _enqueue_saved_recording,
)
from embodied_ops.export_queue import (
    export_overview as _export_overview,
)
from embodied_ops.export_queue import (
    export_overview_multi,
    run_export_cli,
    run_export_job,
)
from embodied_ops.export_queue import (
    pending_exports as _pending_exports,
)

from .. import console
from .configuration import CollectionConfig, load_collection_config
from .raw_export import export_raw_recording

_POLL_S = 3.0


def _data_root(config: CollectionConfig) -> Path:
    return config.dataset_root.parent


def discover_collection_configs(
    repo_root: Path,
    *,
    default_config_path: Path | None = None,
) -> list[CollectionConfig]:
    """Load all valid collection profiles under ``configs/collection`` (deduplicated)."""
    repo = Path(repo_root).resolve()
    candidates: list[Path] = []
    if default_config_path is not None:
        candidates.append(Path(default_config_path).resolve())
    col_dir = repo / "configs" / "collection"
    if col_dir.is_dir():
        for item in sorted(col_dir.glob("*.toml")):
            resolved = item.resolve()
            if resolved not in candidates:
                candidates.append(resolved)
    loaded: list[CollectionConfig] = []
    for path in candidates:
        try:
            loaded.append(load_collection_config(path))
        except Exception:
            continue
    return loaded


def enqueue_saved_recording(config: CollectionConfig, recording: Path) -> None:
    _enqueue_saved_recording(_data_root(config), recording)


def pending_exports(config: CollectionConfig) -> list[Path]:
    return _pending_exports(_data_root(config))


def export_overview(config: CollectionConfig) -> dict[str, Any]:
    return _export_overview(_data_root(config))


def export_overview_for_repo(
    repo_root: Path,
    *,
    default_config_path: Path | None = None,
) -> dict[str, Any]:
    configs = discover_collection_configs(repo_root, default_config_path=default_config_path)
    roots = [_data_root(cfg) for cfg in configs]
    return export_overview_multi(roots)


def create_idle_export_worker(
    *,
    repo_root: Path,
    collection_config_path: Path,
) -> SharedIdleExportWorker:
    """Create an idle background worker draining raw takes across all panel profiles."""
    repo = Path(repo_root).resolve()
    cfg_path = Path(collection_config_path).resolve()

    def _next_command() -> list[str] | None:
        seen_roots: set[Path] = set()
        for cfg in discover_collection_configs(repo, default_config_path=cfg_path):
            root = _data_root(cfg).resolve()
            if root in seen_roots:
                continue
            seen_roots.add(root)
            pending = pending_exports(cfg)
            if pending:
                return [
                    sys.executable,
                    "-m",
                    __name__,
                    "--config",
                    str(cfg.path),
                    "--job",
                    str(pending[0]),
                ]
        return None

    return SharedIdleExportWorker(
        find_next_command=_next_command,
        cwd=repo,
        poll_s=_POLL_S,
        on_warning=console.warning,
    )


def _resolve_job_config(
    default_config: CollectionConfig, manifest: dict[str, Any]
) -> CollectionConfig:
    raw_cfg = manifest.get("config_path")
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        candidate = Path(raw_cfg)
        if not candidate.is_absolute():
            candidate = (default_config.repo_root / candidate).resolve()
        if candidate.is_file() and candidate.is_relative_to(default_config.repo_root.resolve()):
            return load_collection_config(candidate)
    return default_config


def run_job(config: CollectionConfig, recording: Path) -> dict[str, Any] | None:
    def _export(rec: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        job_config = _resolve_job_config(config, manifest)
        result = export_raw_recording(rec, config=job_config)
        return {
            "state": "exported" if result.stored_frames else "stationary",
            "stored_frames": result.stored_frames,
            "sampled_frames": result.sampled_frames,
            "trimmed_frames": result.trimmed_frames,
            "dataset": str(result.root) if result.root is not None else None,
        }

    return run_export_job(
        data_root=_data_root(config),
        recording=recording,
        exporter=_export,
        on_complete=lambda rec, record: console.step(
            f"Dataset export {rec.name}: {record['state']}"
        ),
    )


def main() -> int:
    return run_export_cli(
        description=__doc__,
        load_config=load_collection_config,
        data_root_for=_data_root,
        run_job_fn=run_job,
    )


if __name__ == "__main__":
    raise SystemExit(main())
