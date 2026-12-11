"""OpenArm background export queue built on ``embodied_ops.export_queue``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from embodied_ops.export_queue import (
    MANIFEST_NAME,
    CollectionExportBusy,
    IdleExportWorker as SharedIdleExportWorker,
    enqueue_saved_recording as _enqueue_saved_recording,
    export_overview as _export_overview,
    export_overview_multi,
    export_result_path,
    pending_exports as _pending_exports,
    recordings_root as _recordings_root,
    write_queue_file,
)

from .. import console
from .configuration import CollectionConfig, load_collection_config
from .raw_export import export_raw_recording

_POLL_S = 3.0
_EXPORT_NICE = 5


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


def _resolve_job_config(default_config: CollectionConfig, manifest: dict[str, Any]) -> CollectionConfig:
    raw_cfg = manifest.get("config_path")
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        candidate = Path(raw_cfg)
        if not candidate.is_absolute():
            candidate = (default_config.repo_root / candidate).resolve()
        if candidate.is_file() and candidate.is_relative_to(default_config.repo_root.resolve()):
            return load_collection_config(candidate)
    return default_config


def run_job(config: CollectionConfig, recording: Path) -> dict[str, Any] | None:
    data_root = _data_root(config)
    root = _recordings_root(data_root).resolve()
    recording = Path(recording).resolve(strict=True)
    if recording.parent.parent != root or recording not in pending_exports(config):
        return None
    target = export_result_path(data_root, recording.name)
    manifest = json.loads((recording / MANIFEST_NAME).read_text(encoding="utf-8"))
    try:
        job_config = _resolve_job_config(config, manifest)
        result = export_raw_recording(recording, config=job_config)
    except CollectionExportBusy:
        return None
    except Exception as exc:
        report: dict[str, Any] = {"state": "failed", "detail": str(exc)}
    else:
        report = {
            "state": "exported" if result.stored_frames else "stationary",
            "stored_frames": result.stored_frames,
            "sampled_frames": result.sampled_frames,
            "trimmed_frames": result.trimmed_frames,
            "dataset": str(result.root) if result.root is not None else None,
        }
    record = {
        "bag_id": manifest["bag_id"],
        "experiment": manifest["experiment"],
        **report,
    }
    write_queue_file(target, record)
    console.step(f"Dataset export {recording.name}: {report['state']}")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    mode.add_argument("--enqueue", type=Path, help="queue a previously saved raw recording")
    args = parser.parse_args()
    config = load_collection_config(args.config)
    if args.enqueue:
        enqueue_saved_recording(config, args.enqueue)
        return 0
    try:
        os.nice(_EXPORT_NICE)
    except OSError:
        pass
    try:
        jobs = [args.job] if args.job else pending_exports(config)
        for recording in jobs:
            run_job(config, recording)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
