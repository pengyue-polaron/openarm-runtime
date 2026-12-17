"""Single optional-environment boundary for LeRobot dataset operations."""

from __future__ import annotations

import sys

_MIN_COLLECTION_PYTHON = (3, 12)


def require_collection_python() -> None:
    if sys.version_info < _MIN_COLLECTION_PYTHON:
        raise RuntimeError(
            "LeRobot collection operations require a Python 3.12 environment "
            "with 'openarm-runtime[dataset]' installed"
        )


def collection_dependency_error() -> RuntimeError:
    return RuntimeError(
        "collection dependencies are missing; install "
        "'openarm-runtime[dataset]' in a Python 3.12 environment"
    )
