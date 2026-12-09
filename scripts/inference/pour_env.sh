#!/usr/bin/env bash
export VLAI_INFERENCE_ROOT=/data/research/pengyue/vlai-pour-inference-20261112
export VLAI_PYTHON=/home/asus/Research/openpi_cam/.venv/bin/python
export PYTHONPATH="$VLAI_INFERENCE_ROOT/source-v3/src:$VLAI_INFERENCE_ROOT/source-v3:$VLAI_INFERENCE_ROOT/source-v3/packages/openpi-client/src"
export OPENPI_DATA_HOME=/data/research/pengyue/vlai-distance-inference-20261108/cache/openpi
export HF_HOME=/data/research/pengyue/vlai-distance-inference-20261108/cache/huggingface
export XDG_CACHE_HOME="$VLAI_INFERENCE_ROOT/cache"
export TMPDIR="$VLAI_INFERENCE_ROOT/tmp"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
