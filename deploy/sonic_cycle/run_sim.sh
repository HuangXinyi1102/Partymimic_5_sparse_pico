#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/deps"
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet static.sha
exec /usr/bin/python3 -Bu cycle.py
