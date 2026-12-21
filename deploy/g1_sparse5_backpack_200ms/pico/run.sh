#!/bin/bash
set -eu
cd "$(dirname "$0")"
sdk=/opt/robotdock-pico-diagnostic/native
export PYTHONPATH="$sdk/site-packages"
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /usr/bin/python3 -uB shadow.py "$@"
