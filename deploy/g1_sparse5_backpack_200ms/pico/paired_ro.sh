#!/bin/bash
set -eu
cd "$(dirname "$0")"
sdk=/opt/robotdock-pico-diagnostic/native
export PYTHONPATH="$sdk/site-packages"
# Use the CUDA runtime matching TensorRT, independent of interactive ROS/Conda paths.
export LD_LIBRARY_PATH="$sdk/lib:/usr/local/cuda-12.6/targets/aarch64-linux/lib"
if (( $# > 1 )) || [[ $# == 1 && $1 != --test && $1 != --steady ]]; then
    echo "用法: bash paired_ro.sh [--steady|--test]" >&2
    exit 2
fi
if [[ ${1:-} == --test ]]; then
    /usr/bin/python3 -B test_paired_ro.py
    exit 0
fi
if ss -H -ltn 'sport = :63901 or sport = :60061' | grep -q .; then
    echo '已有接收服务占用端口，请检查是否有其他遥操作程序运行。'
    exit 1
fi
mkdir -p ../pico_rx
(HOME="$(cd ../pico_rx && pwd)" QT_QPA_PLATFORM=offscreen exec "$sdk/service/RoboticsServiceProcess") >../pico_rx/buttons.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
sleep 2
kill -0 "$pid"
/usr/bin/python3 -uB paired_ro.py "$@"
