#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sdk=${UNITREE_SDK2:-/home/orin/G1_OpenHLM/OpenHLM-main/src/GR00T-WholeBodyControl4OpenHLM/gear_sonic_deploy/thirdparty/unitree_sdk2}
lib="$sdk/thirdparty/lib/aarch64"
[[ $(uname -m) = aarch64 && -f "$sdk/lib/aarch64/libunitree_sdk2.a" ]]
build_target() {
    local target=$1
    shift
    g++ -std=c++17 -O2 -fno-strict-aliasing -Wall -Wextra -Werror -pthread \
        -isystem "$sdk/include" -isystem "$sdk/thirdparty/include" -isystem "$sdk/thirdparty/include/ddscxx" \
        "$@" "$sdk/lib/aarch64/libunitree_sdk2.a" -L"$lib" -Wl,-rpath,"$lib" -lddscxx -lddsc -ldl -lrt \
        -o "$target.new"
    mv "$target.new" "$target"
}
case "${1:-all}" in
    inspect|test_control|test_shutdown|onsite) build_target "$1" "$1.cpp" ;;
    all) g++ -std=c++17 -O2 -Wall -Wextra -Werror test_handover.cpp -o test_handover
         ./test_handover
         build_target inspect inspect.cpp
         build_target test_control test_control.cpp
         ./test_control
         build_target onsite onsite.cpp ;;
    *) exit 2 ;;
esac
