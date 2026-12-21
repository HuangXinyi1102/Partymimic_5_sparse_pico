#!/usr/bin/env bash
# Run the local XRoboToolkit service for the lifetime of the MuJoCo viewer.
set -eu
cd "$(dirname "$0")/.."
service="$HOME/.local/share/partymimic-xr/opt/apps/roboticsservice"
if ! ss -H -ltn 'sport = :60061' | grep -q .; then
    (
        cd "$service"
        export LD_LIBRARY_PATH="$service:$service/lib:$service/SDK/x64"
        export QT_PLUGIN_PATH="$service/plugins"
        export QT_QML_PATH="$service/qml"
        exec ./RoboticsServiceProcess
    ) &
    service_pid=$!
    trap 'kill "$service_pid" 2>/dev/null || true' EXIT
    for attempt in {1..50}; do
        if ss -H -ltn 'sport = :60061' | grep -q .; then
            break
        fi
        sleep 0.1
    done
    kill -0 "$service_pid"
fi
python tools/play_live.py --pico "$@"
