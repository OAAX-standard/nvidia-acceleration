#!/usr/bin/env bash
# Build and run the queue regression test on this machine.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

# A plain lock-free queue in a runtime brings the dropped outputs back (see shared_queue.hpp).
if grep -rn "moodycamel::" "$root"/{onnxruntime,tensorrt}/runtime-library/{src,include}; then
  echo "FAIL: use SharedQueue (common/shared_queue.hpp) instead" >&2
  exit 1
fi

"${CXX:-g++}" -std=c++17 -O2 -pthread -I"$root/common" \
  "$root/tests/queue/queue_test.cpp" -o "$build/queue_test"
timeout 120 "$build/queue_test"
