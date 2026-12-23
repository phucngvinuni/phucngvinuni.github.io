#!/bin/sh
# Needs Zig, which brings a C++ compiler for WebAssembly: pip install ziglang
set -e
from="$1"
here="$(dirname "$0")"
python3 -m ziglang c++ -target wasm32-wasi -mexec-model=reactor -O3 -ffast-math -msimd128 -fno-exceptions -fno-rtti -std=c++17 \
  -I"$from" "$here/net.cpp" \
  "$from/layers/conv_layer.cpp" "$from/layers/relu_layer.cpp" "$from/layers/maxpool_layer.cpp" \
  "$from/layers/flatten_layer.cpp" "$from/layers/fully_connected_layer.cpp" "$from/utils/tensor.cpp" "$from/utils/loss.cpp" \
  -s -o "$here/../../assets/js/scratch.wasm"
ls -l "$here/../../assets/js/scratch.wasm"
