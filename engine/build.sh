#!/bin/sh
# Builds tiny.wasm from tiny.cpp. Needs clang and wasm-ld (LLVM 15 or newer).
set -e
cd "$(dirname "$0")"
clang++ --target=wasm32 -O3 -msimd128 -ffreestanding -nostdlib -fno-exceptions -fno-rtti \
  -std=c++17 -Wall -Wextra \
  -Wl,--no-entry -Wl,--strip-all -Wl,--initial-memory=1048576 \
  -o ../tiny.wasm tiny.cpp
ls -l ../tiny.wasm
