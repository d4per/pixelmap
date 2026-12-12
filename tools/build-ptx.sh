#!/usr/bin/env bash
# Compiles pixelmap's CUDA kernels to the PTX that the `cuda` feature embeds.
#
#   tools/build-ptx.sh          regenerate rust/pixelmap/src/cuda/ptx/*.ptx
#   tools/build-ptx.sh --check  regenerate into a temp dir and fail if the committed
#                               files differ (skips, exit 0, if nvcc is missing)
#
# The PTX is committed so that building the crate needs no CUDA toolkit; only this script
# does. Run it after editing anything under src/cuda/kernels.
#
# Flags:
# - compute_75 (Turing) is the oldest architecture CUDA 13 still targets, and PTX for it
#   is JIT-compiled by the driver for any newer GPU.
# - --fmad=false and IEEE division and square root: the kernels must reproduce the CPU's
#   arithmetic exactly, and a fused multiply-add rounds once where the CPU rounds twice.
#
# nvcc stamps the PTX with its own ISA version, and a driver refuses PTX newer than it
# knows, even when every instruction in it is decades old. So the `.version` line is
# lowered to PTX_ISA, and ptxas then assembles the lowered file to prove that every
# instruction in it really exists in that ISA. Raise PTX_ISA only when ptxas says so; it
# sets the oldest driver that can load the kernels (7.0 is CUDA 11.0, driver 450). The
# crate itself needs a CUDA 12.0 driver for its graph calls (`MIN_DRIVER` in
# src/cuda/mod.rs), so PTX_ISA can rise to 8.0 without raising the requirement.
# `.pragma "used_bytes_mask"` lines are dropped too: they are only a hint to the
# assembler about which bytes of a parameter load are used, and they need ISA 8.3.
set -euo pipefail

PTX_ISA=7.0
ARCH=75

repo=$(cd "$(dirname "$0")/.." && pwd)
src="$repo/rust/pixelmap/src/cuda/kernels"
committed="$repo/rust/pixelmap/src/cuda/ptx"

check=0
if [[ "${1:-}" == "--check" ]]; then
    check=1
fi

nvcc=$(command -v nvcc || true)
if [[ -z "$nvcc" ]]; then
    for d in /usr/local/cuda/bin /usr/local/cuda-13*/bin; do
        if [[ -x "$d/nvcc" ]]; then nvcc="$d/nvcc"; break; fi
    done
fi
if [[ -z "$nvcc" ]]; then
    if (( check )); then
        echo "build-ptx: nvcc not found, freshness check skipped" >&2
        exit 0
    fi
    echo "build-ptx: nvcc not found; install the CUDA toolkit or put it on PATH" >&2
    exit 1
fi
ptxas="$(dirname "$nvcc")/ptxas"

if (( check )); then
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
else
    out="$committed"
    mkdir -p "$out"
fi

for cu in "$src"/*.cu; do
    name=$(basename "$cu" .cu)
    ptx="$out/$name.ptx"
    "$nvcc" -ptx -arch=compute_$ARCH \
        --fmad=false -prec-div=true -prec-sqrt=true -ftz=false \
        -std=c++17 -I "$src" -o "$ptx.raw" "$cu"
    # The header names the compiler build, which differs between installs and would make
    # the freshness check fail for no reason; keep only the release line.
    sed -E \
        -e "s/^\.version [0-9]+\.[0-9]+$/.version $PTX_ISA/" \
        -e '/^\/\/ Compiler Build ID:/d' \
        -e '/^\/\/ Based on NVVM/d' \
        -e '/^[[:space:]]*\.pragma "used_bytes_mask [0-9]+";$/d' \
        "$ptx.raw" > "$ptx"
    rm "$ptx.raw"
    "$ptxas" -arch=sm_$ARCH -o /dev/null "$ptx"

    if (( check )); then
        if ! diff -q "$ptx" "$committed/$name.ptx" > /dev/null; then
            echo "build-ptx: $committed/$name.ptx is stale; run tools/build-ptx.sh" >&2
            exit 1
        fi
    else
        echo "build-ptx: wrote $ptx"
    fi
done
