#!/bin/zsh
# mk_nano.sh: build nc_server and its tools into build-dev/ (or OUT) with the Command Line Tools alone (no Xcode).
# Matrix-unit kernels: 0.8.1's nemochonk.metallib (0.8.2's does not load on macOS 27.2.1). nc_* kernels: this tree's source,
# joined into one file and compiled at start (Gpu::add_source).
set -e
cd ${0:A:h}/..
OUT=${OUT:-build-dev}   # OUT=build-nano only for a build that is meant to be tested or served
mkdir -p $OUT
cp ${NC_METALLIB:?the nemochonk.metallib of the 0.8.1 release for this macOS} $OUT/
{
  print '#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n#pragma METAL fp contract(off)'
  grep -v '#pragma once' src/models/nemochonk/args.h
  grep -v '#include' kernels/model/nemochonk.metal
  for k in fast mtp w8 head att share; do [[ -f kernels/model/nc_$k.metal ]] && grep -v '#include' kernels/model/nc_$k.metal || true; done
} > $OUT/nc_kernels.metal
F=(-std=c++20 -O2 ${=CXXFLAGS_NX} -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface)
(( $# )) || set -- nc_server nc_test
pids=()
for t in "$@"; do clang++ $F tools/$t.mm -o $OUT/$t & pids+=($!); done
for p in $pids; do wait $p; done  # a failed compile stops the script (set -e)
ls -la $OUT | awk '{print $5, $9}' | tail -n +4
