#!/usr/bin/env bash
set -eu
repo=$1
target=$2
work=$(mktemp -d)
# The pinned header includes igraph, unused by the two solver translation units.
sed '/#include <igraph\/igraph.h>/d' "$repo/Eva.h" > "$work/Eva.h"
sed '/pcl_visualizer.h/d' "$repo/funcs.cpp" > "$work/funcs.cpp"
cp "$repo/PCR.cpp" "$work/"
g++ -std=c++17 -O2 -fopenmp -I"$work" experiments/baselines/dual.cpp "$work/funcs.cpp" "$work/PCR.cpp" -o "$target" $(pkg-config --cflags --libs pcl_features pcl_filters)
