#!/usr/bin/env bash
# Download the official KITTI object devkit, apply the small CLI patch and compile it.
#   tools/kitti_eval/build.sh            -> tools/kitti_eval/build/evaluate_object
# Needs: curl, unzip, patch, a C++ compiler and the Boost headers (boost::geometry).
#   Linux: conda install -c conda-forge libboost-headers   (or apt install libboost-dev)
#   macOS: brew install boost
# Override the Boost location with BOOST_INCLUDE=/path/to/include.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$here/build"
url="${KITTI_DEVKIT_URL:-https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip}"

boost_inc="${BOOST_INCLUDE:-}"
if [ -z "$boost_inc" ]; then
  for d in "${CONDA_PREFIX:-/nonexistent}/include" /opt/homebrew/include /usr/local/include /usr/include; do
    if [ -f "$d/boost/geometry.hpp" ]; then boost_inc="$d"; break; fi
  done
fi
[ -n "$boost_inc" ] || { echo "Boost headers not found; install them or set BOOST_INCLUDE" >&2; exit 1; }
cxx="${CXX:-$(command -v g++ || command -v clang++)}"

mkdir -p "$build"
if [ ! -f "$build/devkit_object.zip" ]; then curl -fsSL -o "$build/devkit_object.zip" "$url"; fi
rm -rf "$build/src" && mkdir -p "$build/src"
unzip -q -o "$build/devkit_object.zip" -d "$build/src"
cp "$build/src/cpp/evaluate_object.cpp" "$build/src/cpp/mail.h" "$build/"
(cd "$build" && patch -s -p1 evaluate_object.cpp < "$here/evaluate_object.patch")
"$cxx" -O3 -DNDEBUG -std=c++17 -I"$boost_inc" -o "$build/evaluate_object" "$build/evaluate_object.cpp"
echo "built $build/evaluate_object"
