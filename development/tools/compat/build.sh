#!/usr/bin/env bash
set -eu
home=$(cd "$(dirname "$0")" && pwd)
sdk="${SDK:?set SDK to the WASI SDK directory}/bin"
build="${BUILD:?set BUILD to an empty build directory}"
codec="${1:-hevc}"
case "$codec" in hevc|ffv1) true;; *) exit 2;; esac
tarball="${ARCHIVE:?set ARCHIVE to the FFmpeg 7.1.6 tarball}"
printf '%s  %s\n' d1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f "$tarball" | sha256sum -c -
dest="${DEST:-$home/../../assets/compiled}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
build="$build/$codec"
mkdir -p "$build"
cd "$build"
if [ ! -f config.h ]; then
  tar -xf "$tarball" --strip-components=1
  ./configure --cc="$sdk/clang" --ar="$sdk/llvm-ar" --ranlib="$sdk/llvm-ranlib" --nm="$sdk/llvm-nm" --strip="$sdk/llvm-strip" \
    --arch=wasm32 --target-os=none --enable-cross-compile --disable-asm --disable-runtime-cpudetect \
    --disable-programs --disable-doc --disable-debug --disable-autodetect --disable-network --disable-everything --disable-pthreads \
    --disable-w32threads --disable-os2threads --disable-avdevice --disable-avformat --disable-avfilter --disable-swscale --disable-swresample --disable-postproc \
    --enable-decoder="$codec" --extra-cflags='-O3 -msimd128 -mbulk-memory -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_MMAN' --extra-libs='-lwasi-emulated-signal -lwasi-emulated-process-clocks -lwasi-emulated-mman'
fi
make -j1 libavcodec/libavcodec.a libavutil/libavutil.a
cp COPYING.LGPLv2.1 "$dest/"
"$sdk/clang" -O3 -msimd128 -mbulk-memory -mexec-model=reactor -Wl,-z,stack-size=2097152 -Wl,--strip-all -Wl,--max-memory=536870912 -I. "$home/$codec.c" libavcodec/libavcodec.a libavutil/libavutil.a -lwasi-emulated-signal -lwasi-emulated-process-clocks -lwasi-emulated-mman -o "$dest/$codec.wasm"
