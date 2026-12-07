#!/bin/bash
# Builds the Rust implementation of the analytic ray tracer and places it in AnalyticRayTracingImpl.
# Needs a Rust toolchain (https://rustup.rs). $PYTHON selects the Python interpreter (default: python).
set -e
cd "$(dirname "$0")"
export PYO3_PYTHON="${PYTHON:-python}"
cargo build --release
case "$(uname -s)" in
	Darwin) lib=target/release/lib_raytracing_rust.dylib; ext=so ;;
	MINGW*|MSYS*|CYGWIN*) lib=target/release/_raytracing_rust.dll; ext=pyd ;;
	*) lib=target/release/lib_raytracing_rust.so; ext=so ;;
esac
cp "$lib" "../_raytracing_rust.abi3.$ext"
echo "installed ../_raytracing_rust.abi3.$ext"
