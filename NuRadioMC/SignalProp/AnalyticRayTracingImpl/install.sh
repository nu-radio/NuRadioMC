#!/bin/bash
# Builds the compiled (Rust) implementation of the analytic ray tracer, see RustAnalyticRayTracing/README.md.
# Called on-the-fly when the extension module is missing. $PYTHON selects the Python interpreter (default: python).
set -e
cd "$(dirname "$0")"
if ! command -v cargo > /dev/null; then
	echo "cargo not found: install a Rust toolchain (https://rustup.rs) to use the Rust ray tracer"
	exit 1
fi
./RustAnalyticRayTracing/install.sh
