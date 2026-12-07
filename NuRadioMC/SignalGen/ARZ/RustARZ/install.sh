#!/bin/bash
# Builds the Rust implementation of the ARZ vector potential and places it next to ARZ.py.
# Needs a Rust toolchain (https://rustup.rs). $PYTHON selects the Python interpreter (default: python).
set -e
cd "$(dirname "$0")"
export PYO3_PYTHON="${PYTHON:-python}"
cargo build --release
case "$(uname -s)" in
	Darwin) lib=target/release/lib_arz_rust.dylib; ext=so ;;
	MINGW*|MSYS*|CYGWIN*) lib=target/release/_arz_rust.dll; ext=pyd ;;
	*) lib=target/release/lib_arz_rust.so; ext=so ;;
esac
cp "$lib" "../_arz_rust.abi3.$ext"
echo "installed ../_arz_rust.abi3.$ext"
