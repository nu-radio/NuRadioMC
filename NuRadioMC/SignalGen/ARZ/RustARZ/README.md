# Rust implementation of the ARZ vector potential (experimental)

`src/lib.rs` implements `NuRadioMC.SignalGen.ARZ.ARZ._get_vector_potential_loops` (the function that
`get_vector_potential_numba` compiles with numba) as a Python extension module with
[PyO3](https://pyo3.rs). It follows the python/numpy implementation operation by operation, including
numpy's `arange`, `linspace`, `interp` and pairwise summation, and raises the same exceptions.

## Build

Needs a Rust toolchain (<https://rustup.rs>) and Python >= 3.9 (PyO3 0.30 does not support Python 3.8):

```bash
NuRadioMC/SignalGen/ARZ/RustARZ/install.sh            # uses `python` from PATH
PYTHON=/path/to/python NuRadioMC/SignalGen/ARZ/RustARZ/install.sh
```

This places `_arz_rust.abi3.so` next to `ARZ.py`. The build is an abi3 module: one build works for all
Python versions >= 3.9 on the same platform. Delete the file to go back to numba.

## Use

`ARZ.ARZ` uses the Rust implementation if it is built (`ARZ.rust_available`), otherwise numba, otherwise
python. `ARZ.ARZ(..., use_rust=False)` switches it off. The environment variable `NURADIOMC_ARZ_THREADS`
sets the number of threads per call (default 1, e.g. for clusters running one simulation per core).
Each observer time is computed independently, so the result does not depend on the number of threads.

## Test

`NuRadioMC/test/SignalGen/T02compare_ARZ_numba_python.py` compares every available compiled implementation
(numba, Rust) with the python implementation.

The port was written with [fast-anything](https://github.com/EL4CTEO/fast-anything) (`scan`, `port`,
`verify`), which replays recorded calls and generated edge cases against the python function.
