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
python. `ARZ.ARZ(..., use_rust=False)` switches it off. `ARZ.set_n_threads(n)` sets the number of threads
per call at runtime, for all `ARZ` instances; the environment variable `NURADIOMC_ARZ_THREADS` sets the default
(default 1, e.g. for clusters running one simulation per core).
Each observer time is computed independently, so the result does not depend on the number of threads.

## Test

`NuRadioMC/test/SignalGen/T02compare_ARZ_numba_python.py` compares every available compiled implementation
(numba, Rust) with the python implementation.

## How the port was made: fast-anything

The port was written with [fast-anything](https://github.com/EL4CTEO/fast-anything) (commit `029942b`,
2026-12-04), which profiles a python workload, records real calls of a function and replays them, together with
generated edge cases (NaN, infinities, -0.0, empty and long inputs), against the python function. It is a
development tool, not a dependency of NuRadioMC: the tests above check the Rust code. To repeat the process, e.g.
after changing `_get_vector_potential_loops`, from the repository root:

```bash
cp NuRadioMC/SignalGen/ARZ/RustARZ/fast_anything_workload.py fa_workload.py  # the workload must be in the app's folder
export NUMBA_DISABLE_JIT=1   # fast-anything profiles python, not numba-compiled code
fast-anything scan -- python fa_workload.py 30      # ranks the functions to port
fast-anything port NuRadioMC.SignalGen.ARZ.ARZ._get_vector_potential_loops     # records calls, creates a crate in .fast/
fast-anything verify NuRadioMC.SignalGen.ARZ.ARZ._get_vector_potential_loops   # replays calls and edge cases
```

`fast-anything port` creates its own crate in `.fast/` (ignored by git) and `verify` builds that one, so the
implementation has to be copied between it and `src/lib.rs`. With the version used, `verify` gave 230/230 identical results (24 recorded calls,
6 held out, 100 edge cases, 100 derived calls) and found one difference on its first run (numpy's `arange` for a
step larger than the range). What it does not cover: it only ports python functions (not C++, numba-compiled code
is profiled as python); its `enable` command, which loads the module from `.fast/`, is not suitable for a package
(`install.sh` and the switch in `ARZ.py` are written by hand); it compares within 1e-9, while
`T02compare_ARZ_numba_python.py` is the reference.
