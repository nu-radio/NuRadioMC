# Rust implementation of the analytic ray tracer

The compiled backend of the single layer analytic ray tracer
(`NuRadioMC.SignalProp.AnalyticRayTracingImpl.single_layer_analytic_raytracer.ray_tracing_2D`, used by
`NuRadioMC.SignalProp.analyticraytracing.ray_tracing` with `use_cpp=True` or by default), as a Python extension
module written with [PyO3](https://pyo3.rs). It replaces the former C++ implementation (`CPPAnalyticRayTracing`,
which needed GSL) and has the same interface:

- `find_solutions(x1, x2, n_ice, delta_n, z_0, reflection=0, reflection_case=1, ice_reflection=0.)`: list of
  dicts (`type`, `C0`, `C1`, `reflection`, `reflection_case`) sorted by C0
- `get_attenuation_along_path(x1, x2, C0, frequency, n_ice, delta_n, z_0, model)`
- `get_attenuation_along_path_frequencies(x1, x2, C0, frequencies, n_ice, delta_n, z_0, model)`: the same for
  several frequencies in one call (new)
- `get_attenuation_length(z, frequency, model)`

`model` as in `NuRadioMC.utilities.attenuation.model_to_int`.

## Same results as the C++ implementation

`src/raytracing.rs` and `src/attenuation.rs` follow the C++ code operation by operation, `src/gsl.rs` is a port of
the GSL 2.8 algorithms the C++ code used (secant and Brent root finding, adaptive Gauss-Kronrod integration
`gsl_integration_qag` with 15 points). With the same math library the results are bit-identical to the C++
implementation compiled without FMA contraction (GCC on x86-64 Linux; clang on arm64 contracts by default, and so does
Homebrew's GSL). Differences to the C++ code:

- The C++ code aborted the program (GSL's default error handler) if the function value at an end of the search
  interval of the second or third solution is not finite, which happens for many values of n_ice other than 1.78
  (e.g. for 28 of 33 values between 1.70 and 1.86 in steps of 0.005 for one geometry, and for 11% of random
  geometries with random ice parameters). The Rust code skips that solution and returns the others.
- An unknown attenuation model raises a `ValueError` (the C++ code terminated the program).
- The integration workspace is reused between calls; the frequencies of `get_attenuation_along_path_frequencies`
  can be computed in parallel (environment variable `NURADIOMC_RAYTRACER_THREADS`, default 1). Each frequency is
  computed independently, so the result does not depend on the number of threads.

## Build

Needs a Rust toolchain (<https://rustup.rs>), any Python >= 3.7 (abi3 module: one build works for all Python
versions on the same platform):

```bash
NuRadioMC/SignalProp/AnalyticRayTracingImpl/install.sh            # uses `python` from PATH
PYTHON=/path/to/python NuRadioMC/SignalProp/AnalyticRayTracingImpl/install.sh
```

This places `_raytracing_rust.abi3.so` in `AnalyticRayTracingImpl`. If the module is missing, NuRadioMC runs this
on the fly at import (as for the C++ implementation before) and falls back to the python implementation if it fails.

## Test

`NuRadioMC/test/SignalProp/T12test_rust_raytracer.py` compares the results with reference values of the C++
implementation (`reference_raytracer_cpp.json`) and tests the interface and edge cases; `T01test_python_vs_cpp.py`
compares with the python implementation.
