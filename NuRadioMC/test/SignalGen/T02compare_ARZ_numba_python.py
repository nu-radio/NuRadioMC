#!/usr/bin/env python3
"""
Compare the numba and Rust implementations of the ARZ vector potential with the python implementation.

``ARZ.get_vector_potential_numba`` is optimised for numba, ``ARZ.get_vector_potential_rust`` is the
optional Rust implementation (built with ``NuRadioMC/SignalGen/ARZ/RustARZ/install.sh``) and
``ARZ.get_vector_potential`` is the vectorised python implementation (used without numba and Rust).
Each available compiled implementation has to agree with the python implementation up to floating
point rounding for

* a grid of shower types, viewing angles over the full range of 0 to 180 deg (on, near and far
  off the Cherenkov angle), distances, trace lengths and interpolation settings;
* random parameter sets (also index of refraction, electromagnetic fraction, odd and short traces);
* an observer exactly on the shower axis at a point of the charge-excess profile (division by
  zero: both have to return the same NaN values instead of raising an error);
* unsupported shower types: both have to raise the same exception with the same message.

The Rust implementation has to give bit-identical results for any number of threads, and ``ARZ.set_n_threads``
has to take effect at runtime.

coverage.py cannot trace numba-compiled code. With ``NUMBA_DISABLE_JIT=1``, the same loop implementation
(``ARZ._get_vector_potential_loops``) runs as python and is compared on a reduced set of cases (it is slow
without numba), which measures its test coverage.

Exits with a non-zero code on failure.
"""
import functools
import sys
import numpy as np

from NuRadioReco.utilities import units
from NuRadioMC.SignalGen.ARZ import ARZ

#: Maximal allowed deviation relative to the maximum of the vector potential. numba's implementations
#: of e.g. ``np.interp`` round differently than numpy, which leads to relative differences of up to
#: ~2e-10 (also for the previous numba implementation, which compiled the python implementation).
RTOL = 1e-8

# label: (implementation, whether to test a reduced set of cases)
implementations = {}
if ARZ.numba_available:
    implementations["numba implementation"] = (ARZ.get_vector_potential_numba, False)
else:
    # numba disabled (NUMBA_DISABLE_JIT=1) or not installed: run the loop implementation as python (slow)
    implementations["loop implementation run as python (numba disabled)"] = (ARZ._get_vector_potential_loops, True)
if ARZ.rust_available:
    implementations["Rust implementation"] = (ARZ.get_vector_potential_rust, False)

arz = ARZ.ARZ(arz_version='ARZ2020', seed=1)
model_parameters = {
    "HAD": dict(Af=arz._Af_p, t0_pos=arz._t0_p_pos, freq_pos=arz._freq_p_pos, exp_pos=arz._exp_p_pos,
                t0_neg=arz._t0_p_neg, freq_neg=arz._freq_p_neg, exp_neg=arz._exp_p_neg),
    "EM": dict(Af=arz._Af_e, t0_pos=arz._t0_e_pos, freq_pos=arz._freq_e_pos, exp_pos=arz._exp_e_pos,
               t0_neg=arz._t0_e_neg, freq_neg=arz._freq_e_neg, exp_neg=arz._exp_e_neg),
}


def compare(case, loop_implementation, reference=ARZ.get_vector_potential, rtol=RTOL):
    """ Return None if both implementations agree, otherwise a description of the difference """
    library_type = case["shower_type"] if case["shower_type"] in model_parameters else "HAD"
    profile_depth, profile_ce = arz.get_shower_profile(case["energy"], library_type, case["iN"])
    args = (case["energy"], case["theta"], case["n_samples"], case["dt"], profile_depth, profile_ce)
    kwargs = dict(shower_type=case["shower_type"], n_index=case["n_index"], distance=case["distance"],
                  interp_factor=case["interp_factor"], interp_factor2=case["interp_factor2"],
                  shift_for_xmax=case["shift_for_xmax"], em_factor=case["em_factor"],
                  **model_parameters[library_type])
    results = []
    for function in (reference, loop_implementation):
        try:
            with np.errstate(all="ignore"):
                results.append(function(*args, **kwargs))
        except Exception as e:
            results.append(f"{type(e).__name__}: {e}")
    vp_python, vp_numba = results
    if isinstance(vp_python, str) and vp_python == vp_numba:
        return None if case.get("expect_error") else f"both raised {vp_python}"
    if case.get("expect_error"):
        return f"expected the same error, python: {vp_python if isinstance(vp_python, str) else 'ok'}, " \
               f"numba: {vp_numba if isinstance(vp_numba, str) else 'ok'}"
    if isinstance(vp_python, str) or isinstance(vp_numba, str):
        return f"python: {vp_python if isinstance(vp_python, str) else 'ok'}, " \
               f"numba: {vp_numba if isinstance(vp_numba, str) else 'ok'}"
    if vp_python.shape != vp_numba.shape:
        return f"shape {vp_numba.shape} vs. {vp_python.shape}"

    finite = np.isfinite(vp_python)
    if not np.array_equal(finite, np.isfinite(vp_numba)) or \
            not np.array_equal(vp_python[~finite], vp_numba[~finite], equal_nan=True):
        return "different NaN/inf values"
    if not finite.any():
        return None
    scale = np.max(np.abs(vp_python[finite]))
    deviation = np.max(np.abs(vp_numba[finite] - vp_python[finite]))
    if scale == 0:
        return None if deviation == 0 else f"zero vs. non-zero (max {deviation:.2e})"
    if not deviation <= rtol * scale:
        return f"relative deviation {deviation / scale:.2e}"
    return None


def grid_cases(reduced=False):
    n_index = 1.78
    cherenkov_angle = np.arccos(1. / n_index) / units.deg
    thetas = [0, 1, 10, 30, cherenkov_angle - 15, cherenkov_angle - 3, cherenkov_angle - 0.3, cherenkov_angle,
              cherenkov_angle + 0.3, cherenkov_angle + 3, cherenkov_angle + 15, cherenkov_angle + 20,
              cherenkov_angle + 30, 90, 120, 150, 180]
    traces = [(256, 0.5 * units.ns), (1024, 0.2 * units.ns)]
    if reduced:
        thetas = [0, cherenkov_angle - 0.3, cherenkov_angle, cherenkov_angle + 30, 180]
        traces = traces[:1]
    for shower_type, energy in [("HAD", 1e16 * units.eV), ("EM", 1e19 * units.eV)]:
        for theta in thetas:
            for distance in [10 * units.m, 1000 * units.m]:
                for n_samples, dt in traces:
                    for interp_factor, interp_factor2, shift_for_xmax in [(1, 100, False), (1, 1, False),
                                                                          (3, 20, True)]:
                        yield dict(shower_type=shower_type, energy=energy, iN=3, theta=theta * units.deg,
                                   distance=distance, n_samples=n_samples, dt=dt, interp_factor=interp_factor,
                                   interp_factor2=interp_factor2, shift_for_xmax=shift_for_xmax,
                                   n_index=n_index, em_factor=0.9)


def random_cases(n, max_samples=1024, seed=42):
    rng = np.random.default_rng(seed)
    for i in range(n):
        n_index = rng.uniform(1.3, 1.85)
        if i % 2:  # anywhere
            theta = rng.uniform(0, np.pi)
        else:  # close to the Cherenkov angle
            theta = np.clip(np.arccos(1. / n_index) + rng.normal(0, 3) * units.deg, 0, np.pi)
        yield dict(shower_type=str(rng.choice(["HAD", "EM"])), energy=10 ** rng.uniform(15, 20) * units.eV,
                   iN=int(rng.integers(0, 10)), theta=theta, distance=10 ** rng.uniform(0, 4) * units.m,
                   n_samples=int(rng.integers(2, max_samples + 1)), dt=rng.uniform(0.05, 1.) * units.ns,
                   interp_factor=int(rng.choice([1, 1, 2, 3])), interp_factor2=int(rng.choice([1, 2, 10, 100, 100, 500])),
                   shift_for_xmax=bool(rng.integers(0, 2)), n_index=n_index, em_factor=rng.uniform(0, 1))


def on_axis_cases():
    # observer exactly on the shower axis at a point of the profile: distance zero for this point
    profile_depth, _ = arz.get_shower_profile(1e18 * units.eV, "HAD", 1)
    for interp_factor2 in [1, 100]:
        yield dict(shower_type="HAD", energy=1e18 * units.eV, iN=1, theta=0.,
                   distance=profile_depth[len(profile_depth) // 2] / ARZ.rho, n_samples=256, dt=0.5 * units.ns,
                   interp_factor=1, interp_factor2=interp_factor2, shift_for_xmax=False, n_index=1.78, em_factor=1.)


def unsupported_shower_type_cases():
    for shower_type in ["TAU", "XYZ"]:
        yield dict(shower_type=shower_type, energy=1e18 * units.eV, iN=1, theta=np.arccos(1. / 1.78),
                   distance=1 * units.km, n_samples=256, dt=0.5 * units.ns, interp_factor=1, interp_factor2=100,
                   shift_for_xmax=False, n_index=1.78, em_factor=1., expect_error=True)


failed = False
for label, (loop_implementation, reduced) in implementations.items():
    failures = []
    n_tested = 0
    random = random_cases(10, max_samples=256) if reduced else random_cases(300)
    for name, cases in [("grid", grid_cases(reduced)), ("random", random), ("on axis", on_axis_cases()),
                        ("unsupported shower type", unsupported_shower_type_cases())]:
        for case in cases:
            n_tested += 1
            difference = compare(case, loop_implementation)
            if difference is not None:
                failures.append(f"{name}: {difference} for {case}")

    if failures:
        print(f"{label}: {len(failures)} of {n_tested} cases differ:\n\t" + "\n\t".join(failures[:30]))
        failed = True
    else:
        print(f"{label} and python implementation agree in all {n_tested} cases (rtol = {RTOL}).")

if ARZ.rust_available:
    failures = []
    for n_threads in [2, 3, 8]:
        threaded = functools.partial(ARZ.get_vector_potential_rust, n_threads=n_threads)
        for case in random_cases(30, seed=n_threads):
            difference = compare(case, threaded, reference=ARZ.get_vector_potential_rust, rtol=0)
            if difference is not None:
                failures.append(f"{n_threads} threads: {difference} for {case}")
    traces = {}
    for n_threads in [1, 4]:
        ARZ.set_n_threads(n_threads)
        traces[n_threads] = arz.get_time_trace(1e18 * units.eV, np.arccos(1. / 1.78) + 2 * units.deg, 1024,
                                               0.2 * units.ns, "HAD", 1.78, 1 * units.km, iN=1)
    ARZ.set_n_threads(1)
    if not np.array_equal(traces[1], traces[4]) or np.max(np.abs(traces[1])) == 0:
        failures.append("get_time_trace gives different (or no) traces with 1 and 4 threads")
    if failures:
        print(f"Rust implementation with threads: {len(failures)} checks failed:\n\t" + "\n\t".join(failures[:30]))
        failed = True
    else:
        print("Rust implementation gives the same results with 1, 2, 3, 4 and 8 threads.")
if failed:
    sys.exit(1)
