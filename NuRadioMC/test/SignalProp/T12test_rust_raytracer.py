"""
Tests of the compiled (Rust) analytic ray tracer ``_raytracing_rust``, which replaced the C++ implementation.

1. Comparison with the C++ implementation: ``reference_raytracer_cpp.json`` holds the solutions and attenuation
   factors of 200 random geometries in the simple South Pole, Greenland and Moore's Bay ice models (with bottom
   reflections), computed with the C++ ray tracer of NuRadioMC v3 (``CPPAnalyticRayTracing``, GSL 2.8, compiled
   without FMA contraction as GCC does on x86-64 Linux). The Rust implementation follows the C++ code and the GSL
   algorithms operation by operation and gives bit-identical results with the same math library (the numbers of
   bit-identical results are printed). Another math library (or FMA contraction, as in the C++ build on macOS/arm64)
   changes the last bits, which the root finding can turn into relative differences of up to ~5e-6 in C0, the adaptive
   integration into differences of the attenuation factor of up to ~5e-6, and, rarely, a different number of
   solutions; hence the tolerances below. Changes of the root finding that converge to the same roots within these
   tolerances (e.g. a different secant update) are therefore only visible in the number of bit-identical results.
2. Interface and edge cases: argument types, errors, cases in which the C++ implementation aborted the program.
"""
import json
import os
import sys

import numpy as np

from NuRadioMC.SignalProp.AnalyticRayTracingImpl import single_layer_analytic_raytracer

if not single_layer_analytic_raytracer.rust_available:
    sys.exit("The Rust ray tracer is not available (see NuRadioMC/SignalProp/AnalyticRayTracingImpl/install.sh)")

from NuRadioMC.SignalProp.AnalyticRayTracingImpl import _raytracing_rust as rust

failures = []


def check(condition, message):
    if not condition:
        failures.append(message)
        print("FAILED:", message)


# 1. comparison with the C++ implementation
reference = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_raytracer_cpp.json")))
frequencies = reference["frequencies"]
n_cases = len(reference["cases"])
n_same_solutions = 0
n_identical = 0
n_attenuation = 0
n_attenuation_identical = 0
max_rel_c0 = 0.
max_rel_attenuation = 0.
for i, case in enumerate(reference["cases"]):
    solutions = rust.find_solutions(case["x1"], case["x2"], case["n_ice"], case["delta_n"], case["z_0"],
                                    case["reflection"], case["reflection_case"], case["ice_reflection"])
    expected = case["solutions"]
    if [s["type"] for s in solutions] != [s["type"] for s in expected]:
        print(f"case {i}: solution types {[s['type'] for s in solutions]}, C++: {[s['type'] for s in expected]}")
        continue
    n_same_solutions += 1
    identical = True
    for s, e in zip(solutions, expected):
        identical &= s["C0"] == e["C0"] and s["C1"] == e["C1"]
        max_rel_c0 = max(max_rel_c0, abs(s["C0"] - e["C0"]) / e["C0"])
        check(s["reflection"] == case["reflection"] and s["reflection_case"] == case["reflection_case"],
              f"case {i}: reflection entries")
        for model, expected_attenuation in e["attenuation"].items():
            attenuation = rust.get_attenuation_along_path_frequencies(
                case["x1"], case["x2"], e["C0"], frequencies, case["n_ice"], case["delta_n"], case["z_0"], int(model))
            for a, b in zip(attenuation, expected_attenuation):
                n_attenuation += 1
                if a == b or (np.isnan(a) and np.isnan(b)):
                    n_attenuation_identical += 1
                    continue
                check(not (np.isnan(a) or np.isnan(b)), f"case {i}, model {model}: attenuation {a}, C++: {b}")
                max_rel_attenuation = max(max_rel_attenuation, abs(a - b) / abs(b))
    n_identical += identical

print(f"same number and types of solutions as the C++ implementation in {n_same_solutions} of {n_cases} cases, "
      f"bit-identical in {n_identical} (max. relative deviation of C0: {max_rel_c0:.1e})")
print(f"attenuation (given C0): bit-identical in {n_attenuation_identical} of {n_attenuation} "
      f"(max. relative deviation {max_rel_attenuation:.1e})")
check(n_same_solutions >= 0.98 * n_cases, "number or types of solutions differ from the C++ implementation")
check(max_rel_c0 < 1e-5, "C0 differs from the C++ implementation")
check(max_rel_attenuation < 1e-5, "attenuation differs from the C++ implementation")

# 2. interface and edge cases
x1, x2 = (0., -200.), (500., -50.)
ice = (1.78, 0.426, 71.)
reference_solutions = rust.find_solutions(x1, x2, *ice, 0, 1, 100.)
check(len(reference_solutions) == 2, "two solutions expected")
check(reference_solutions == sorted(reference_solutions, key=lambda s: s["C0"]), "solutions sorted by C0")
check(set(reference_solutions[0]) == {"type", "C0", "C1", "reflection", "reflection_case"}, "keys of a solution")
for a, b in [(list(x1), list(x2)), (np.array(x1), np.array(x2)), (np.array([0., -200., 7.]), np.array(x2))]:
    check(rust.find_solutions(a, b, *ice, 0, 1, 100.) == reference_solutions, f"input types {type(a)}")
check(rust.find_solutions(x1, x2, *ice) == reference_solutions, "default arguments")
check(rust.find_solutions(x1, x2, *ice, np.int64(0), np.int32(1), np.float32(100.)) == reference_solutions,
      "numpy scalars as arguments")

attenuation = rust.get_attenuation_along_path_frequencies(x1, x2, reference_solutions[0]["C0"], [0.1, 0.3, 1.5],
                                                          *ice, 1)
check(attenuation == [rust.get_attenuation_along_path(x1, x2, reference_solutions[0]["C0"], f, *ice, 1)
                      for f in [0.1, 0.3, 1.5]], "vectorized attenuation equals the scalar function")
check(all(0 < a < 1 for a in attenuation), "attenuation factors between 0 and 1")
check(rust.get_attenuation_along_path_frequencies(x1, x2, reference_solutions[0]["C0"], [], *ice, 1) == [],
      "no frequencies")


def raises(exception, function, *args):
    try:
        function(*args)
    except exception:
        return True
    except Exception as e:
        print("unexpected exception", repr(e))
        return False
    return False


# the C++ implementation terminated the program for an unknown attenuation model
for model in (0, 6):
    check(raises(ValueError, rust.get_attenuation_length, -100., 0.1, model), f"model {model}: ValueError")
    check(raises(ValueError, rust.get_attenuation_along_path, x1, x2, 1., 0.1, *ice, model), f"model {model}")
check(raises(TypeError, rust.find_solutions, x1, x2, *ice, 1.5, 1, 100.), "non-integer reflection: TypeError")
check(raises(IndexError, rust.find_solutions, (0.,), x2, *ice), "too short position: IndexError")
check(raises(TypeError, rust.find_solutions, (0., "a"), x2, *ice), "non-numeric position: TypeError")

# the C++ implementation aborted the program (GSL error "function value is not finite") for most values of
# n_ice other than 1.78, e.g. 1.77 for this geometry
solutions = rust.find_solutions(x1, x2, 1.77, 0.45, 50., 0, 1, 100.)
check(len(solutions) == 1 and solutions[0]["type"] == 2, f"n_ice = 1.77: {solutions}")

# degenerate inputs give no solution or NaN instead of a crash
check(isinstance(rust.find_solutions((0., -100.), (0., -100.), *ice), list), "identical points")
check(rust.find_solutions((0., np.nan), x2, *ice) == [], "NaN position: no solution")
check(np.isnan(rust.get_attenuation_along_path(x1, x2, np.nan, 0.1, *ice, 1)), "NaN C0: NaN attenuation")
check(rust.get_attenuation_length(10., 0.1, 1) >= 1, "attenuation length above the surface")

if failures:
    sys.exit(f"{len(failures)} checks failed")
print("T12test_rust_raytracer passed")
