#!/usr/bin/env python3
"""
Check the attenuation of the C++ ray tracer computed for all frequencies in one call
(``get_attenuation_along_path_frequencies``, with OpenMP threads if the build supports them):

* it gives bit-identical results to one call per frequency (``get_attenuation_along_path``), for all
  attenuation models and any number of threads;
* ``ray_tracing.get_attenuation`` gives the same results for any ``NURADIOMC_RAYTRACER_THREADS``, and also with
  builds that lack the call (python loop over the frequencies);
* invalid numbers of threads raise a ``ValueError``.

Skipped if the C++ ray tracer is not available. Exits with a non-zero code on failure.
"""
import os
import sys
import numpy as np
from numpy import testing

from NuRadioReco.utilities import units
from NuRadioMC.SignalProp import analyticraytracing as ray
from NuRadioMC.SignalProp.AnalyticRayTracingImpl import single_layer_analytic_raytracer as sl
from NuRadioMC.utilities import medium

FREQUENCIES = np.linspace(0, 500 * units.MHz, 129)
# (n_ice, delta_n, z_0) of the South Pole and Greenland
ICE_PARAMETERS = [(1.78, 0.425, 71. * units.m), (1.78, 0.51, 37.25 * units.m)]
# (start, stop) in the (y, z) plane of the C++ ray tracer: direct and refracted solutions
GEOMETRIES = [
    (np.array([0., -1500.]), np.array([1200., -200.])),
    (np.array([0., -525.]), np.array([116., -287.])),
    (np.array([0., -2000.]), np.array([2500., -5.])),
]
ATTENUATION_MODELS = [1, 2, 3, 4, 5]  # SP1, GL1, MB1, GL2, GL3


def solutions():
    for n_ice, delta_n, z_0 in ICE_PARAMETERS:
        for x1, x2 in GEOMETRIES:
            for solution in sl.cpp_wrapper.find_solutions(x1, x2, n_ice, delta_n, z_0, 0, 1, 0.):
                yield x1, x2, solution["C0"], n_ice, delta_n, z_0


def test_frequencies_equal_single_calls():
    n_solutions = 0
    for x1, x2, C0, n_ice, delta_n, z_0 in solutions():
        n_solutions += 1
        for model in ATTENUATION_MODELS:
            if model == 3 and x1[1] < -576 * units.m:
                continue  # MB1 below the ice of Moore's Bay: NaN, see test_nan
            single = np.array([sl.cpp_wrapper.get_attenuation_along_path(x1, x2, C0, f, n_ice, delta_n, z_0, model)
                               for f in FREQUENCIES])
            for n_threads in [1, 2, 3, 8]:
                all_frequencies = sl.cpp_wrapper.get_attenuation_along_path_frequencies(
                    x1, x2, C0, FREQUENCIES, n_ice, delta_n, z_0, model, n_threads)
                assert np.array_equal(all_frequencies, single, equal_nan=True), \
                    f"model {model}, {n_threads} threads: differs from one call per frequency"
    assert n_solutions >= 8, f"only {n_solutions} solutions, the geometries should have more"


def test_frequency_input():
    x1, x2, C0, n_ice, delta_n, z_0 = next(solutions())
    # an empty frequency array, a list, and a non-contiguous array
    assert len(sl.cpp_wrapper.get_attenuation_along_path_frequencies(
        x1, x2, C0, np.array([]), n_ice, delta_n, z_0, 1, 2)) == 0
    reference = sl.cpp_wrapper.get_attenuation_along_path_frequencies(
        x1, x2, C0, FREQUENCIES[::2], n_ice, delta_n, z_0, 1, 1)
    testing.assert_array_equal(sl.cpp_wrapper.get_attenuation_along_path_frequencies(
        x1, x2, C0, list(FREQUENCIES[::2]), n_ice, delta_n, z_0, 1, 2), reference)
    testing.assert_array_equal(sl.cpp_wrapper.get_attenuation_along_path_frequencies(
        x1, x2, C0, FREQUENCIES, n_ice, delta_n, z_0, 1, 2)[::2], reference)
    testing.assert_raises(ValueError, sl.cpp_wrapper.get_attenuation_along_path_frequencies,
                          x1, x2, C0, FREQUENCIES, n_ice, delta_n, z_0, 1, 0)


def test_nan():
    """ MB1 below the ice of Moore's Bay: the integration does not converge, NaN for every number of threads """
    x1, x2 = GEOMETRIES[0]
    n_ice, delta_n, z_0 = ICE_PARAMETERS[0]
    C0 = sl.cpp_wrapper.find_solutions(x1, x2, n_ice, delta_n, z_0, 0, 1, 0.)[0]["C0"]
    frequencies = FREQUENCIES[[10, 60]]
    single = [sl.cpp_wrapper.get_attenuation_along_path(x1, x2, C0, f, n_ice, delta_n, z_0, 3) for f in frequencies]
    assert np.all(np.isnan(single))
    assert np.all(np.isnan(sl.cpp_wrapper.get_attenuation_along_path_frequencies(
        x1, x2, C0, frequencies, n_ice, delta_n, z_0, 3, 2)))


def attenuation_ray_tracing(ice, attenuation_model):
    r = ray.ray_tracing(ice, use_cpp=True, attenuation_model=attenuation_model)
    attenuation = []
    for start in [np.array([-1000., 200., -1200.]), np.array([300., -100., -2000.])]:
        r.set_start_and_end_point(start, np.array([0., 0., -50.]))
        r.find_solutions()
        for iS in range(r.get_number_of_solutions()):
            attenuation.append(r.get_attenuation(iS, FREQUENCIES))
    assert len(attenuation) >= 2
    return np.array(attenuation)


def test_ray_tracing_number_of_threads():
    old = os.environ.get("NURADIOMC_RAYTRACER_THREADS")
    try:
        for ice, attenuation_model in [(medium.southpole_2015(), None), (medium.greenland_simple(), "GL3")]:
            os.environ.pop("NURADIOMC_RAYTRACER_THREADS", None)
            reference = attenuation_ray_tracing(ice, attenuation_model)
            for n_threads in ["1", "4"]:
                os.environ["NURADIOMC_RAYTRACER_THREADS"] = n_threads
                testing.assert_array_equal(attenuation_ray_tracing(ice, attenuation_model), reference)
            # builds from before this function existed: python loop over the frequencies
            sl.cpp_frequencies_available = False
            try:
                testing.assert_array_equal(attenuation_ray_tracing(ice, attenuation_model), reference)
            finally:
                sl.cpp_frequencies_available = True
        for invalid in ["0", "-2", "two"]:
            os.environ["NURADIOMC_RAYTRACER_THREADS"] = invalid
            testing.assert_raises(ValueError, attenuation_ray_tracing, medium.southpole_2015(), None)
    finally:
        if old is None:
            os.environ.pop("NURADIOMC_RAYTRACER_THREADS", None)
        else:
            os.environ["NURADIOMC_RAYTRACER_THREADS"] = old


if __name__ == "__main__":
    if not sl.cpp_available:
        print("C++ ray tracer not available, skipping T13test_cpp_attenuation_threads")
    else:
        assert sl.cpp_frequencies_available, \
            "the C++ ray tracer lacks get_attenuation_along_path_frequencies: rebuild it with install.sh"
        print(f"C++ ray tracer built with OpenMP: {sl.cpp_wrapper.is_openmp_enabled()}")
        if os.environ.get("GITHUB_ACTIONS") == "true" and sys.platform.startswith("linux"):
            # GCC on the CI runners supports OpenMP: without it, this test would not run several threads
            assert sl.cpp_wrapper.is_openmp_enabled(), "the C++ ray tracer was built without OpenMP in CI"
        for name, test in list(globals().items()):
            if name.startswith("test_") and callable(test):
                test()
                print(f"{name} passed")
        print("T13test_cpp_attenuation_threads passed without issues")
