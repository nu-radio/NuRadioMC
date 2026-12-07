#!/usr/bin/env python3
"""
Check the debug log messages of the analytic ray tracers (single layer and multilayer, all backends).

For several geometries (with and without solutions, reflections off the bottom), the full workflow of
``analyticraytracing.ray_tracing`` is run: ``set_start_and_end_point``, ``find_solutions`` and all methods
which return properties of the solutions or apply the propagation effects. It checks that

* with debug logging disabled, no numpy array is converted to a string, i.e., debug messages are only
  formatted if they are logged (formatting arrays took longer than the compiled ray tracing itself);
* with debug logging enabled, every log message can be formatted (lazy ``%``-formatting fails only when
  the message is emitted, so a wrong format string would not be noticed otherwise).

Exits with a non-zero code on failure.
"""
import logging
import sys
import numpy as np

from NuRadioReco.utilities import units
from NuRadioReco.framework.electric_field import ElectricField
from NuRadioMC.SignalProp import analyticraytracing as ray
from NuRadioMC.SignalProp.AnalyticRayTracingImpl.single_layer_analytic_raytracer import cpp_available
from NuRadioMC.utilities import medium, medium_base

CONFIGS = {
    "single layer, python": (medium.southpole_2015, dict(use_cpp=False, compile_numba=False)),
    "single layer, numba": (medium.southpole_2015, dict(use_cpp=False, compile_numba=True)),
    "single layer, reflective bottom": (medium.mooresbay_simple, dict(use_cpp=False, n_reflections=1)),
    "multilayer, python": (lambda: medium_base.IceModelExpLayers.from_IceModel(medium.southpole_2015()),
                           dict(use_cpp=False, compile_numba=False)),
    "multilayer, numba": (lambda: medium_base.IceModelExpLayers.from_IceModel(medium.southpole_2015()),
                          dict(use_cpp=False, compile_numba=True)),
}
if cpp_available:
    CONFIGS["single layer, Rust"] = (medium.southpole_2015, dict(use_cpp=True))
    CONFIGS["single layer, Rust, reflective bottom"] = (medium.mooresbay_simple, dict(use_cpp=True, n_reflections=1))

# (start, stop): direct and refracted solutions, start above the stop (swapped internally), deep and
# shallow receivers (the latter can be in the shadow zone without solutions)
GEOMETRIES = [
    (np.array([-1000., 200., -1200.]), np.array([0., 0., -200.])),
    (np.array([0., 0., -525.]), np.array([116., 0., -287.])),
    (np.array([0., 0., -50.]), np.array([300., 100., -400.])),
    (np.array([-2500., 0., -1500.]), np.array([0., 0., -2.])),
    (np.array([100., -200., -300.]), np.array([0., 0., -1.])),
]
# Moore's Bay: both points above the reflective bottom at -576 m, so that there are reflected solutions
GEOMETRIES_REFLECTIVE_BOTTOM = [
    (np.array([-300., 0., -400.]), np.array([0., 0., -2.])),
    (np.array([0., 0., -500.]), np.array([200., 50., -100.])),
]
FREQUENCIES = np.linspace(0, 1, 101) * units.GHz

n_formatted = [0]


def counting_formatter(value):
    n_formatted[0] += 1
    return str(value)


class RecordingHandler(logging.Handler):
    """ Formats every record (as an emitting handler would) and keeps formatting errors """

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.n_records = 0
        self.errors = []

    def emit(self, record):
        self.n_records += 1
        try:
            record.getMessage()
        except Exception as e:
            self.errors.append(f"{record.pathname}:{record.lineno}: {type(e).__name__}: {e}")


def run_workflow(ray_tracer, efield, geometries):
    """ Call all methods of the ray tracer which are used in a simulation; return the number of solutions """
    n_solutions = 0
    for start, stop in geometries:
        ray_tracer.set_start_and_end_point(start * units.m, stop * units.m)
        ray_tracer.find_solutions()
        for iS in range(ray_tracer.get_number_of_solutions()):
            n_solutions += 1
            ray_tracer.get_solution_type(iS)
            ray_tracer.get_launch_vector(iS)
            ray_tracer.get_receive_vector(iS)
            ray_tracer.get_reflection_angle(iS)
            ray_tracer.get_path(iS, n_points=100)
            ray_tracer.get_path_length(iS)
            ray_tracer.get_travel_time(iS)
            ray_tracer.get_attenuation(iS, FREQUENCIES)
            ray_tracer.get_focusing(iS)
            ray_tracer.get_raytracing_output(iS)
            ray_tracer.apply_propagation_effects(efield, iS)
    return n_solutions


def main():
    nuradiomc_logger = logging.getLogger("NuRadioMC")
    handlers, level = nuradiomc_logger.handlers[:], nuradiomc_logger.level

    efield = ElectricField([0])
    trace = np.zeros((3, 512))
    trace[1, 256] = 1 * units.V / units.m
    errors = []
    try:
        for name, (get_ice, kwargs) in CONFIGS.items():
            config = dict(propagation=dict(attenuate_ice=True, focusing=True, focusing_limit=2, n_freq=25,
                                           birefringence=False, attenuation_model="SP1"))
            for debug in (False, True):
                handler = RecordingHandler()
                nuradiomc_logger.handlers = [handler]  # capture instead of printing
                nuradiomc_logger.setLevel(logging.DEBUG if debug else logging.WARNING)
                log_level = logging.DEBUG if debug else logging.WARNING
                ray_tracer = ray.ray_tracing(get_ice(), log_level=log_level, config=config, **kwargs)
                efield.set_trace(trace, 2 * units.GHz)

                np.set_printoptions(formatter={'float_kind': counting_formatter})
                n_formatted[0] = 0
                try:
                    geometries = GEOMETRIES_REFLECTIVE_BOTTOM if "reflective bottom" in name else GEOMETRIES
                    n_solutions = run_workflow(ray_tracer, efield, geometries)
                finally:
                    np.set_printoptions(formatter=None)

                mode = "debug" if debug else "no debug"
                print(f"{name:40s} {mode:8s}: {n_solutions:2d} solutions, {handler.n_records:4d} log records, "
                      f"{n_formatted[0]:4d} floats of arrays formatted")
                if n_solutions == 0:
                    errors.append(f"{name}: no ray tracing solutions, the test does not exercise the ray tracer")
                if not debug and n_formatted[0]:
                    errors.append(f"{name}: {n_formatted[0]} floats of numpy arrays were formatted "
                                  "although debug logging is disabled")
                if debug and handler.n_records == 0:
                    errors.append(f"{name}: no debug messages, the test does not check them")
                errors += [f"{name}: {error}" for error in handler.errors]
    finally:
        nuradiomc_logger.handlers = handlers
        nuradiomc_logger.setLevel(level)

    if errors:
        print("\n".join(errors[:30]))
        sys.exit(1)
    print("Debug messages of the analytic ray tracers are only formatted if debug logging is enabled, "
          "and all can be formatted.")


if __name__ == "__main__":
    main()
