"""
Regression tests for `NuRadioMC.utilities.attenuation.get_attenuation_length` and its C++ counterpart in
`attenuation.h`, which the analytic ray tracer uses by default:

- in the ice it is finite and well above the 1 m floor of the function for every model and depth up to 600 MHz
  (PR #98: negative attenuation lengths of the Greenland model; the floor would hide them). At 1 GHz GL1 reaches
  the floor near the bedrock (linear frequency dependence), so there only the floor is checked. The infinite path
  lengths and travel times of PR #98 are not tested here;
- the C++ and the python version agree in the ice (PR #923: the C++ version had no 1 m floor);
- above the surface it is infinite (PR #402: attenuation in air for positive z), in C++ 1e130. PR #923 had lost this in
  the C++ version;
- scalar and array inputs give the same values.
"""
import sys

import numpy as np
import pytest

from NuRadioMC.SignalProp.AnalyticRayTracingImpl import single_layer_analytic_raytracer
from NuRadioMC.utilities.attenuation import get_attenuation_length, model_to_int
from NuRadioReco.utilities import units

MODELS = ['SP1', 'GL1', 'GL2', 'GL3', 'MB1']
DEPTHS = {
    'SP1': np.array([-2700, -1500, -500, -100, -1]) * units.m,
    'GL1': np.array([-3000, -1500, -500, -100, -1]) * units.m,
    'GL2': np.array([-3000, -1500, -500, -100, -1]) * units.m,
    'GL3': np.array([-3000, -1500, -500, -100, -1]) * units.m,
    'MB1': np.array([-570, -400, -200, -50, -1]) * units.m,
}
FREQUENCIES = np.array([50, 100, 200, 400, 600, 1000]) * units.MHz
MIN_ATTENUATION_LENGTH = 50 * units.m  # up to 600 MHz

needs_cpp = pytest.mark.skipif(
    not single_layer_analytic_raytracer.cpp_available, reason="the C++ ray tracer is not compiled")


def _get_attenuation_length_cpp(z, frequency, model):
    return single_layer_analytic_raytracer.cpp_wrapper.get_attenuation_length(z, frequency, model_to_int[model])


@pytest.mark.parametrize("model", MODELS)
def test_in_ice(model):
    for z in DEPTHS[model]:
        att = get_attenuation_length(z, FREQUENCIES, model)
        assert att.shape == FREQUENCIES.shape
        assert np.all(np.isfinite(att)) and np.all(att >= 1 * units.m), f"z = {z}: {att}"
        assert np.all(att[FREQUENCIES <= 600 * units.MHz] > MIN_ATTENUATION_LENGTH), f"z = {z}: {att}"
        np.testing.assert_allclose(att, [get_attenuation_length(z, f, model) for f in FREQUENCIES], rtol=1e-12)

    for frequency in FREQUENCIES:
        att = get_attenuation_length(DEPTHS[model], frequency, model)
        np.testing.assert_allclose(att, [get_attenuation_length(z, frequency, model) for z in DEPTHS[model]], rtol=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_in_air(model):
    z_air = np.array([1, 100]) * units.m
    for z in z_air:
        assert get_attenuation_length(z, 200 * units.MHz, model) == np.inf
        assert np.all(get_attenuation_length(z, FREQUENCIES, model) == np.inf)

    att = get_attenuation_length(np.append(DEPTHS[model], z_air), 200 * units.MHz, model)
    assert np.all(np.isfinite(att[:-2])) and np.all(att[-2:] == np.inf)


@needs_cpp
@pytest.mark.parametrize("model", MODELS)
def test_cpp_agrees_with_python(model):
    # deeper than the first entry of the GL3 table (4.5 m): above it C++ extrapolates, python uses the first entry.
    # C++ rounds the depth step of that table. GL1 reaches the floor at 1.5 GHz
    rtol = 1e-3 if model == 'GL3' else 1e-10
    for z in np.append(DEPTHS[model][:-1], -10 * units.m):
        for frequency in np.append(FREQUENCIES, 1500 * units.MHz):
            np.testing.assert_allclose(
                _get_attenuation_length_cpp(z, frequency, model), get_attenuation_length(z, frequency, model),
                rtol=rtol, err_msg=f"z = {z}, frequency = {frequency}")


@needs_cpp
@pytest.mark.parametrize("model", MODELS)
def test_cpp_in_air(model):
    assert _get_attenuation_length_cpp(10 * units.m, 200 * units.MHz, model) > 1e100  # 1e130 stands for infinity


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
