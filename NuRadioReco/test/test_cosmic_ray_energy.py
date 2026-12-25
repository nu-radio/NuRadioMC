"""
Regression tests for ``cosmicRayEnergyReconstructor`` with a fixed distance to Xmax:

- the scale parameter is a second order polynomial of the zenith angle (PR #682);
- a negative distance (Xmax below the detector) gives a warning and its absolute value is used. The check for it was
  never true, so the energy was negative.
"""
import sys
import types
from unittest import mock

import numpy as np
import pytest

from NuRadioReco.framework.electric_field import ElectricField
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.parameters import electricFieldParameters as efp
from NuRadioReco.framework.parameters import stationParameters as stnp
from NuRadioReco.framework.station import Station
from NuRadioReco.modules.cosmicRayEnergyReconstructor import cosmicRayEnergyReconstructor
from NuRadioReco.utilities import units

ZENITH = 45 * units.deg


def _energy(xmax_distance, quadratic_term=0.):
    station = Station(1)
    station.set_is_cosmic_ray()
    station[stnp.zenith] = ZENITH
    station[stnp.azimuth] = 20 * units.deg

    times = np.arange(256) * units.ns
    pulse = 1 * units.mV / units.m * np.exp(-0.5 * ((times - 100 * units.ns) / (5 * units.ns)) ** 2)
    efield = ElectricField([0])
    efield.set_trace(np.array([0 * pulse, pulse, pulse]), 1 * units.GHz)
    efield[efp.cr_spectrum_slope] = 0.  # no falloff term
    efield[efp.cr_spectrum_quadratic_term] = quadratic_term
    station.add_electric_field(efield)

    # not the real atmosphere: radiotools (<= 0.2.5) cannot create it with numpy >= 2.4
    atmosphere = types.SimpleNamespace(get_distance_xmax_geometric=lambda *args, **kwargs: xmax_distance)
    with mock.patch("radiotools.atmosphere.models.Atmosphere", return_value=atmosphere):
        reconstructor = cosmicRayEnergyReconstructor()
    reconstructor.begin('auger')
    return reconstructor.run(Event(1, 1), station, None)


def test_scale_parameter():
    # the quadratic term selects the parametrization inside / outside of the Cherenkov ring, here for Auger
    scales = [np.polyval(coefficients, ZENITH)
              for coefficients in [(229.96, -123.75, 110.51), (214.46, -111.01, 119.18)]]
    ratio = _energy(1 * units.km, quadratic_term=0.) / _energy(1 * units.km, quadratic_term=1.)
    np.testing.assert_allclose(ratio, scales[1] / scales[0])


def test_negative_xmax_distance(caplog):
    energy = _energy(1 * units.km)
    assert energy > 0 and "distance to Xmax is negative" not in caplog.text
    np.testing.assert_allclose(_energy(-1 * units.km), energy)
    assert "distance to Xmax is negative" in caplog.text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
