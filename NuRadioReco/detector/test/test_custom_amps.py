"""
Tests the amplifier shipped in ``NuRadioReco/data/detector/amplifiers`` and the loader of custom amplifiers
(``NuRadioReco/detector/amps/custom``):

* the shipped amplifier is the ARIANNA measurement it was made from and has the gain and band of its name,
* the ARIANNA amplifier types 100, 200, 300 still come from the ARIANNA loader,
* files are interpolated as before (linear magnitude, 0 outside the range),
* the example in ``amps/custom/README.md`` loads,
* an amplifier name in both folders raises an error.
"""
import os
import re

import numpy as np
import pytest

from NuRadioReco.detector import detector, detector_base
from NuRadioReco.detector.ARIANNA import analog_components
from NuRadioReco.utilities import units

GENERIC_AMP = "amp_60dB_110_450MHz"
FREQUENCIES = np.linspace(0, 2.5, 25001) * units.GHz

README = os.path.join(os.path.dirname(detector_base.__file__), "amps", "custom", "README.md")


def make_detector(amp_type):
    description = {
        "stations": {"1": {"station_id": 1, "pos_easting": 0., "pos_northing": 0., "pos_altitude": 0.,
                           "pos_site": "mooresbay", "reference_station": 1}},
        "channels": {"0": {"station_id": 1, "channel_id": 0, "amp_type": amp_type, "adc_n_samples": 256,
                           "adc_sampling_frequency": 1., "ant_type": "createLPDA_100MHz_InfFirn"}},
    }
    return detector.Detector(source="dictionary", dictionary=description)


def test_generic_amp_is_arianna_measurement():
    frequencies = np.arange(50, 700, 0.5) * units.MHz
    response = detector_base.get_custom_amp_response(frequencies, GENERIC_AMP)
    measurement = analog_components.get_amplifier_response(frequencies, "300", amp_measurement="300-03-04")
    # the file stores 6 digits
    np.testing.assert_allclose(response, measurement, rtol=1e-5, atol=0)


def test_generic_amp_matches_its_name():
    gain, f_low, f_high = map(float, re.fullmatch(r"amp_(\d+)dB_(\d+)_(\d+)MHz", GENERIC_AMP).groups())
    response = 20 * np.log10(np.maximum(np.abs(detector_base.get_custom_amp_response(FREQUENCIES, GENERIC_AMP)), 1e-10))
    assert response.max() == pytest.approx(gain, abs=1)
    band = FREQUENCIES[response > response.max() - 5] / units.MHz
    assert band[0] == pytest.approx(f_low, abs=5) and band[-1] == pytest.approx(f_high, abs=5)


def test_detector_returns_generic_amp():
    np.testing.assert_array_equal(make_detector(GENERIC_AMP).get_amplifier_response(1, 0, FREQUENCIES),
                                  detector_base.get_custom_amp_response(FREQUENCIES, GENERIC_AMP))


@pytest.mark.parametrize("amp_type", ["100", "200", "300"])
def test_arianna_amps_unchanged(amp_type):
    np.testing.assert_array_equal(make_detector(amp_type).get_amplifier_response(1, 0, FREQUENCIES),
                                  analog_components.get_amplifier_response(FREQUENCIES, amp_type))


def test_unknown_amp_raises():
    with pytest.raises(ValueError):
        detector_base.get_custom_amp_response(FREQUENCIES, "no_such_amp")


def test_linear_format_unchanged(tmp_path):
    data = np.array([[1e6, 0.3, 0.4], [2e6, 0.5, -0.2], [4e6, 0.1, 1.0]])
    np.savetxt(tmp_path / "csv_amp_v.csv", data, header="Frequency [Hz], S21 [mag], S21 [phase] [rad]")
    custom = detector_base._load_custom_amp("csv_amp_v", directory=str(tmp_path))
    frequencies = np.linspace(0, 5, 51) * units.MHz
    f_data = data[:, 0] * units.Hz
    np.testing.assert_array_equal(custom["gain"](frequencies), np.interp(frequencies, f_data, data[:, 1], left=0, right=0))
    np.testing.assert_array_equal(custom["phase"](frequencies),
                                  np.exp(1j * np.interp(frequencies, f_data, data[:, 2], left=0, right=0)))


def test_readme_example_loads(tmp_path):
    with open(README) as f:
        text = f.read()
    example = [line[4:] for line in text.splitlines() if re.match(r"^    \S", line) and "(...)" not in line]
    assert example, "no example block found in README"
    (tmp_path / "readme_example.csv").write_text("\n".join(example) + "\n")
    custom = detector_base._load_custom_amp("readme_example", directory=str(tmp_path))
    assert custom is not None
    assert np.isfinite(custom["gain"](np.array([1 * units.MHz]))).all()


def test_name_in_both_folders_raises(tmp_path, monkeypatch):
    shipped = os.path.join(detector_base._SHIPPED_AMP_DIRECTORY, f"{GENERIC_AMP}.csv")
    (tmp_path / f"{GENERIC_AMP}.csv").write_bytes(open(shipped, "rb").read())
    monkeypatch.setattr(detector_base, "_CUSTOM_AMP_DIRECTORY", str(tmp_path))
    detector_base._load_custom_amp.cache_clear()
    try:
        with pytest.raises(ValueError, match=GENERIC_AMP):
            detector_base._load_custom_amp(GENERIC_AMP)
        with pytest.raises(ValueError, match=GENERIC_AMP):
            detector_base.get_custom_amp_response(FREQUENCIES, GENERIC_AMP)
    finally:
        detector_base._load_custom_amp.cache_clear()


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
