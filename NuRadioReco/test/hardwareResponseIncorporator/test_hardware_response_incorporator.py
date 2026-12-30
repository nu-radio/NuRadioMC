"""
Tests the generic ``hardwareResponseIncorporator`` (amplifier and cable response from the detector description)
against the product of the amplifier and cable response.
"""
import numpy as np
import pytest

import NuRadioReco.framework.channel
import NuRadioReco.framework.event
import NuRadioReco.framework.station
import NuRadioReco.modules.hardwareResponseIncorporator
from NuRadioReco.detector import cable, detector, detector_base
from NuRadioReco.detector.ARIANNA import analog_components
from NuRadioReco.utilities import fft, units

STATION_ID = 1
SAMPLING_RATE = 2 * units.GHz
N_SAMPLES = 1024

# channel id: (amp type, cable type, cable length / m, cable delay / ns)
CHANNELS = {
    0: ("300", "LMR_400", 5., 19.8),
    1: ("300", "LMR_240", 20., 33.),
    2: ("200", "LMR_400", 200., 120.),
    3: ("100", "LMR_400", 5., 20.),
}
CHANNEL_NO_CABLE = 9
CHANNEL_AMP_MEASUREMENT = 10  # per-channel amp measurement, not supported
CHANNEL_LIMITED_AMP = 11  # custom amp (linear format) that is 0 outside 50-500 MHz
LIMITED_AMP = "test_limited_amp"


def make_detector():
    channel_template = {
        "station_id": STATION_ID,
        "adc_n_samples": N_SAMPLES, "adc_sampling_frequency": SAMPLING_RATE / units.GHz,
        "ant_type": "createLPDA_100MHz_InfFirn",
        "ant_orientation_phi": 0., "ant_orientation_theta": 0., "ant_rotation_phi": 90., "ant_rotation_theta": 90.,
        "ant_position_x": 0., "ant_position_y": 0., "ant_position_z": -1.,
        "amp_reference_measurement": None,
    }
    channels = {}
    for channel_id, (amp_type, cab_type, cab_length, cab_delay) in CHANNELS.items():
        channels[str(channel_id)] = {**channel_template, "channel_id": channel_id, "amp_type": amp_type,
                                     "cab_type": cab_type, "cab_length": cab_length, "cab_time_delay": cab_delay}
    channels[str(CHANNEL_NO_CABLE)] = {**channel_template, "channel_id": CHANNEL_NO_CABLE, "amp_type": "300"}
    cable_description = {"cab_type": "LMR_400", "cab_length": 5., "cab_time_delay": 20.}
    channels[str(CHANNEL_AMP_MEASUREMENT)] = {**channel_template, **cable_description, "channel_id": CHANNEL_AMP_MEASUREMENT,
                                              "amp_type": "300", "amp_reference_measurement": "300-03-00"}
    channels[str(CHANNEL_LIMITED_AMP)] = {**channel_template, **cable_description, "channel_id": CHANNEL_LIMITED_AMP,
                                          "amp_type": LIMITED_AMP}
    description = {
        "stations": {"1": {"station_id": STATION_ID, "pos_easting": 0., "pos_northing": 0., "pos_altitude": 0.,
                           "pos_site": "mooresbay", "reference_station": STATION_ID}},
        "channels": channels,
    }
    return detector.Detector(source="dictionary", dictionary=description)


def make_event(channel_ids, seed=1234):
    rng = np.random.default_rng(seed)
    event = NuRadioReco.framework.event.Event(1, 1)
    station = NuRadioReco.framework.station.Station(STATION_ID)
    for channel_id in channel_ids:
        channel = NuRadioReco.framework.channel.Channel(channel_id)
        channel.set_trace(rng.normal(0, 10 * units.microvolt, N_SAMPLES), SAMPLING_RATE)
        channel.set_trace_start_time(100 * units.ns)
        station.add_channel(channel)
    event.set_station(station)
    return event, station


def expected_response(frequencies, channel_id, kwargs):
    """ Amplifier times cable response, calculated without the detector and the module """
    amp_type, cab_type, cab_length, _ = CHANNELS[channel_id]
    amp_response = analog_components.get_amplifier_response(frequencies, amp_type)
    gain = np.abs(amp_response)
    if "min_gain_fraction" in kwargs:
        gain = np.maximum(gain, kwargs["min_gain_fraction"] * np.max(gain))
    if kwargs.get("mode") == "relative":
        gain = gain / np.max(gain)
    return gain * np.exp(1j * np.angle(amp_response)) * cable.get_cable_response(
        frequencies, cab_type, cab_length * units.m)


@pytest.mark.parametrize("sim_to_data", [True, False])
@pytest.mark.parametrize("kwargs", [{}, {"mode": "relative"}, {"min_gain_fraction": 0.01}])
def test_run(sim_to_data, kwargs):
    det = make_detector()
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    _, original = make_event(CHANNELS.keys())
    event, station = make_event(CHANNELS.keys())
    module.run(event, station, det, sim_to_data=sim_to_data, **kwargs)

    for channel_id, (_, _, _, cable_delay) in CHANNELS.items():
        channel = station.get_channel(channel_id)
        spectrum = original.get_channel(channel_id).get_frequency_spectrum()
        response = expected_response(channel.get_frequencies(), channel_id, kwargs)
        expected = spectrum * response if sim_to_data else spectrum / response
        expected[0] = 0
        expected = fft.freq2time(expected, SAMPLING_RATE)
        np.testing.assert_allclose(channel.get_trace(), expected, rtol=0, atol=1e-9 * np.max(np.abs(expected)))

        # the cable delay is only removed, adding it is the job of the efieldToVoltageConverter
        start_time = 100 * units.ns - (0 if sim_to_data else cable_delay * units.ns)
        assert channel.get_trace_start_time() == pytest.approx(start_time)


@pytest.mark.parametrize("channel_id", CHANNELS)
def test_get_filter(channel_id):
    frequencies = fft.freqs(N_SAMPLES, SAMPLING_RATE)
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    np.testing.assert_allclose(
        module.get_filter(frequencies, STATION_ID, channel_id, make_detector(), sim_to_data=True),
        expected_response(frequencies, channel_id, {}), rtol=1e-9, atol=0)


def test_cable_response():
    det = make_detector()
    frequencies = np.array([100, 500]) * units.MHz
    # LMR_400, 200 m: 8.2 dB at 100 MHz, 18.8 dB at 500 MHz (LMR-400 datasheet parametrisation)
    np.testing.assert_allclose(det.get_cable_response(STATION_ID, 2, frequencies), [0.389, 0.115], atol=1e-3)


def test_missing_cable_type_raises():
    det = make_detector()
    frequencies = fft.freqs(N_SAMPLES, SAMPLING_RATE)
    with pytest.raises(ValueError):
        det.get_cable_response(STATION_ID, CHANNEL_NO_CABLE, frequencies)

    event, station = make_event([CHANNEL_NO_CABLE])
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    with pytest.raises(ValueError):
        module.run(event, station, det, sim_to_data=True)


def test_amp_reference_measurement_raises():
    det = make_detector()
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    with pytest.raises(ValueError, match="amplifier measurement"):
        module.get_filter(fft.freqs(N_SAMPLES, SAMPLING_RATE), STATION_ID, CHANNEL_AMP_MEASUREMENT, det)
    event, station = make_event([CHANNEL_AMP_MEASUREMENT])
    with pytest.raises(ValueError, match="amplifier measurement"):
        module.run(event, station, det, sim_to_data=True)


def test_zero_response_gives_zero(tmp_path, monkeypatch):
    # linear-format custom amp, i.e. response 0 outside its frequency range
    np.savetxt(tmp_path / f"{LIMITED_AMP}.csv", [[50e6, 10., 0.], [500e6, 10., 0.]])
    load_custom_amp = detector_base._load_custom_amp
    monkeypatch.setattr(detector_base, "_load_custom_amp",
                        lambda amp_type: load_custom_amp(amp_type, directory=str(tmp_path)))
    det = make_detector()
    frequencies = fft.freqs(N_SAMPLES, SAMPLING_RATE)
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    with np.errstate(all="raise"):
        response_filter = module.get_filter(frequencies, STATION_ID, CHANNEL_LIMITED_AMP, det, sim_to_data=False)
        event, station = make_event([CHANNEL_LIMITED_AMP])
        module.run(event, station, det, sim_to_data=False)
    in_range = (frequencies >= 50 * units.MHz) & (frequencies <= 500 * units.MHz)
    assert np.all(response_filter[~in_range] == 0)
    assert np.all(np.isfinite(response_filter)) and np.all(response_filter[in_range] != 0)
    assert np.all(np.isfinite(station.get_channel(CHANNEL_LIMITED_AMP).get_trace()))


def test_mingainlin_alias():
    det = make_detector()
    frequencies = fft.freqs(N_SAMPLES, SAMPLING_RATE)
    module = NuRadioReco.modules.hardwareResponseIncorporator.hardwareResponseIncorporator()
    expected = module.get_filter(frequencies, STATION_ID, 0, det, min_gain_fraction=0.01)
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(module.get_filter(frequencies, STATION_ID, 0, det, mingainlin=0.01), expected)
    with pytest.raises(ValueError):
        module.get_filter(frequencies, STATION_ID, 0, det, min_gain_fraction=0.01, mingainlin=0.01)

    event, station = make_event([0])
    with pytest.warns(DeprecationWarning):
        module.run(event, station, det, mingainlin=0.01)
    assert module.get_min_gain_fraction() == 0.01
    with pytest.warns(DeprecationWarning):
        assert module.get_mingainlin() == 0.01
    with pytest.raises(ValueError):
        module.run(event, station, det, min_gain_fraction=0.01, mingainlin=0.01)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
