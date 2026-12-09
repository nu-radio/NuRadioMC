"""
Test of ``channelFeatureExtractor`` on a synthetic station: a pulse in channel 0, noise only in channels 1-3,
a constant trace (not read out) in channel 4.
"""
import logging
import warnings

import numpy as np

from NuRadioReco.framework.channel import Channel
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.parameters import channelParameters as chp
from NuRadioReco.framework.station import Station
from NuRadioReco.modules.RNO_G.channelFeatureExtractor import channelFeatureExtractor
from NuRadioReco.utilities import trace_utilities, units

SAMPLING_RATE = 3.2 * units.GHz
N_SAMPLES = 2048
NOISE = 0.05
AMPLITUDE = 1.
WINDOWS = [5 * units.ns, 10 * units.ns]


def make_station(seed=1):
    rng = np.random.default_rng(seed)
    times = np.arange(N_SAMPLES) / SAMPLING_RATE
    station = Station(11)
    for ch_id in range(5):
        trace = rng.normal(0, NOISE, N_SAMPLES)
        if ch_id == 0:
            trace += AMPLITUDE * np.exp(-0.5 * ((times - 300) / 2) ** 2) * np.sin(2 * np.pi * 0.25 * (times - 300))
        elif ch_id == 4:
            trace = np.zeros(N_SAMPLES)

        channel = Channel(ch_id)
        channel.set_trace(trace, SAMPLING_RATE)
        station.add_channel(channel)

    return station


def run(begin_kwargs=None, run_kwargs=None, station=None):
    station = station or make_station()
    module = channelFeatureExtractor()
    module.begin(**(begin_kwargs or {}))
    module.run(Event(0, 0), station, None, **(run_kwargs or {}))
    return station


def test_features():
    station = run()
    signal, noise = station.get_channel(0), [station.get_channel(i) for i in [1, 2, 3]]

    # The split noise RMS ignores the segment with the pulse; p2p of the pulse is about 2 * AMPLITUDE
    assert abs(signal[chp.noise_rms] / NOISE - 1) < 0.1
    snr = signal[chp.SNR]['peak_2_peak_amplitude_split_noise_rms']
    assert abs(snr / (AMPLITUDE / NOISE) - 1) < 0.15
    for channel in noise:
        assert channel[chp.SNR]['peak_2_peak_amplitude_split_noise_rms'] < 5

    assert signal[chp.impulsivity] > 0.5
    assert abs(signal[chp.signal_time] - 300) < 1  # pulse centre (trace starts at 0)
    assert all(abs(channel[chp.impulsivity]) < 0.3 for channel in noise)

    rpr = signal[chp.root_power_ratio]
    assert list(rpr) == WINDOWS
    assert rpr[WINDOWS[0]] > rpr[WINDOWS[1]] > 5
    for channel in noise:
        assert all(value < 3 for value in channel[chp.root_power_ratio].values())


def test_constant_channel():
    channel = run().get_channel(4)
    assert np.isnan(channel[chp.SNR]['peak_2_peak_amplitude_split_noise_rms'])
    assert np.isnan(channel[chp.impulsivity])
    assert np.isnan(channel[chp.signal_time])
    assert all(np.isnan(value) for value in channel[chp.root_power_ratio].values())


def test_non_finite_trace():
    # A NaN sample: all features NaN (also the signal time, which argmax would put at the NaN)
    station = make_station()
    trace = station.get_channel(0).get_trace()
    trace[100] = np.nan
    station.get_channel(0).set_trace(trace, SAMPLING_RATE)
    channel = run(station=station).get_channel(0)
    assert np.isnan(channel[chp.SNR]['peak_2_peak_amplitude_split_noise_rms'])
    assert np.isnan(channel[chp.impulsivity]) and np.isnan(channel[chp.signal_time])
    assert all(np.isnan(value) for value in channel[chp.root_power_ratio].values())


def test_zero_noise_rms():
    # Noiseless trace: a pulse in the first quarter, zeros elsewhere
    station = Station(11)
    channel = Channel(0)
    times = np.arange(N_SAMPLES) / SAMPLING_RATE
    channel.set_trace(np.exp(-0.5 * ((times - 50) / 2) ** 2) * np.sin(2 * np.pi * 0.25 * (times - 50)), SAMPLING_RATE)
    station.add_channel(channel)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no divide by zero or invalid sqrt RuntimeWarning
        run(station=station)

    assert channel[chp.noise_rms] == 0
    assert np.isinf(channel[chp.SNR]['peak_2_peak_amplitude_split_noise_rms'])
    assert all(np.isinf(value) for value in channel[chp.root_power_ratio].values())
    assert channel[chp.impulsivity] > 0.5


def test_channel_selection():
    station = run(dict(channel_ids=[0, 1]))
    assert [ch.has_parameter(chp.impulsivity) for ch in station.iter_channels()] == [True, True, False, False, False]

    # channel_ids of run overrides that of begin
    station = run(dict(channel_ids=[0, 1]), dict(channel_ids=[2]))
    assert [ch.has_parameter(chp.impulsivity) for ch in station.iter_channels()] == [False, False, True, False, False]


def test_windows():
    station = run(dict(root_power_ratio_windows=[25 * units.ns]))
    assert list(station.get_channel(0)[chp.root_power_ratio]) == [25 * units.ns]


def test_existing_snr_is_overwritten():
    class Records(logging.Handler):
        def __init__(self):
            super().__init__()
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    station = make_station()
    station.get_channel(0).set_parameter(chp.SNR, {"peak_amplitude": 1.})
    records = Records()
    logger = logging.getLogger("NuRadioReco.RNO_G.channelFeatureExtractor")
    logger.addHandler(records)
    try:
        run(station=station)
    finally:
        logger.removeHandler(records)

    assert set(station.get_channel(0)[chp.SNR]) == {"peak_2_peak_amplitude_split_noise_rms"}
    assert [m for m in records.messages if "SNR" in m] == [
        "Channel 0 already has an SNR parameter: it is overwritten (logged once per channel)."]



def test_batch_matches_single_traces():
    # Channel 5 has another length: a group of its own. Batched values equal those of the 1D helpers
    station = make_station()
    channel = Channel(5)
    channel.set_trace(np.random.default_rng(2).normal(0, NOISE, 1000), SAMPLING_RATE)
    station.add_channel(channel)
    run(station=station)

    for ch_id in [0, 1, 2, 3, 5]:
        channel = station.get_channel(ch_id)
        trace = channel.get_trace()
        rms = trace_utilities.get_split_trace_noise_RMS(trace, segments=4, lowest=2)
        times = np.arange(len(trace)) / SAMPLING_RATE
        window = int(round(6 * units.ns * SAMPLING_RATE))

        assert np.isclose(channel[chp.noise_rms], rms)
        assert np.isclose(channel[chp.SNR]['peak_2_peak_amplitude_split_noise_rms'],
                          trace_utilities.get_signal_to_noise_ratio(trace, rms, window_size=window))
        assert np.isclose(channel[chp.impulsivity], trace_utilities.get_impulsivity(trace))
        assert channel[chp.signal_time] == channel.get_times()[np.argmax(trace_utilities.get_hilbert_envelope(trace))]
        for rpr_window, value in channel[chp.root_power_ratio].items():
            assert np.isclose(value, trace_utilities.get_root_power_ratio(trace, times, rms, window=rpr_window))


if __name__ == "__main__":
    warnings.simplefilter("always")
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print(f"{name}: ok")
