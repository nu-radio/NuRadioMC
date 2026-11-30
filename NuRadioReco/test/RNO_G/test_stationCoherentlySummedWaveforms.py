"""
Test of ``stationCoherentlySummedWaveforms`` on a synthetic station with known signal delays.

Channels 0-3 are summed, channels 20-23 are lag-only channels (weaker signals, larger delays).
Channel 2 has the strongest signal (the reference channel chosen with ``ref_ch_id="max_snr"``).
"""
import warnings

import numpy as np
import pytest

from NuRadioReco.framework.channel import Channel
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.parameters import channelParameters as chp
from NuRadioReco.framework.parameters import stationParametersRNOG as stpRNOG
from NuRadioReco.framework.station import Station
from NuRadioReco.modules.RNO_G.stationCoherentlySummedWaveforms import stationCoherentlySummedWaveforms
from NuRadioReco.utilities import units

SAMPLING_RATE = 3.2 * units.GHz
N_SAMPLES = 2048
# signal time (ns) and amplitude per channel
SIGNALS = {0: (300, 1.), 1: (310, 1.), 2: (295, 2.), 3: (320, 1.),
           20: (450, 0.7), 21: (200, 0.7), 22: (380, 0.7), 23: (250, 0.7)}
SUM_IDS = [0, 1, 2, 3]
LAG_IDS = [20, 21, 22, 23]
TOL = 1.5 / SAMPLING_RATE  # one sample plus rounding of the signal time


def make_event(seed=1, constant=None):
    """ constant: {channel id: value} of channels with a constant trace (no signal read out) """
    constant = constant or {}
    rng = np.random.default_rng(seed)
    times = np.arange(N_SAMPLES) / SAMPLING_RATE
    evt = Event(0, 0)
    station = Station(11)
    evt.set_station(station)
    for ch_id, (t0, amp) in SIGNALS.items():
        pulse = amp * np.exp(-0.5 * ((times - t0) / 2) ** 2) * np.sin(2 * np.pi * 0.25 * (times - t0))
        channel = Channel(ch_id)
        trace = pulse + rng.normal(0, 0.05, N_SAMPLES)
        if ch_id in constant:
            trace = np.full(N_SAMPLES, constant[ch_id], dtype=float)
        channel.set_trace(trace, SAMPLING_RATE)
        station.add_channel(channel)
    return evt, station


def run(begin_kwargs=None, run_kwargs=None, constant=None, station=None):
    if station is None:
        _, station = make_event(constant=constant)
    module = stationCoherentlySummedWaveforms()
    module.begin(**{"channel_ids": SUM_IDS, **(begin_kwargs or {})})
    module.run(Event(0, 0), station, None, use_envelope=False, **(run_kwargs or {}))
    keys = ["coherent_snr", "coherent_impulsivity", "coherent_entropy", "coherent_kurtosis",
            "coherent_time_lags", "coherent_correlations", "coherent_ref_channel_id", "coherent_root_power_ratio"]
    return {key: station.get_parameter(getattr(stpRNOG, key)) for key in keys}


def check_lags(result, ch_ids, ref=0):
    """ Stored lags are T_ref - T_i """
    lags = result["coherent_time_lags"]
    assert result["coherent_ref_channel_id"] == ref and lags[ref] == 0
    for ch_id in ch_ids:
        expected = SIGNALS[ref][0] - SIGNALS[ch_id][0]
        assert abs(lags[ch_id] - expected) <= TOL, f"channel {ch_id}: lag {lags[ch_id]} != {expected}"


def test_fixed_reference():
    result = run()
    assert result["coherent_ref_channel_id"] == 0
    assert set(result["coherent_time_lags"]) == set(SUM_IDS)
    check_lags(result, SUM_IDS)


def test_lag_channels_do_not_change_sum():
    reference = run()
    for template in ["sum", "ref_channel"]:
        result = run(dict(lag_channel_ids=LAG_IDS, lag_template=template))
        for key in ["coherent_snr", "coherent_impulsivity", "coherent_entropy", "coherent_kurtosis",
                    "coherent_root_power_ratio"]:
            assert result[key] == reference[key], key
        assert set(result["coherent_time_lags"]) == set(SUM_IDS + LAG_IDS)
        check_lags(result, SUM_IDS + LAG_IDS)


def test_crop_to_overlap():
    result = run(dict(lag_channel_ids=LAG_IDS, crop_to_overlap=True))
    check_lags(result, SUM_IDS + LAG_IDS)


def test_max_snr_reference():
    # Channel 2 has the highest SNR: the sum and the lags refer to it
    fixed = run(dict(lag_channel_ids=LAG_IDS))
    result = run(dict(lag_channel_ids=LAG_IDS), dict(ref_ch_id="max_snr"))
    assert 2 not in result["coherent_correlations"] and 0 in result["coherent_correlations"]
    check_lags(result, SUM_IDS + LAG_IDS, ref=2)
    for ch_id in SUM_IDS + LAG_IDS:
        expected = fixed["coherent_time_lags"][ch_id] - fixed["coherent_time_lags"][2]
        assert abs(result["coherent_time_lags"][ch_id] - expected) <= 1 / SAMPLING_RATE


def test_int_reference_channel():
    result = run(dict(lag_channel_ids=LAG_IDS), dict(ref_ch_id=2))
    check_lags(result, SUM_IDS + LAG_IDS, ref=2)


def test_constant_channels():
    # Lag-only channels 20 and 23 read 0, channel 21 a constant: NaN lag and correlation, the rest unchanged
    expected = run(dict(lag_channel_ids=LAG_IDS))
    for run_kwargs, ref in [({}, 0), (dict(ref_ch_id="max_snr"), 2)]:
        result = run(dict(lag_channel_ids=LAG_IDS), run_kwargs, constant={20: 0, 21: 255, 23: 0})
        for ch_id in [20, 21, 23]:
            assert np.isnan(result["coherent_time_lags"][ch_id]) and np.isnan(result["coherent_correlations"][ch_id])
        check_lags(result, SUM_IDS + [22], ref=ref)
        assert result["coherent_snr"] == run({}, run_kwargs)["coherent_snr"]
        if ref == 0:
            assert result["coherent_time_lags"][22] == pytest.approx(expected["coherent_time_lags"][22],
                                                                     abs=1 / SAMPLING_RATE)


def test_constant_summed_channel():
    # A summed channel without signal (constant trace) is an error, also if it would be the reference
    for begin_kwargs, run_kwargs, constant in [({}, {}, {3: 0}), ({}, {}, {0: 0}),
                                               ({}, dict(ref_ch_id="max_snr"), {0: 0}),
                                               (dict(crop_to_overlap=True), {}, {3: 0})]:
        with pytest.raises(ValueError):
            run(begin_kwargs, run_kwargs, constant=constant)


def test_max_snr_does_not_change_channel_snr():
    _, station = make_event()
    station.get_channel(1).set_parameter(chp.SNR, {"peak_amplitude": 1.})
    run({}, dict(ref_ch_id="max_snr"), station=station)
    assert station.get_channel(1).get_parameter(chp.SNR) == {"peak_amplitude": 1.}
    assert not any(ch.has_parameter(chp.SNR) for ch in station.iter_channels() if ch.get_id() != 1)


def test_single_summed_channel():
    # Lags of lag-only channels relative to a single summed channel: the sum is that channel
    reference = run(dict(channel_ids=[0]))
    for template in ["sum", "ref_channel"]:
        result = run(dict(channel_ids=[0], lag_channel_ids=LAG_IDS, lag_template=template))
        assert result["coherent_snr"] == reference["coherent_snr"]
        check_lags(result, LAG_IDS)


def test_root_power_ratio_windows():
    # The pulse is much shorter than the windows: averaging its power over a longer window lowers the ratio
    windows = [10 * units.ns, 25 * units.ns, 50 * units.ns]
    rpr = run(dict(root_power_ratio_windows=windows))["coherent_root_power_ratio"]
    assert list(rpr) == windows
    assert rpr[windows[0]] > rpr[windows[1]] > rpr[windows[2]] > 1
    assert list(run()["coherent_root_power_ratio"]) == [5 * units.ns, 10 * units.ns, 25 * units.ns]
    assert run()["coherent_root_power_ratio"][25 * units.ns] == rpr[25 * units.ns]


def test_lag_channel_in_sum_channels():
    with pytest.raises(ValueError):
        run(dict(lag_channel_ids=[3, 20]))


if __name__ == "__main__":
    warnings.simplefilter("always")
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print(f"{name}: ok")
