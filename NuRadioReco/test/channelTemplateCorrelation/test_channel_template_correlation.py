"""
Tests the correlations with a neutrino template that channelTemplateCorrelation stores per channel and per station,
in particular the average over parallel channels, and the resampling of the template to the sampling rate of the channel.
"""
import datetime
import os
import pickle
import tempfile

import numpy as np

from NuRadioReco.detector import detector
from NuRadioReco.framework.channel import Channel
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.parameters import channelParameters as chp
from NuRadioReco.framework.parameters import stationParameters as stnp
from NuRadioReco.framework.station import Station
from NuRadioReco.modules.channelTemplateCorrelation import channelTemplateCorrelation
from NuRadioReco.utilities import units

STATION_ID = 1
SAMPLING_RATE = 1 * units.GHz
N_SAMPLES = 256
# azimuth of the antenna rotation: channels 0 and 2 are parallel, and so are channels 1 and 3; channel 4 has no partner
ROTATIONS = [0., 90., 180., 270., 45.]
# correlation of each channel with the template (the sign is the polarity)
CORRELATIONS = [0.9, -0.8, 0.5, 0.7, 0.95]


def _make_detector(n_channels):
    commissioned = {
        "commission_time": datetime.datetime(2017, 11, 1), "decommission_time": datetime.datetime(2038, 1, 1)}
    channels = {
        str(i): dict(
            commissioned, station_id=STATION_ID, channel_id=i, ant_type="createLPDA_100MHz",
            ant_position_x=0, ant_position_y=0, ant_position_z=-1,
            ant_orientation_theta=180., ant_orientation_phi=0., ant_rotation_theta=90., ant_rotation_phi=rotation,
            adc_n_samples=N_SAMPLES, adc_sampling_frequency=SAMPLING_RATE / units.GHz)
        for i, rotation in enumerate(ROTATIONS[:n_channels])}
    stations = {"1": dict(
        commissioned, station_id=STATION_ID, pos_easting=0, pos_northing=0, pos_altitude=0, pos_site="southpole")}
    det = detector.Detector(
        source="dictionary", json_filename=None, dictionary={"channels": channels, "stations": stations},
        antenna_by_depth=False)
    det.update(datetime.datetime(2018, 10, 1))
    return det


def _make_event(n_channels):
    """
    Returns the template and an event whose channels have the correlations `CORRELATIONS` with it.

    Each trace is the sum of the template and a pulse at a different time (no overlap), so its normalized
    correlation with the template is the relative amplitude of the template.
    """
    times = np.arange(N_SAMPLES) / SAMPLING_RATE
    template = np.exp(-0.5 * ((times - 60 * units.ns) / (3 * units.ns)) ** 2) * np.sin(times * 2 * np.pi * 0.15 * units.GHz)
    template /= np.sqrt(np.sum(template ** 2))
    other = np.zeros(N_SAMPLES)
    other[200:240:2] = 1 / np.sqrt(20)  # 20 separate samples: small correlation with the template

    station = Station(STATION_ID)
    for i, corr in enumerate(CORRELATIONS[:n_channels]):
        channel = Channel(i)
        channel.set_trace((corr * template + np.sqrt(1 - corr ** 2) * other) * units.mV, SAMPLING_RATE)
        station.add_channel(channel)
    evt = Event(1, 1)
    evt.set_station(station)
    return template, evt, station


def _make_module(template, directory):
    # templates[zenith][azimuth][viewing angle][channel id], the module uses this reference direction
    templates = {np.deg2rad(140): {np.deg2rad(45): {0.0: {0: template}}}}
    with open(os.path.join(directory, f"templates_nu_station_{STATION_ID}.pickle"), "wb") as f:
        pickle.dump(templates, f)
    return channelTemplateCorrelation(directory)


def _check_parallel_channels(n_channels, groups):
    det = _make_detector(n_channels)
    parallel_channels = det.get_parallel_channels(STATION_ID)
    assert sorted(sorted(int(i) for i in group) for group in parallel_channels) == groups

    template, evt, station = _make_event(n_channels)
    corr = np.abs(CORRELATIONS[:n_channels])
    with tempfile.TemporaryDirectory() as tmpdir:
        module = _make_module(template, tmpdir)
        for channels_to_use, expected in [
                ([0, 1, 2, 3], max(corr[[0, 2]].mean(), corr[[1, 3]].mean())),
                ([1, 2], max(corr[1], corr[2])),  # only one channel of each pair is used
                ([0, 2], corr[[0, 2]].mean())]:
            module.run(evt, station, det, channels_to_use=channels_to_use)

            for i in range(n_channels):
                np.testing.assert_allclose(
                    station.get_channel(i)[chp.nu_xcorrelations]['nu_ref_xcorr'], CORRELATIONS[i], atol=1e-6)
            result = station[stnp.nu_xcorrelations]
            np.testing.assert_allclose(result['nu_max_xcorr'], corr.max(), atol=1e-6)
            np.testing.assert_allclose(result['nu_max_xcorr_nuchannels'], corr[channels_to_use].max(), atol=1e-6)
            np.testing.assert_allclose(result['nu_avg_xcorr_nuchannels'], corr[channels_to_use].mean(), atol=1e-6)
            np.testing.assert_allclose(result['nu_avg_xcorr_parallel_nuchannels'], expected, atol=1e-6)


def test_parallel_channels():
    _check_parallel_channels(4, [[0, 2], [1, 3]])


def test_parallel_channels_of_different_number():
    _check_parallel_channels(5, [[0, 2], [1, 3], [4]])


def test_template_resampling():
    """ Channels sampled with half the sampling rate of the detector description (and of the template). """
    det = _make_detector(4)
    template, _, _ = _make_event(4)
    station = Station(STATION_ID)
    for i in range(4):
        channel = Channel(i)
        channel.set_trace(template[::2] * units.mV, SAMPLING_RATE / 2)
        station.add_channel(channel)
    evt = Event(1, 1)
    evt.set_station(station)
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_module(template, tmpdir).run(evt, station, det)
    # not exactly 1: the template has some power above the new Nyquist frequency
    np.testing.assert_allclose(station[stnp.nu_xcorrelations]['nu_max_xcorr'], 1, atol=0.01)


if __name__ == "__main__":
    test_parallel_channels()
    test_parallel_channels_of_different_number()
    test_template_resampling()
    print("channelTemplateCorrelation tests passed.")
