"""
Tests of the default ``n_index`` of correlationDirectionFitter on a synthetic event: four in-ice channels at Summit
receive a plane wave from zenith 50 deg, azimuth 30 deg, refracted at the surface (arrival times from
`ray_tracing.get_time_difference_plane_wave`). One channel is 5 m deeper than the others, so straight paths with a
single n give a biased direction.
"""
import numpy as np

from NuRadioMC.SignalProp import analyticraytracing
from NuRadioMC.utilities import medium, medium_base
from NuRadioReco.framework import channel, event, station
from NuRadioReco.framework.parameters import stationParameters as stnp
from NuRadioReco.modules.correlationDirectionFitter import correlationDirectionFitter
from NuRadioReco.utilities import units

POSITIONS = {0: np.array([3, 0, -1.]), 2: np.array([-3, 0, -6.]), 1: np.array([0, 3, -1.]), 3: np.array([0, -3, -1.])}
ZENITH, AZIMUTH = 50 * units.deg, 30 * units.deg


class Detector:
    """Minimal detector: channel positions and the site."""

    def __init__(self, site):
        self.site = site

    def get_relative_position(self, station_id, channel_id):
        return POSITIONS[channel_id]

    def get_antenna_type(self, station_id, channel_id):
        return "bicone"

    def get_site(self, station_id):
        return self.site


def make_event():
    tracer = analyticraytracing.ray_tracing(medium.greenland_3exp_timing_2025())
    sampling_rate = 10 * units.GHz
    times = np.arange(2048) / sampling_rate
    evt = event.Event(1, 1)
    stn = station.Station(1)
    for channel_id, pos in POSITIONS.items():
        tracer.set_start_and_end_point(pos, POSITIONS[0], autoswap=False)
        dt = tracer.get_time_difference_plane_wave(ZENITH, AZIMUTH)  # t(channel) - t(channel 0)
        ch = channel.Channel(channel_id)
        ch.set_trace(np.exp(-0.5 * ((times - 100 * units.ns - dt) / (1 * units.ns)) ** 2), sampling_rate)
        ch.set_trace_start_time(0)
        stn.add_channel(ch)
    evt.set_station(stn)
    return evt, stn


def fit(evt, stn, det, ice_model=None, **kwargs):
    fitter = correlationDirectionFitter()
    fitter.begin(ice_model=ice_model)
    fitter.run(evt, stn, det, channel_pairs=((0, 2), (1, 3)), **kwargs)
    return fitter, stn[stnp.zenith], stn[stnp.azimuth]


def test_refracted_plane_wave():
    evt, stn = make_event()
    det = Detector("summit")
    fitter, zenith, azimuth = fit(evt, stn, det)
    assert abs(zenith - ZENITH) < 0.5 * units.deg and abs(azimuth - AZIMUTH) < 0.5 * units.deg, \
        (zenith / units.deg, azimuth / units.deg)
    # straight paths with the air value are biased by the 5 m depth offset
    _, zenith_straight, _ = fit(evt, stn, det, n_index=medium.get_station_n_air(det, 1))
    assert abs(zenith_straight - ZENITH) > 1 * units.deg, zenith_straight / units.deg
    # the tracers are built once per station and channel pairs
    fitter.run(evt, stn, det, channel_pairs=((0, 2), (1, 3)))
    assert len(fitter._correlationDirectionFitter__plane_wave_cache) == 1


def test_fallback_to_straight_air():
    evt, stn = make_event()
    # site without a default ice model: no error, straight paths with the site air value
    det = Detector("simulation")
    _, zenith, azimuth = fit(evt, stn, det)
    _, zenith_ref, azimuth_ref = fit(evt, stn, det, n_index=medium.get_station_n_air(det, 1))
    assert (zenith, azimuth) == (zenith_ref, azimuth_ref)

    # multilayer model without an air layer: straight paths with the station's air value for that model
    no_air = medium_base.IceModelExpLayers([
        {"z_min": -3000., "z_max": 0., "n_ice": 1.78, "delta_n": 0.45, "z_0": 40., "region": "ice",
         "region_name": "Ice"}])
    det = Detector("summit")
    _, zenith, azimuth = fit(evt, stn, det, ice_model=no_air)
    _, zenith_ref, azimuth_ref = fit(evt, stn, det, n_index=medium.get_station_n_air(det, 1, no_air))
    assert (zenith, azimuth) == (zenith_ref, azimuth_ref)


if __name__ == "__main__":
    test_refracted_plane_wave()
    test_fallback_to_straight_air()
    print("OK")
