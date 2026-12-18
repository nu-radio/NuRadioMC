"""
Test that ``get_array_of_channels`` of ``voltageToEfieldConverter`` raises for requested channels the station
does not have, instead of returning voltages that are misaligned with the antenna factors.
"""
import numpy as np
from astropy.time import Time

from NuRadioReco.detector import antennapattern, detector
from NuRadioReco.framework import channel, station
from NuRadioReco.modules.voltageToEfieldConverter import get_array_of_channels
from NuRadioReco.utilities import units


def test_missing_channel_raises():
    det = detector.Detector(json_filename="NuRadioReco/examples/example_data/dummy_detector.json")
    det.update(Time("2020-01-01"))

    stn = station.Station(101)
    stn.set_is_cosmic_ray()
    ch = channel.Channel(0)
    ch.set_trace(np.random.default_rng(0).normal(size=256), 1 * units.GHz)
    stn.add_channel(ch)

    try:
        get_array_of_channels(
            stn, [1, 0], det, 60 * units.deg, 0, antennapattern.AntennaPatternProvider(),
            efield_position=np.zeros(3))
    except ValueError as e:
        assert "[1]" in str(e), str(e)
    else:
        raise AssertionError("get_array_of_channels did not raise for the missing channel 1")


if __name__ == "__main__":
    test_missing_channel_raises()
    print("OK")
