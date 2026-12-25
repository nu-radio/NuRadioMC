"""
Test the export of RNO-G detector descriptions that were read from a file or a dictionary (no database needed).
"""
import copy
import os
import sys

import numpy as np
import pytest
from test_rnog_detector_mod import CHANNEL_ID, DETECTOR_TIME, NOMINAL_DELAY, STATION_ID, _make_detector_dict

from NuRadioReco.detector.RNO_G.rnog_detector import Detector

AMPLIFIER = {
    "collection": "iglu_boards", "name": "amplifier", "weight": 1, "time_delay": 3., "y-axis_units": ["mag", "rad"]}
RESPONSE = {"frequencies": np.linspace(0, 1, 101).tolist(), "mag": [2.] * 101, "phase": [0.] * 101}


@pytest.fixture
def description():
    """ Station with a time delay and an amplifier in the signal chain, which is also used as trigger chain """
    description = _make_detector_dict()
    signal_chain = description["data"][STATION_ID]["channels"][CHANNEL_ID]["signal_chain"]
    signal_chain["response_chain"].append(
        dict(AMPLIFIER, **RESPONSE))
    signal_chain["trigger_response_chain"] = copy.deepcopy(signal_chain["response_chain"])
    return description


def _export_and_read(detector, path, **kwargs):
    filename = os.path.join(path, "detector.json.xz")
    detector.export(filename, **kwargs)
    exported = Detector(detector_file=filename)
    exported.update(DETECTOR_TIME)
    return exported


def test_export_of_imported_description(description, tmp_path):
    detector = Detector(detector_file=copy.deepcopy(description))
    detector.update(DETECTOR_TIME)
    exported = _export_and_read(detector, tmp_path)

    assert exported.get_station_ids() == [STATION_ID]
    expected = description["data"][STATION_ID]["channels"][CHANNEL_ID]["signal_chain"]
    signal_chain = exported.get_channel_signal_chain(STATION_ID, CHANNEL_ID)
    for chain in ["response_chain", "trigger_response_chain"]:
        assert signal_chain[chain] == expected[chain]
    np.testing.assert_allclose(exported.get_time_delay(STATION_ID, CHANNEL_ID), NOMINAL_DELAY + 3.)


def test_export_without_response_data(description, tmp_path):
    detector = Detector(detector_file=description)
    detector.update(DETECTOR_TIME)
    exported = _export_and_read(detector, tmp_path, drop_response_data=True)

    for chain in ["response_chain", "trigger_response_chain"]:
        delay, amplifier = exported.get_channel_signal_chain(STATION_ID, CHANNEL_ID)[chain]
        assert delay["time_delay"] == NOMINAL_DELAY
        assert amplifier == AMPLIFIER

        # the exported detector keeps its response data
        amplifier = detector.get_channel_signal_chain(STATION_ID, CHANNEL_ID)[chain][1]
        for key, value in RESPONSE.items():
            np.testing.assert_array_equal(amplifier[key], value)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
