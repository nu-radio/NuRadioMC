"""
Test the export of RNO-G detector descriptions, read from a file, a dictionary or a stand-in for the database.
"""
import copy
import datetime
import os
import sys

import numpy as np
import pytest
from test_rnog_detector_mod import CHANNEL_ID, DETECTOR_TIME, NOMINAL_DELAY, STATION_ID, _make_detector_dict

from NuRadioReco.detector.RNO_G import rnog_detector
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


def test_export_with_decommissioned_station(description, tmp_path):
    # the description of the first station is not valid at the detector time
    other_station = STATION_ID + 1
    description["data"] = {
        other_station: copy.deepcopy(description["data"][STATION_ID]), STATION_ID: description["data"][STATION_ID]}
    description["periods"][other_station] = {"modification_timestamps": ["2021-01-01T00:00:00", "2022-01-01T00:00:00"]}

    detector = Detector(detector_file=description)
    detector.update(DETECTOR_TIME)
    exported = _export_and_read(detector, tmp_path)
    assert exported.get_station_ids() == [STATION_ID]


class _Database:
    """ Stand-in for the RNO-G database: ``STATION_ID`` and a second station, decommissioned in June 2023 """
    commissioned = datetime.datetime(2023, 1, 1)
    decommissioned = {STATION_ID: datetime.datetime(2024, 1, 1), STATION_ID + 1: datetime.datetime(2023, 6, 1)}

    def __init__(self, **kwargs):
        self.detector_time = None

    def set_detector_time(self, time):
        self.detector_time = time

    def query_modification_timestamps_per_station(self):
        return {station_id: {
            "modification_timestamps": [self.commissioned, end], "station_commission_timestamps": [self.commissioned],
            "station_decommission_timestamps": [end]} for station_id, end in self.decommissioned.items()}

    def get_general_station_information(self, station_id):
        if not self.commissioned < self.detector_time < self.decommissioned[station_id]:
            return {}
        return {station_id: _make_detector_dict()["data"][STATION_ID]}

    def get_complete_station_information(self, station_id, measurement_signal_chain=None):
        return self.get_general_station_information(station_id)


@pytest.mark.parametrize("query_all", [False, True])
def test_export_from_database_with_decommissioned_station(monkeypatch, tmp_path, query_all):
    monkeypatch.setattr(rnog_detector, "Database", _Database)
    detector = Detector(always_query_entire_description=query_all)
    detector.update(datetime.datetime(2023, 3, 1))
    assert detector.get_station_ids() == [STATION_ID, STATION_ID + 1]

    detector.update(DETECTOR_TIME)
    exported = _export_and_read(detector, tmp_path)
    assert exported.get_station_ids() == [STATION_ID]
    np.testing.assert_allclose(exported.get_time_delay(STATION_ID, CHANNEL_ID), NOMINAL_DELAY)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
