"""
Test that all functions of `readRNOGData` that return events read calibrated waveforms if ``read_calibrated_data=True``:
`get_event` and `get_event_by_index` returned ADC counts as volts (issue #1110). Also test the error for runs without a
calibration file. Uses a stand-in for mattak (no data needed).
"""
import importlib
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np

from NuRadioReco.utilities import units

# The reader imports mattak, whose dataset class is replaced here: use a stand-in if mattak is not installed
try:
    import mattak.Dataset  # noqa: F401
except ImportError:
    sys.modules["mattak"] = mock.MagicMock()
    sys.modules["mattak.Dataset"] = sys.modules["mattak"].Dataset

reader_module = importlib.import_module("NuRadioReco.modules.io.RNO_G.readRNOGDataMattak")

RUN = 5
RUN_WITHOUT_CALIBRATION = 6
EVENT_IDS = [3, 8]
N_CHANNELS = 2
ADC_COUNTS = np.array([100, 200])  # per event
VOLTAGES = np.array([0.07, 0.15])  # per event, differs from the nominal conversion of the ADC counts


class MockDataset:
    """
    Stand-in for `mattak.Dataset.Dataset` with constant waveforms, calibrated only on request (as in mattak).

    Without a calibration file, `iterate` yields no calibrated events, as in the PyROOT backend of mattak.
    """
    backend = "mock"
    run = RUN
    station = 11

    def __init__(self, *args, data_path, **kwargs):
        self.entries = 0
        self.has_calib = "no_calibration" not in data_path
        if not self.has_calib:
            self.run = RUN_WITHOUT_CALIBRATION

    def N(self):
        return len(EVENT_IDS)

    def setEntries(self, entries):
        self.entries = entries

    def _event_info(self, i):
        return SimpleNamespace(
            station=self.station, run=self.run, eventNumber=EVENT_IDS[i], triggerType="LT", triggerTime=1.7e9 + i,
            readoutTime=1.7e9 + i, sampleRate=3.2, readoutDelay=np.zeros(N_CHANNELS))

    def _waveforms(self, i, calibrated):
        return np.full((N_CHANNELS, 2048), VOLTAGES[i] if calibrated else ADC_COUNTS[i])

    def eventInfo(self):
        if isinstance(self.entries, tuple):
            return [self._event_info(i) for i in range(*self.entries)]
        return self._event_info(self.entries)

    def wfs(self, calibrated=False):
        return self._waveforms(self.entries, calibrated)

    def iterate(self, calibrated=False, selectors=None, max_entries_in_mem=256):
        if calibrated and not self.has_calib:
            return
        for i in range(self.N()):
            if selectors(self._event_info(i)):
                yield self._event_info(i), self._waveforms(i, calibrated)


def _check_events(expected, **kwargs):
    """ Compare the traces of the events from all reading functions with ``expected`` (one value per event) """
    with mock.patch.object(reader_module.mattak.Dataset, "Dataset", MockDataset):
        reader = reader_module.readRNOGData()
        with tempfile.NamedTemporaryFile(suffix=".root") as data_file:  # begin() only checks that the file exists
            reader.begin(data_file.name, apply_baseline_correction="none", **kwargs)

        events = {
            "run": list(reader.run()),
            "get_event_by_index": [reader.get_event_by_index(i) for i in range(len(EVENT_IDS))],
            "get_event": [reader.get_event(RUN, event_id) for event_id in EVENT_IDS]}

    for function, events_of_function in events.items():
        assert [event.get_id() for event in events_of_function] == EVENT_IDS, function
        for event, value in zip(events_of_function, expected):
            for channel in event.get_station().iter_channels():
                np.testing.assert_allclose(channel.get_trace(), value, err_msg=function)


def test_calibrated_data():
    _check_events(VOLTAGES * units.V, read_calibrated_data=True)


def test_uncalibrated_data():
    _check_events(ADC_COUNTS * 2.5 * units.V / 4095)
    _check_events(ADC_COUNTS, convert_to_voltage=False)


def test_missing_calibration_file():
    """ The PyROOT backend of mattak skips all events of a run without a calibration file: the reader has to raise """
    with mock.patch.object(reader_module.mattak.Dataset, "Dataset", MockDataset), \
            tempfile.NamedTemporaryFile(suffix=".root") as with_file, \
            tempfile.NamedTemporaryFile(suffix="_no_calibration.root") as without_file:

        paths = [with_file.name, without_file.name]
        reader = reader_module.readRNOGData()
        try:
            reader.begin(paths, read_calibrated_data=True, apply_baseline_correction="none")
        except ValueError as error:
            message = str(error)
        else:
            raise AssertionError("No error for a run without a calibration file")

        assert "read_calibrated_data=False" in message
        assert f"station 11 run {RUN_WITHOUT_CALIBRATION}" in message
        assert f"run {RUN}" not in message

        # raw waveforms need no calibration file
        reader.begin(paths, read_calibrated_data=False, apply_baseline_correction="none")
        assert [event.get_run_number() for event in reader.run()] == [RUN] * 2 + [RUN_WITHOUT_CALIBRATION] * 2


if __name__ == "__main__":
    test_calibrated_data()
    test_uncalibrated_data()
    test_missing_calibration_file()
