"""
Test the event selection and `get_waveforms` of `readRNOGData` with a mocked mattak dataset (no data needed).
"""
import importlib
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np

# The reader imports mattak, whose dataset class is mocked here: use a stand-in if mattak is not installed
try:
    import mattak.Dataset  # noqa: F401
except ImportError:
    sys.modules["mattak"] = mock.MagicMock()
    sys.modules["mattak.Dataset"] = sys.modules["mattak"].Dataset

reader_module = importlib.import_module("NuRadioReco.modules.io.RNO_G.readRNOGDataMattak")

TRIGGER_TYPES = ["FORCE", "LT", "RADIANT0", "LT", "RADIANT1", "FORCE"]
N_CHANNELS = 3
N_SAMPLES = 2048
BLOCK_SIZE = 128


class MockDataset:
    """ Stand-in for `mattak.Dataset.Dataset`: one event per entry of `TRIGGER_TYPES` (noise with block offsets) """
    backend = "mock"
    run = 1
    station = 11

    def __init__(self, *args, **kwargs):
        pass

    def N(self):
        return len(TRIGGER_TYPES)

    def setEntries(self, entries):
        pass

    def eventInfo(self):
        return [SimpleNamespace(
            station=self.station, run=self.run, eventNumber=i, triggerType=trigger_type, triggerTime=1.7e9 + i,
            readoutTime=1.7e9 + i, sampleRate=3.2, readoutDelay=np.zeros(N_CHANNELS))
            for i, trigger_type in enumerate(TRIGGER_TYPES)]

    def iterate(self, calibrated=False, selectors=None, max_entries_in_mem=256):
        rng = np.random.default_rng(1234)
        for event_info in self.eventInfo():
            offsets = rng.uniform(-50, 50, (N_CHANNELS, N_SAMPLES // BLOCK_SIZE))
            waveforms = rng.normal(0, 10, (N_CHANNELS, N_SAMPLES)) + np.repeat(offsets, BLOCK_SIZE, axis=-1)
            if selectors(event_info):
                yield event_info, waveforms


mock_mattak = mock.patch.object(reader_module.mattak.Dataset, "Dataset", MockDataset)


def get_reader(**kwargs):
    reader = reader_module.readRNOGData()
    with tempfile.NamedTemporaryFile(suffix=".root") as data_file:  # begin() only checks that the file exists
        reader.begin(data_file.name, **kwargs)
    return reader


def get_selected_triggers(**kwargs):
    """ Trigger types of the events which pass the selection of a new reader """
    return [info["triggerType"] for info in get_reader(**kwargs).get_events_information(["triggerType"]).values()]


@mock_mattak
def test_selection_is_not_shared_between_readers():
    assert get_selected_triggers() == TRIGGER_TYPES
    assert get_selected_triggers(select_triggers="FORCE") == ["FORCE", "FORCE"]
    assert get_selected_triggers() == TRIGGER_TYPES, "a new reader applies the trigger selection of another reader"


@mock_mattak
def test_user_selectors_are_not_changed():
    selectors = [lambda event_info: event_info.eventNumber > 0]
    assert get_selected_triggers(selectors=selectors, select_triggers="FORCE") == ["FORCE"]
    assert len(selectors) == 1, "begin() changed the list of selectors passed by the user"
    assert get_selected_triggers(selectors=selectors) == TRIGGER_TYPES[1:]


@mock_mattak
def test_select_several_triggers():
    # An event has one trigger type: it is selected if that is any of the given names. A new list of selectors for each
    # reader keeps this independent of the selections of other readers.
    assert get_selected_triggers(select_triggers=["FORCE", "LT"], selectors=[]) == ["FORCE", "LT", "LT", "FORCE"]
    assert get_selected_triggers(select_triggers=["LT"], selectors=[]) == ["LT", "LT"]
    assert get_selected_triggers(select_triggers="LT", selectors=[]) == ["LT", "LT"]
    assert get_selected_triggers(select_triggers=[], selectors=[]) == TRIGGER_TYPES

    # Selectors are still applied in addition
    assert get_selected_triggers(
        select_triggers=["FORCE", "LT"], selectors=[lambda event_info: event_info.eventNumber > 1]) == ["LT", "FORCE"]


@mock_mattak
def test_get_waveforms_median():
    # The same traces as in the events of run(), with the block offsets removed
    expected = np.array([[channel.get_trace() for channel in event.get_station().iter_channels()]
                         for event in get_reader(apply_baseline_correction="median").run()])

    for waveforms in [
            get_reader(apply_baseline_correction="median").get_waveforms(),
            get_reader(apply_baseline_correction="none").get_waveforms(apply_baseline_correction="median")]:
        assert waveforms.shape == (len(TRIGGER_TYPES), N_CHANNELS, N_SAMPLES), waveforms.shape
        np.testing.assert_allclose(waveforms, expected, rtol=0, atol=1e-12)

    blocks = expected.reshape(len(TRIGGER_TYPES), N_CHANNELS, -1, BLOCK_SIZE)
    np.testing.assert_allclose(np.median(blocks, axis=-1), 0, atol=1e-12)


@mock_mattak
def test_get_waveforms_baseline_correction_argument():
    # The argument replaces the baseline correction set in begin()
    expected = {mode: get_reader(apply_baseline_correction=mode).get_waveforms()
                for mode in ["none", "median", "approximate", "fit"]}
    assert not np.allclose(expected["approximate"], expected["fit"], rtol=0, atol=1e-3)

    for begin_mode in expected:
        for mode in expected:
            waveforms = get_reader(apply_baseline_correction=begin_mode).get_waveforms(apply_baseline_correction=mode)
            np.testing.assert_array_equal(waveforms, expected[mode], err_msg=f"begin: {begin_mode}, argument: {mode}")


if __name__ == "__main__":
    test_selection_is_not_shared_between_readers()
    test_user_selectors_are_not_changed()
    test_select_several_triggers()
    test_get_waveforms_median()
    test_get_waveforms_baseline_correction_argument()
    print("OK")
