"""
Test which noise events `noiseImporter` (RNO-G) adds to the simulated events, with a mocked data reader.

By default (``match_station_id=False``) every selected noise event can be drawn. The noise trace of the mocked
event with index i is i everywhere, so the simulated (zero) trace tells which event was added.
"""
import importlib
import os
import sys
import tempfile
from unittest import mock

import numpy as np

from NuRadioReco.framework.channel import Channel
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.station import Station
from NuRadioReco.utilities import units

# The data reader imports mattak, which is not needed here: use a stand-in if it is not installed
try:
    import mattak.Dataset  # noqa: F401
except ImportError:
    sys.modules["mattak"] = mock.MagicMock()
    sys.modules["mattak.Dataset"] = mock.MagicMock()

noise_importer_module = importlib.import_module("NuRadioReco.modules.measured_noise.RNO_G.noiseImporter")

STATION_ID = 11
CHANNEL_ID = 0
N_SAMPLES = 2048
SAMPLING_RATE = 3.2 * units.GHz
N_DRAWS = 200


def get_event(event_id, amplitude):
    channel = Channel(CHANNEL_ID)
    channel.set_trace(np.full(N_SAMPLES, float(amplitude)), SAMPLING_RATE)
    station = Station(STATION_ID)
    station.add_channel(channel)
    event = Event(0, event_id)
    event.set_station(station)
    return event


class MockReader:
    """ Stand-in for `readRNOGData`: the events with the indices `event_indices` pass its selection """
    event_indices = []

    def __init__(self, *args, **kwargs):
        pass

    def begin(self, *args, **kwargs):
        pass

    def get_events_information(self, keys):
        return {idx: {"station": STATION_ID} for idx in self.event_indices}

    def get_event_by_index(self, event_index):
        return get_event(event_index, amplitude=event_index)

    def end(self):
        pass


def draw_noise_events(event_indices):
    """ Indices of the noise events added to `N_DRAWS` simulated events """
    with tempfile.TemporaryDirectory() as noise_folder, \
            mock.patch.object(noise_importer_module, "readRNOGData", MockReader), \
            mock.patch.object(MockReader, "event_indices", event_indices):

        # begin() only looks for folders with root files
        open(os.path.join(noise_folder, "combined.root"), "w").close()

        noise_importer = noise_importer_module.noiseImporter()
        noise_importer.begin(noise_folder, random_seed=1234)

        drawn = []
        for i in range(N_DRAWS):
            event = get_event(i, amplitude=0)
            station = event.get_station(STATION_ID)
            noise_importer.run(event, station, None)
            drawn.append(int(station.get_channel(CHANNEL_ID).get_trace()[0]))

    return drawn


def test_draws_all_noise_events():
    # The indices have gaps: they count all events of the files, not only the selected ones
    event_indices = [3, 7, 12, 20, 31]
    drawn = draw_noise_events(event_indices)

    assert set(drawn) == set(event_indices), \
        f"{N_DRAWS} draws added only the noise events {sorted(set(drawn))} of {event_indices}"


def test_single_noise_event():
    assert set(draw_noise_events([5])) == {5}


if __name__ == "__main__":
    test_draws_all_noise_events()
    test_single_noise_event()
    print("OK")
