"""
Test which noise events `noiseImporter` (RNO-G) adds to the simulated events, with a mocked data reader.

By default (``match_station_id=False``) every selected noise event can be drawn. The noise trace of the mocked
event with index i is i everywhere, so the simulated (zero) trace tells which event was added.
`station_ids` and `match_station_id` restrict the draw to the noise events of some stations.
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


def get_event(event_id, amplitude, station_id=STATION_ID):
    channel = Channel(CHANNEL_ID)
    channel.set_trace(np.full(N_SAMPLES, float(amplitude)), SAMPLING_RATE)
    station = Station(station_id)
    station.add_channel(channel)
    event = Event(0, event_id)
    event.set_station(station)
    return event


class MockReader:
    """ Stand-in for `readRNOGData`: `noise_stations` maps the index of each selected event to its station id """
    noise_stations = {}

    def __init__(self, *args, **kwargs):
        pass

    def begin(self, *args, **kwargs):
        pass

    def get_events_information(self, keys):
        return {idx: {"station": station_id} for idx, station_id in self.noise_stations.items()}

    def get_event_by_index(self, event_index):
        return get_event(event_index, amplitude=event_index, station_id=self.noise_stations[event_index])

    def end(self):
        pass


def draw_noise_events(noise_stations, **begin_kwargs):
    """ Indices of the noise events added to `N_DRAWS` simulated events of station `STATION_ID` """
    with tempfile.TemporaryDirectory() as noise_folder, \
            mock.patch.object(noise_importer_module, "readRNOGData", MockReader), \
            mock.patch.object(MockReader, "noise_stations", noise_stations):

        # begin() only looks for folders with root files
        open(os.path.join(noise_folder, "combined.root"), "w").close()

        noise_importer = noise_importer_module.noiseImporter()
        noise_importer.begin(noise_folder, random_seed=1234, **begin_kwargs)

        drawn = []
        for i in range(N_DRAWS):
            event = get_event(i, amplitude=0)
            station = event.get_station(STATION_ID)
            noise_importer.run(event, station, None)
            drawn.append(int(station.get_channel(CHANNEL_ID).get_trace()[0]))

    return drawn


def test_draws_all_noise_events():
    # The indices have gaps: they count all events of the files, not only the selected ones
    noise_stations = {idx: STATION_ID for idx in [3, 7, 12, 20, 31]}
    drawn = draw_noise_events(noise_stations)

    assert set(drawn) == set(noise_stations), \
        f"{N_DRAWS} draws added only the noise events {sorted(set(drawn))} of {list(noise_stations)}"


def test_single_noise_event():
    assert set(draw_noise_events({5: STATION_ID})) == {5}


def test_station_selection():
    noise_stations = {3: 11, 7: 12, 12: 11, 20: 12, 31: 13}

    assert set(draw_noise_events(noise_stations, station_ids=[12, 13])) == {7, 20, 31}
    assert set(draw_noise_events(noise_stations, match_station_id=True)) == {3, 12}
    assert set(draw_noise_events(noise_stations, match_station_id=True, station_ids=[11, 12])) == {3, 12}


def test_no_noise_event_left():
    noise_stations = {3: 11, 7: 12}

    for begin_kwargs in [
            {"station_ids": [13]},
            {"station_ids": [12], "match_station_id": True}]:
        try:
            draw_noise_events(noise_stations, **begin_kwargs)
        except ValueError as e:
            assert "No noise event" in str(e), e
        else:
            raise AssertionError(f"no error for {begin_kwargs}")


if __name__ == "__main__":
    test_draws_all_noise_events()
    test_single_noise_event()
    test_station_selection()
    test_no_noise_event_left()
    print("OK")
