"""
The 3D plots of the event browser for `.nur` files with a usable, an unusable and no detector description.

An RNO-G detector stored in a `.nur` file can not be read back: `get_detector()` returns a `DetectorBase` which does
not find the station. The plots have to appear without the station, with a note, instead of failing.
"""
import datetime
import json
import logging
import os
import sys

import numpy as np
import pytest

import NuRadioReco.modules.io.eventWriter
from NuRadioReco.detector import detector
from NuRadioReco.detector.RNO_G import rnog_detector
from NuRadioReco.detector.test.test_rnog_detector_mod import _make_detector_dict
from NuRadioReco.eventbrowser.apps.overview_plots import event_overview
from NuRadioReco.eventbrowser.apps.simulation_plots import sim_event_overview
from NuRadioReco.framework.channel import Channel
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.parameters import showerParameters as shp
from NuRadioReco.framework.radio_shower import RadioShower
from NuRadioReco.framework.sim_station import SimStation
from NuRadioReco.framework.station import Station
from NuRadioReco.utilities import units

VERTEX = np.array([300., 400., -500.]) * units.m
EXAMPLE_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'examples', 'example_data')


def _rnog_detector():
    description = _make_detector_dict()
    # the .nur writer needs the commission times, which the description used by the detector test lacks
    period = dict(commission_time="2022-07-01T00:00:00", decommission_time="2024-01-01T00:00:00")
    for station in description["data"].values():
        station.update(period)
        for channel in station["channels"].values():
            channel.update(period)
    det = rnog_detector.Detector(detector_file=description, log_level=logging.ERROR, create_new=True)
    start = datetime.datetime.fromisoformat(next(iter(description["periods"].values()))["modification_timestamps"][0])
    time = start + datetime.timedelta(days=1)
    det.update(time)
    return det, det.get_station_ids()[0], time


def _normal_detector():
    det = detector.Detector(json_filename=os.path.join(EXAMPLE_DATA, 'arianna_station_32.json'), create_new=True)
    time = datetime.datetime(2020, 1, 1)
    det.update(time)
    return det, 32, time


def _write_file(filename, det, station_id, time):
    """ One simulated neutrino event """
    sim_station = SimStation(station_id)
    sim_station.set_is_neutrino()
    station = Station(station_id)
    station.set_station_time(time)
    station.set_sim_station(sim_station)
    channel = Channel(0)
    channel.set_trace(np.zeros(64), 1 * units.GHz)
    station.add_channel(channel)

    shower = RadioShower(0)
    shower.set_parameter(shp.vertex, VERTEX)
    shower.set_parameter(shp.zenith, 80 * units.deg)
    shower.set_parameter(shp.azimuth, 20 * units.deg)
    evt = Event(1, 1)
    evt.set_station(station)
    evt.add_sim_shower(shower)

    writer = NuRadioReco.modules.io.eventWriter.eventWriter()
    writer.begin(filename)
    writer.run(evt, det=det)
    writer.end()


def _plots(filename, station_id):
    """ Call the plot functions of the browser as dash does, without a server """
    user = json.dumps(filename)  # each file gets its own reader
    overview = event_overview.plot_event_overview(0, filename, station_id, 'selected', ['station', 'channel'], user)
    simulation = sim_event_overview.update_sim_event_3d(0, filename, station_id, user)
    return overview, simulation


def _names(figure):
    return [trace.name for trace in figure.data]


def _notes(figure):
    return [annotation.text for annotation in figure.layout.annotations]


@pytest.mark.parametrize("stored", ["RNO-G detector", "no detector"])
def test_plots_without_usable_detector(tmp_path, stored):
    det, station_id, time = _rnog_detector()
    filename = str(tmp_path / "events.nur")
    _write_file(filename, det if stored == "RNO-G detector" else None, station_id, time)

    # own handler instead of caplog, which depends on whether the NuRadio loggers propagate to the root logger
    warnings = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: warnings.append(record.getMessage())
    browser_logger = logging.getLogger('NuRadioReco.eventbrowser.dataprovider')
    browser_logger.addHandler(handler)
    try:
        overview, simulation = _plots(filename, station_id)
    finally:
        browser_logger.removeHandler(handler)

    assert _names(overview) == ['Vertex', 'Neutrino direction']
    # the station position is unknown, so the vertex is shown in global coordinates and no station is drawn
    assert _names(simulation) == ['Interaction Vertex', 'Neutrino Direction']
    assert [simulation.data[0].x[0], simulation.data[0].y[0], simulation.data[0].z[0]] == list(VERTEX)

    for figure in (overview, simulation):
        assert len(_notes(figure)) == 1
        assert "detector" in _notes(figure)[0]
    assert len(warnings) == 2  # one per plot
    assert all("without the detector" in warning for warning in warnings)


def test_plots_with_detector(tmp_path):
    det, station_id, time = _normal_detector()
    filename = str(tmp_path / "events.nur")
    _write_file(filename, det, station_id, time)
    overview, simulation = _plots(filename, station_id)

    assert _names(overview) == ['Vertex', 'Neutrino direction', 'Stations', 'Channels']
    assert _names(simulation) == ['Station', 'Interaction Vertex', 'Neutrino Direction']
    vertex = VERTEX - det.get_absolute_position(station_id)
    assert [simulation.data[1].x[0], simulation.data[1].y[0], simulation.data[1].z[0]] == list(vertex)
    assert _notes(overview) == _notes(simulation) == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
