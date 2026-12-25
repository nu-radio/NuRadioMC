"""
Output of a simulation that has nothing to save: the input contains no events, or no event triggered. An HDF5 file
with the attributes of the input is written, so that the simulated events are counted by ``merge_hdf5`` and ``Veff``.
"""
import json
import shutil
import sys

import h5py
import numpy as np
import pytest

from NuRadioMC.simulation import simulation
from NuRadioMC.utilities import Veff
from NuRadioMC.utilities.merge_hdf5 import merge2
from NuRadioReco.modules.trigger import simpleThreshold
from NuRadioReco.utilities import units

N_EVENTS = 10
VOLUME = 1 * units.km ** 3
ATTRIBUTES = {
    "n_events": N_EVENTS, "start_event_id": 1, "Emin": 1e18 * units.eV, "Emax": 1e18 * units.eV,
    "thetamin": 0., "thetamax": np.pi, "phimin": 0., "phimax": 2 * np.pi, "volume": VOLUME, "area": 1 * units.km ** 2,
    "fiducial_rmin": 0., "fiducial_rmax": 1 * units.km, "fiducial_zmin": -1 * units.km, "fiducial_zmax": 0.,
    "header": "text, as written by the event generator"}

trigger = simpleThreshold.triggerSimulator()


class Simulation(simulation.simulation):
    threshold = 1 * units.mV

    def _detector_simulation_filter_amp(self, evt, station, det):
        pass

    def _detector_simulation_trigger(self, evt, station, det):
        trigger.run(evt, station, det, threshold=self.threshold, triggered_channels=[0])


def _data_sets(n):
    """ ``n`` showers of different neutrinos, 45 deg below the antenna """
    return {
        "event_group_ids": np.arange(1, n + 1), "shower_ids": np.arange(n), "n_interaction": np.ones(n, dtype=int),
        "xx": np.full(n, 400.), "yy": np.zeros(n), "zz": np.full(n, -500.), "vertex_times": np.zeros(n),
        "zeniths": np.full(n, 80 * units.deg), "azimuths": np.zeros(n), "flavors": np.full(n, 12),
        "energies": np.full(n, 1e18 * units.eV), "shower_energies": np.full(n, 1e18 * units.eV),
        "inelasticity": np.full(n, 0.5), "interaction_type": np.full(n, "cc"), "shower_type": np.full(n, "had")}


def _write_input_file(path, n):
    with h5py.File(path, "w") as f:
        for key, value in _data_sets(n).items():
            f[key] = value.astype(h5py.string_dtype()) if value.dtype.kind == "U" else value
        f.attrs.update(ATTRIBUTES)
    return str(path)


def _run(folder, name, input_data, threshold=Simulation.threshold):
    """ Returns the number of triggered events and the path of the output file """
    period = {"commission_time": "{TinyDate}:2017-01-01T00:00:00", "decommission_time": "{TinyDate}:2038-01-01T00:00:00"}
    detector = {
        "_default": {},
        "stations": {"1": {
            "station_id": 1, "pos_easting": 0, "pos_northing": 0, "pos_altitude": 0, "pos_site": "southpole", **period}},
        "channels": {"1": {
            "station_id": 1, "channel_id": 0, "ant_type": "analytic_VPol", "ant_position_x": 0, "ant_position_y": 0,
            "ant_position_z": -100, "ant_orientation_theta": 0, "ant_orientation_phi": 0, "ant_rotation_theta": 90,
            "ant_rotation_phi": 0, "adc_n_samples": 1024, "adc_sampling_frequency": 2, "cab_length": 0,
            "cab_time_delay": 0, **period}}}
    detector_file, config_file, output_file = folder / "detector.json", folder / "config.yaml", folder / name
    detector_file.write_text(json.dumps(detector))
    config_file.write_text("sampling_rate: 4.\nspeedup:\n  min_efield_amplitude: 0\n")

    sim = Simulation(
        inputfilename=input_data, outputfilename=str(output_file), detectorfile=str(detector_file),
        config_file=str(config_file), write_detector=False)
    sim.threshold = threshold
    return sim.run(), str(output_file)


@pytest.fixture(params=["file", "in memory", "no trigger"])
def empty_output(request, tmp_path):
    """ Output file of a simulation without events in the input (file or in memory) or without triggered events """
    if request.param == "file":
        input_data = _write_input_file(tmp_path / "in.hdf5", 0)
    else:
        input_data = (_data_sets(int(request.param == "no trigger")), dict(ATTRIBUTES))
    n_triggered, output_file = _run(tmp_path, "empty.hdf5", input_data, threshold=1 * units.kilovolt)
    assert n_triggered == 0
    return output_file


def test_empty_output_file(empty_output):
    with h5py.File(empty_output, "r") as f:
        assert len(f) == 0
        for key, value in ATTRIBUTES.items():
            assert f.attrs[key] == value


def test_merge_and_effective_volume(empty_output, tmp_path):
    n_triggered, output_file = _run(tmp_path, "triggered.hdf5", (_data_sets(1), dict(ATTRIBUTES)))
    assert n_triggered == 1
    with h5py.File(output_file, "r") as f:
        weight = f["weights"][0]
    expected = VOLUME * weight / (2 * N_EVENTS)

    # the events of the empty file count, in the merged file and when Veff combines the files, in any order
    for i, files in enumerate([[empty_output, output_file], [output_file, empty_output]]):
        merged_file = str(tmp_path / f"merged_{i}.hdf5")
        merge2(files, merged_file)
        with h5py.File(merged_file, "r") as f:
            assert f.attrs["n_events"] == 2 * N_EVENTS
        assert Veff.get_Veff_Aeff(merged_file)[0]["veff"]["all_triggers"][0] == pytest.approx(expected)

    folder = tmp_path / "folder"
    folder.mkdir()
    for path in (empty_output, output_file):
        (folder / path.split("/")[-1]).symlink_to(path)
    veffs = Veff.get_Veff_Aeff_array(Veff.get_Veff_Aeff(str(folder)))[0]
    assert np.squeeze(veffs)[..., 0] == pytest.approx(expected)


def test_only_empty_files(empty_output, tmp_path):
    copy = str(tmp_path / "copy.hdf5")
    shutil.copy(empty_output, copy)
    merged_file = str(tmp_path / "merged.hdf5")
    merge2([empty_output, copy], merged_file)

    data = Veff.get_Veff_Aeff(merged_file)[0]
    assert data["n_events"] == 2 * N_EVENTS
    veff, _, _, _, upper_limit = data["veff"]["all_triggers"]
    assert veff == 0
    assert upper_limit == pytest.approx(VOLUME * Veff.FC_limits(0)[1] / (2 * N_EVENTS))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
