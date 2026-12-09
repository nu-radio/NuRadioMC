"""
Test ``coreas.read_CORSIKA7`` on small synthetic CoREAS HDF5 files: the default observer group of a CoREAS
simulation, and an in-ice observer group (``observers_geant``) of a FAERIE simulation without the CoREAS-only
attribute ``GroundLevelRefractiveIndex``.
"""
import os
import tempfile

import h5py
import numpy as np

from NuRadioReco.framework.parameters import showerParameters as shp
from NuRadioReco.modules.io.coreas import coreas
from NuRadioReco.utilities import units

OBSERVER_POSITIONS_CM = np.array([[1000., -2000., 300000.], [5000., 0., 290000.]])  # CORSIKA (North, West, up)
N_SAMPLES = [64, 63]  # FAERIE writes traces with an odd number of samples, which the reader pads to an even number


def _write_file(path, observer_group, ground_refractive_index=True):
    with h5py.File(path, "w") as f:
        inputs = f.create_group("inputs")
        inputs.attrs["RUNNR"] = 7
        inputs.attrs["EVTNR"] = 1
        inputs.attrs["PRMPAR"] = 14
        inputs.attrs["ERANGE"] = np.array([1e8, 1e8])
        inputs.attrs["THETAP"] = np.array([20., 20.])
        inputs.attrs["PHIP"] = np.array([30., 30.])
        inputs.attrs["MAGNET"] = np.array([8.45, 52.])
        inputs.attrs["OBSLEV"] = 321600.
        inputs.attrs["ATMOD"] = 1

        coreas_group = f.create_group("CoREAS")
        coreas_group.attrs["TimeResolution"] = 2e-10
        coreas_group.attrs["GPSSecs"] = 0
        coreas_group.attrs["CoreCoordinateWest"] = 0.
        coreas_group.attrs["CoreCoordinateNorth"] = 0.
        coreas_group.attrs["CoreCoordinateVertical"] = 321600.
        coreas_group.attrs["DepthOfShowerMaximum"] = 500.
        coreas_group.attrs["DistanceOfShowerMaximum"] = 266200.
        coreas_group.attrs["RotationAngleForMagfieldDeclination"] = 0.
        if ground_refractive_index:
            coreas_group.attrs["GroundLevelRefractiveIndex"] = 1.0002

        observers = coreas_group.create_group(observer_group)
        for i_obs, (position, n_samples) in enumerate(zip(OBSERVER_POSITIONS_CM, N_SAMPLES)):
            data = np.zeros((n_samples, 4))
            data[:, 0] = 5e-7 + np.arange(n_samples) * 2e-10
            data[n_samples // 2, 1:] = [1e-9, 2e-9, 3e-9]  # statV/cm
            observer = observers.create_dataset(str(i_obs), data=data)
            observer.attrs["position"] = position
            observer.attrs["name"] = f"antenna{i_obs}"


def _check_event(evt):
    efields = evt.get_station(0).get_sim_station().get_electric_fields()
    assert len(efields) == len(OBSERVER_POSITIONS_CM)

    for efield, position, n_samples in zip(efields, OBSERVER_POSITIONS_CM, N_SAMPLES):
        # CORSIKA (North, West, up) in cm to NuRadio (East, North, up)
        expected = np.array([-position[1], position[0], position[2]]) * units.cm
        np.testing.assert_allclose(efield.get_position(), expected)
        assert efield.get_trace().shape == (3, n_samples + n_samples % 2)
        assert np.any(efield.get_trace() != 0)

    sim_shower = evt.get_first_sim_shower()
    np.testing.assert_allclose(sim_shower.get_parameter(shp.energy), 1e8 * units.GeV)
    np.testing.assert_allclose(sim_shower.get_parameter(shp.zenith), 20 * units.deg)
    return sim_shower


def test_read_coreas(tmp_path):
    path = os.path.join(tmp_path, "coreas.hdf5")
    _write_file(path, "observers")

    sim_shower = _check_event(coreas.read_CORSIKA7(path))
    np.testing.assert_allclose(sim_shower.get_parameter(shp.refractive_index_at_ground), 1.0002)


def test_read_faerie_in_ice_observers(tmp_path):
    path = os.path.join(tmp_path, "faerie.hdf5")
    _write_file(path, "observers_geant", ground_refractive_index=False)

    sim_shower = _check_event(coreas.read_CORSIKA7(path, observer_group="observers_geant"))
    assert not sim_shower.has_parameter(shp.refractive_index_at_ground)

    try:
        coreas.read_CORSIKA7(path)
    except KeyError as e:
        assert "observers_geant" in str(e), f"error should name the available groups: {e}"
    else:
        raise AssertionError("reading the missing default group 'observers' should raise a KeyError")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_read_coreas(tmp_dir)
        test_read_faerie_in_ice_observers(tmp_dir)
    print("OK")
