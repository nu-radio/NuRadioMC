"""
Test of ``NuRadioMC.EvtGen.generator.generate_eventlist_cylinder`` with ``write_events=False`` and several batches:
the batches are accumulated as lists, which crashed the in-memory return (https://github.com/nu-radio/NuRadioMC/issues/370).
The returned data sets must match those written to HDF5 with ``write_events=True`` and the same seed.
"""
import os
import tempfile

import h5py
import numpy as np

from NuRadioMC.EvtGen.generator import generate_eventlist_cylinder
from NuRadioReco.utilities import units

VOLUME = {
    'fiducial_rmax': 1 * units.km,
    'fiducial_zmin': -2 * units.km,
    'fiducial_zmax': 0 * units.km,
}
N_EVENTS = 25
MAX_N_EVENTS_BATCH = 10  # -> 3 batches
SEED = 1234


def generate(filename, write_events):
    return generate_eventlist_cylinder(
        filename, N_EVENTS, 1e18 * units.eV, 1e19 * units.eV, VOLUME,
        max_n_events_batch=MAX_N_EVENTS_BATCH, write_events=write_events, seed=SEED)


def test_generate_cylinder_in_memory_several_batches():
    data_sets, attributes = generate(None, write_events=False)

    for key, value in data_sets.items():
        assert isinstance(value, np.ndarray), f"data set {key} is a {type(value)}, not a numpy array"
    # an event can have more than one shower (e.g. a tau decay), so compare the number of event groups
    assert len(np.unique(data_sets["event_group_ids"])) == N_EVENTS
    np.testing.assert_array_equal(data_sets["shower_ids"], np.arange(len(data_sets["shower_ids"])))

    with tempfile.TemporaryDirectory() as tmp:
        filename = os.path.join(tmp, "events.hdf5")
        generate(filename, write_events=True)
        with h5py.File(filename, "r") as f:
            assert set(f.keys()) == set(data_sets.keys())
            for key in f.keys():
                # h5py reads strings back as bytes unless asked for str
                written = f[key].asstr()[()] if h5py.check_string_dtype(f[key].dtype) else f[key][()]
                np.testing.assert_array_equal(data_sets[key], written, err_msg=key)


if __name__ == "__main__":
    test_generate_cylinder_in_memory_several_batches()
    print("OK")
