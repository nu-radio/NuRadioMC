#!/usr/bin/env python3
"""
Show that reusing the electric fields of channels at identical positions does not change any output.

``simulation._calculate_sim_efield_cached`` returns copies of cached electric fields for a channel at the
same position and with the same number of samples as a channel simulated before. This test calls it and
``simulation.calculate_sim_efield`` (without cache) for the same sequence of channels and compares:

* every returned sim station (candidate flag, in-ice flag, station id) and every attribute of every
  electric field (traces in the stored representation, channel ids, position, all parameters);
* the shower parameters set during the simulation (e.g. the ARZ shower profile, the Alvarez2009 k_L)
  and the state of the random generators of the signal models afterwards, i.e., the random numbers
  drawn by the rest of a simulation are the same.

The channels cover cache hits (noiseless copies, other antenna orientation, other readout length and
sampling rate but the same trace duration) and misses (other trace duration, position shifted by 1 nm).
The candidate thresholds differ between channels at the same position and include None, negative, zero,
typical and very high values. This is done for the Alvarez2000, Alvarez2009 and ARZ2020 signal models
(the latter two draw random numbers), with and without distance cut.

Exits with a non-zero code on failure. All files are written to a temporary directory that is removed.
"""
import copy
import datetime
import json
import os
import shutil
import sys
import tempfile

import h5py
import numpy as np

from NuRadioReco.utilities import units
from NuRadioReco.detector import detector
from NuRadioMC.EvtGen.generator import generate_eventlist_cylinder
from NuRadioMC.SignalGen import parametrizations
from NuRadioMC.SignalGen.ARZ import ARZ
from NuRadioMC.SignalProp import propagation
from NuRadioMC.simulation import simulation
from NuRadioMC.utilities import medium

DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 1234
STATION_ID = 101

# channels 0 - 7 of the original detector, the others are added. Value: (original, changes, expected reuse)
COPIES = {
    8: (0, {"noiseless": True}, True),
    9: (4, {"ant_rotation_phi": 30., "ant_orientation_theta": 170.}, True),  # other antenna orientation
    10: (2, {"adc_n_samples": 512}, False),  # other trace duration
    11: (3, {"adc_n_samples": 512, "adc_sampling_frequency": 2.0}, True),  # other sampling, same duration
    12: (1, {"ant_position_x": 1e-9}, False),  # position shifted by 1 nm
    13: (0, {"noiseless": True}, True),  # second copy of the same channel
}
# simulated in this order: copies before and after their originals
CHANNEL_ORDER = [8, 0, 1, 9, 4, 13, 12, 2, 10, 3, 11, 5, 6, 7]
# candidate thresholds (efield amplitude), assigned to the channels cyclically
THRESHOLDS = [None, -1 * units.micro * units.V / units.m, 0, 20 * units.micro * units.V / units.m,
              1 * units.V / units.m]


def write_detector(filename):
    with open(os.path.join(DIR, "surface_station_1GHz.json")) as fin:
        det = json.load(fin)
    channels = det["channels"]
    by_id = {ch["channel_id"]: ch for ch in channels.values()}
    for channel_id, (original, changes, _) in COPIES.items():
        channel = copy.deepcopy(by_id[original])
        if "ant_position_x" in changes:
            changes = dict(changes, ant_position_x=channel["ant_position_x"] + changes["ant_position_x"])
        channel.update(changes)
        channel["channel_id"] = channel_id
        channels[str(len(channels) + 1)] = channel
    with open(filename, "w") as fout:
        json.dump(det, fout)


def get_distance_cut(config):
    """ The same distance cut as defined in simulation.__init__ """
    polynomial = np.polynomial.polynomial.Polynomial(config['speedup']['distance_cut_coefficients'])

    def distance_cut(shower_energy):
        if shower_energy <= 0:
            return 100 * units.m
        return max(100 * units.m, 10 ** polynomial(np.log10(shower_energy)))
    return distance_cut


def reset_random_generators(model):
    """ Reset the random state of the signal models, as at the start of a simulation """
    parametrizations._random_generators.clear()
    parametrizations._Alvarez2009_k_L = None
    if model.startswith("ARZ"):
        arz = ARZ.ARZ(arz_version=model, seed=SEED)
        arz.set_seed(SEED)
        arz._random_numbers = {}


def random_state(model):
    if model.startswith("ARZ"):
        return ARZ.ARZ(arz_version=model, seed=SEED)._random_generator.get_state()
    if model in parametrizations._random_generators:
        return parametrizations._random_generators[model].get_state()
    return None


def compare(a, b, path, mismatches):
    """ Recursive comparison of (attributes of) objects, arrays bit by bit """
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            mismatches.append(path)
    elif isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            mismatches.append(f"{path} (keys {set(a) ^ set(b)})")
        for key in set(a) & set(b):
            compare(a[key], b[key], f"{path}[{key}]", mismatches)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            mismatches.append(path)
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]", mismatches)
    elif hasattr(a, "__dict__") and not isinstance(a, type):
        if type(a) is not type(b):
            mismatches.append(f"{path} (types {type(a)} {type(b)})")
        else:
            compare(vars(a), vars(b), path, mismatches)
    elif isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        pass
    elif type(a) is not type(b) or a != b:
        mismatches.append(f"{path} ({a!r} != {b!r})")


def simulate(model, distance_cut, threshold_offset, event_file, det, ice, cached):
    """ Simulate all event groups channel by channel; return the outputs, showers and random state """
    reset_random_generators(model)
    config = simulation.get_config(None)
    config["seed"] = SEED
    config["signal"]["model"] = model
    propagator = propagation.get_propagation_module("analytic")(ice, config=config, detector=det)
    fin, _, fin_attrs = simulation.read_input_hdf5(event_file)

    outputs, showers, n_reused, n_cached = [], [], 0, 0
    for event_group_id in np.unique(fin["event_group_ids"]):
        idxs = np.atleast_1d(np.squeeze(np.argwhere(fin["event_group_ids"] == event_group_id)))
        group_showers = list(simulation.build_NuRadioEvents_from_hdf5(fin, fin_attrs, idxs).get_sim_showers())
        efield_cache = {} if cached else None
        for i, channel_id in enumerate(CHANNEL_ORDER):
            threshold = THRESHOLDS[(i + threshold_offset) % len(THRESHOLDS)]
            n_before = len(efield_cache) if cached else 0
            sim_station = simulation._calculate_sim_efield_cached(
                efield_cache, showers=group_showers, station_id=STATION_ID, channel_id=channel_id,
                det=det, propagator=propagator, medium=ice, config=config,
                min_efield_amplitude=threshold, distance_cut=distance_cut)
            if cached and len(efield_cache) == n_before:
                n_reused += 1
                reused = True
            else:
                n_cached += cached
                reused = False
            outputs.append(dict(event_group_id=event_group_id, channel_id=channel_id, threshold=threshold,
                                reused=reused, sim_station=sim_station))
        showers.append(group_showers)
    return outputs, showers, random_state(model), n_reused


def main():
    tmp_dir = tempfile.mkdtemp(prefix="nuradiomc_efield_cache_")
    try:
        det_file = os.path.join(tmp_dir, "detector.json")
        write_detector(det_file)
        det = detector.Detector(json_filename=det_file, default_station=STATION_ID, antenna_by_depth=False)
        det.update(datetime.datetime(2018, 1, 1))

        event_file = os.path.join(tmp_dir, "events.hdf5")
        volume = {'fiducial_rmin': 0, 'fiducial_rmax': 1.5 * units.km,
                  'fiducial_zmin': -1.5 * units.km, 'fiducial_zmax': 0}
        generate_eventlist_cylinder(event_file, 40, 1e17 * units.eV, 1e19 * units.eV, volume, seed=SEED)
        with h5py.File(event_file, "r") as f:
            n_groups = len(np.unique(f["event_group_ids"]))
        ice = medium.get_ice_model("southpole_2015")

        failures = []
        for model, use_distance_cut, threshold_offset in [("Alvarez2000", False, 0), ("Alvarez2009", True, 1),
                                                          ("Alvarez2009", False, 2), ("ARZ2020", False, 3)]:
            distance_cut = get_distance_cut(simulation.get_config(None)) if use_distance_cut else None
            args = (model, distance_cut, threshold_offset, event_file, det, ice)
            outputs_ref, showers_ref, state_ref, _ = simulate(*args, cached=False)
            outputs, showers, state, n_reused = simulate(*args, cached=True)

            # expected: reuse if a channel with the same position and trace duration was simulated before
            # in the same event group, with the same kind of threshold (None or a number)
            expected_reuses = {}
            seen = set()
            for out in outputs_ref:
                if out["channel_id"] == CHANNEL_ORDER[0]:
                    seen = set()  # new event group
                channel_id = out["channel_id"]
                original = channel_id
                if channel_id in COPIES and COPIES[channel_id][2]:
                    original = COPIES[channel_id][0]
                key = (original, out["threshold"] is None)
                expected_reuses[(out["event_group_id"], channel_id)] = key in seen
                seen.add(key)

            mismatches = []
            n_efields = 0
            for out_ref, out in zip(outputs_ref, outputs):
                n_efields += len(out_ref["sim_station"].get_electric_fields())
                path = f"group {out['event_group_id']} channel {out['channel_id']}"
                compare(out_ref["sim_station"], out["sim_station"], path, mismatches)
                expected_reuse = expected_reuses[(out["event_group_id"], out["channel_id"])]
                if out["reused"] != expected_reuse:
                    mismatches.append(f"{path}: reused = {out['reused']}, expected {expected_reuse}")
            compare(showers_ref, showers, "showers", mismatches)
            compare(state_ref, state, "random state", mismatches)

            n_candidates = sum(out["sim_station"].is_candidate() for out in outputs_ref)
            print(f"{model:12s} distance cut {use_distance_cut!s:5s}: {len(outputs)} calls in {n_groups} event groups, "
                  f"{n_reused} reused, {n_efields} efields, {n_candidates} candidates, "
                  f"{len(mismatches)} differences")
            if n_reused == 0 or n_efields == 0 or n_candidates in (0, len(outputs)):
                failures.append(f"{model}: the test does not exercise the cache (reused {n_reused}, "
                                f"efields {n_efields}, candidates {n_candidates})")
            failures += [f"{model}: {m}" for m in mismatches[:20]]
    finally:
        shutil.rmtree(tmp_dir)

    if failures:
        print("Reusing the electric fields changes the output:\n\t" + "\n\t".join(failures))
        sys.exit(1)
    print("The output with and without reusing the electric fields is identical.")


if __name__ == "__main__":
    main()
