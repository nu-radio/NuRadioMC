"""Workload for fast-anything: realistic and edge-case calls of ARZ._get_vector_potential_loops.

Run with NUMBA_DISABLE_JIT=1, so the loop implementation runs as python and can be profiled/recorded.
fast-anything needs the workload in the folder of the app: copy it to the repository root (see README.md).
"""
import sys
import numpy as np
from NuRadioReco.utilities import units
from NuRadioMC.SignalGen.ARZ import ARZ

n_calls = int(sys.argv[1]) if len(sys.argv) > 1 else 40
arz = ARZ.ARZ(arz_version='ARZ2020', seed=1)
pars = {
    "HAD": dict(Af=arz._Af_p, t0_pos=arz._t0_p_pos, freq_pos=arz._freq_p_pos, exp_pos=arz._exp_p_pos,
                t0_neg=arz._t0_p_neg, freq_neg=arz._freq_p_neg, exp_neg=arz._exp_p_neg),
    "EM": dict(Af=arz._Af_e, t0_pos=arz._t0_e_pos, freq_pos=arz._freq_e_pos, exp_pos=arz._exp_e_pos,
               t0_neg=arz._t0_e_neg, freq_neg=arz._freq_e_neg, exp_neg=arz._exp_e_neg),
}
rng = np.random.Generator(np.random.Philox(42))
n_index = 1.78
cherenkov = np.arccos(1 / n_index)

for i in range(n_calls):
    shower_type = ["HAD", "EM"][i % 2]
    energy = 10 ** rng.uniform(16, 19.5)
    profile_depth, profile_ce = arz.get_shower_profile(energy, shower_type, int(rng.integers(0, 10)))
    theta = cherenkov + rng.normal(0, 5) * units.deg
    if i % 10 == 7:
        theta = rng.uniform(0, 180) * units.deg  # far off the cone
    n_samples = int(rng.choice([256, 512, 1024, 2048, 333]))
    dt = rng.choice([0.1, 0.2, 0.5]) * units.ns
    distance = 10 ** rng.uniform(1.5, 3.5) * units.m
    em_factor = float(rng.uniform(0.5, 1)) if shower_type == "HAD" else 1.
    interp_factor = [1, 1, 1, 2][i % 4]
    interp_factor2 = [100, 100, 10, 1][i % 4]
    shift_for_xmax = bool(i % 3 == 0)
    with np.errstate(all="ignore"):
        vp = ARZ._get_vector_potential_loops(
            energy, theta, n_samples, dt, profile_depth, profile_ce,
            shower_type=shower_type, n_index=n_index, distance=distance,
            interp_factor=interp_factor, interp_factor2=interp_factor2,
            shift_for_xmax=shift_for_xmax, em_factor=em_factor, **pars[shower_type])
    print(i, shower_type, f"{theta / units.deg:.1f}", n_samples, f"{np.max(np.abs(vp)):.3e}", flush=True)
