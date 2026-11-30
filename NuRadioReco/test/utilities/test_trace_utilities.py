"""
Reference-value test for the trace quantities of ``trace_utilities``.

The reference values were obtained with the scipy-based implementations (``scipy.stats.kurtosis`` / ``entropy``)
and fixed-seed synthetic traces (noise + a short wavelet). Traces with and without a length divisible by 4 are used,
as the noise RMS is estimated from 4 segments.
The ``channelSignalReconstructor`` is tested via the parameters in the NuRadioMC single event tests.

Run with ``--generate`` to print the reference dictionaries for the current implementation.
"""
import pprint
import sys

import numpy as np

from NuRadioReco.utilities import trace_utilities, units

RTOL = 1e-9

# trace_utilities functions: {n_samples: {quantity: value}}
TRACE_REFERENCE = {2048: {'split_noise_rms': 9.898692049030199,
        'impulsivity': 0.06381637831171671,
        'entropy': 4.741095212558004,
        'kurtosis': 0.2843839755880788,
        'root_power_ratio': 1.6301143531420976},
 2047: {'split_noise_rms': 9.862525689802917,
        'impulsivity': 0.07877693419707232,
        'entropy': 4.446984496983265,
        'kurtosis': 0.39681458829264793,
        'root_power_ratio': 1.764072041408105}}


def make_trace(n_samples, seed, sampling_rate=3.2 * units.GHz):
    """
    Synthetic trace: Gaussian noise (std 10) plus a 250 MHz wavelet (amplitude 40, width 3 ns)
    at 40% of the trace. Amplitudes are in arbitrary units.

    Parameters
    ----------
    n_samples: int
        Number of samples
    seed: int
        Seed of the noise
    sampling_rate: float (default: 3.2 GHz)
        Sampling rate

    Returns
    -------
    times: array of floats
        Sample times
    trace: array of floats
        Amplitudes
    """
    rng = np.random.default_rng(seed)
    times = np.arange(n_samples) / sampling_rate
    t_pulse = 0.4 * n_samples / sampling_rate
    pulse = 40 * np.exp(-0.5 * ((times - t_pulse) / (3 * units.ns)) ** 2) \
        * np.sin(2 * np.pi * 250 * units.MHz * times)
    return times, rng.normal(0, 10, n_samples) + pulse


def compute_trace_values(n_samples):
    times, trace = make_trace(n_samples, n_samples)
    rms = trace_utilities.get_split_trace_noise_RMS(trace)
    return {key: float(value) for key, value in {
        "split_noise_rms": rms,
        "impulsivity": trace_utilities.get_impulsivity(trace),
        "entropy": trace_utilities.get_entropy(trace),
        "kurtosis": trace_utilities.get_kurtosis(trace),
        "root_power_ratio": trace_utilities.get_root_power_ratio(trace, times, rms),
    }.items()}


def check(name, value, expected):
    assert np.isclose(value, expected, rtol=RTOL, atol=0), f"{name}: {value!r} != {expected!r}"


def check_nested(name, values, reference):
    assert values.keys() == reference.keys(), f"{name}: keys {sorted(values)} != {sorted(reference)}"
    for key, ref in reference.items():
        if isinstance(ref, dict):
            check_nested(f"{name}, {key}", values[key], ref)
        else:
            check(f"{name}, {key}", values[key], ref)


def test_trace_utilities():
    for n_samples, reference in TRACE_REFERENCE.items():
        check_nested(f"{n_samples} samples", compute_trace_values(n_samples), reference)


def test_root_power_ratio_window():
    # The default window is 25 ns; a window shorter than half a sample is an error
    times, trace = make_trace(2048, 2048)
    rms = trace_utilities.get_split_trace_noise_RMS(trace)
    check("root_power_ratio, 25 ns", trace_utilities.get_root_power_ratio(trace, times, rms, window=25 * units.ns),
          TRACE_REFERENCE[2048]["root_power_ratio"])
    assert trace_utilities.get_root_power_ratio(trace, times, rms, window=5 * units.ns) > \
        trace_utilities.get_root_power_ratio(trace, times, rms)
    try:
        trace_utilities.get_root_power_ratio(trace, times, rms, window=0.1 * units.ns)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for a window shorter than half a sample")


def test_root_power_ratio_2d():
    # Rows of a 2D input give the values of the single traces; a zero noise RMS gives inf
    times, trace = make_trace(2048, 2048)
    traces = np.array([trace, 2 * trace])
    rms = np.array([trace_utilities.get_split_trace_noise_RMS(trace), 0])
    rpr = trace_utilities.get_root_power_ratio(traces, times, rms)
    check("root_power_ratio, row 0", rpr[0], TRACE_REFERENCE[2048]["root_power_ratio"])
    assert np.isinf(rpr[1]) and np.isinf(trace_utilities.get_root_power_ratio(trace, times, 0))


if __name__ == "__main__":
    if "--generate" in sys.argv:
        print(f"TRACE_REFERENCE = {pprint.pformat({n: compute_trace_values(n) for n in (2048, 2047)}, sort_dicts=False)}")
    else:
        test_trace_utilities()
        test_root_power_ratio_window()
        test_root_power_ratio_2d()
        print("OK")
