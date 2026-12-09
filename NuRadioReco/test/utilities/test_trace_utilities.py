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
import warnings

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


def test_root_power_ratio_zero_stretch():
    # Exact zeros (second half of the trace) give no NaN or sqrt warning: the same values as tiny noise there
    times, trace = make_trace(2048, 2048)
    trace[1024:] = 0
    tiny = trace.copy()
    tiny[1024:] = 1e-12
    rms = trace_utilities.get_split_trace_noise_RMS(trace[:1024])
    for window in [5 * units.ns, 10 * units.ns, 25 * units.ns]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rpr = trace_utilities.get_root_power_ratio(trace, times, rms, window=window)

        assert np.isfinite(rpr), window
        check(f"root_power_ratio, zero stretch, {window} ns", rpr,
              trace_utilities.get_root_power_ratio(tiny, times, rms, window=window))


def gaussian_pulse_widths(sampling_rate, offset, sigma=1 * units.ns, length=400 * units.ns):
    """ Power widths of a Gaussian envelope of width `sigma` centred `offset` after the middle of
    the trace (the envelope is passed directly, without a Hilbert transform). """
    times = np.arange(int(length * sampling_rate)) / sampling_rate
    envelope = np.exp(-0.5 * ((times - length / 2 - offset) / sigma) ** 2)
    return trace_utilities.get_power_widths(envelope, sampling_rate, envelope=envelope)


def test_power_widths_interpolation():
    # The widths are interpolated between samples: at 5 GHz they agree with those at 20 GHz within
    # 0.1 sample for any position of the pulse between the samples (without interpolation they
    # are whole samples, off by up to one sample)
    sampling_rate = 5 * units.GHz
    fine = gaussian_pulse_widths(20 * units.GHz, 0)
    for offset in np.linspace(0, 1, 6) / sampling_rate:
        widths = gaussian_pulse_widths(sampling_rate, offset)
        for fraction, width in widths.items():
            deviation = abs(width - fine[fraction]) * sampling_rate
            assert deviation < 0.1, f"fraction {fraction}, offset {offset}: {deviation:.3f} samples"


def test_power_widths_2d():
    # Rows of a 2D input give the widths of the single traces; a trace without power or with a flat
    # envelope (no excess, D = 0) gives nan
    times, trace = make_trace(2048, 2048)
    sampling_rate = 1 / (times[1] - times[0])
    envelopes = np.array([trace_utilities.get_hilbert_envelope(trace), np.zeros_like(trace), np.ones_like(trace)])
    # the zero trace divides by zero (nan) on the way
    with np.errstate(invalid="ignore"):
        widths = trace_utilities.get_power_widths(envelopes, sampling_rate, envelope=envelopes)
    single = trace_utilities.get_power_widths(trace, sampling_rate)
    for fraction, width in widths.items():
        check(f"power width {fraction}, row 0", width[0], single[fraction])
        assert np.isnan(width[1]) and np.isnan(width[2])


if __name__ == "__main__":
    if "--generate" in sys.argv:
        print(f"TRACE_REFERENCE = {pprint.pformat({n: compute_trace_values(n) for n in (2048, 2047)}, sort_dicts=False)}")
    else:
        test_trace_utilities()
        test_root_power_ratio_window()
        test_root_power_ratio_2d()
        test_root_power_ratio_zero_stretch()
        test_power_widths_interpolation()
        test_power_widths_2d()
        print("OK")
