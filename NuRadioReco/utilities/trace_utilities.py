"""
This module contains utility functions to compute various observables from waveforms.

The functions in this module can be used to compute observables from waveforms, such as the energy fluence,
the stokes parameters, the signal-to-noise ratio, the root power ratio, the Hilbert envelope, the impulsivity,
the coherent sum, the entropy, the kurtosis, and the correlation between two traces.

All functions in this module do not depend on the NuRadioReco framework
and can be used independently. The functions do not alter the input traces,
but only compute observables from them.

See Also
--------
`NuRadioReco.utilities.signal_processing`
    Module for functions that modify traces, e.g., by filtering, delaying, etc.
"""

from NuRadioReco.utilities import units, fft

import numpy as np
import scipy.stats
import scipy.signal
import scipy.ndimage
import scipy.constants
import warnings

import logging
logger = logging.getLogger('NuRadioReco.trace_utilities')

conversion_factor_integrated_signal = scipy.constants.c * scipy.constants.epsilon_0 * units.joule / units.s / units.volt ** 2

# see Phys. Rev. D DOI: 10.1103/PhysRevD.93.122005
# to convert V**2/m**2 * s -> J/m**2 -> eV/m**2


def get_efield_antenna_factor(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.get_efield_antenna_factor`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("get_efield_antenna_factor is moved to NuRadioReco.utilities.signal_processing.get_efield_antenna_factor", DeprecationWarning)
    return signal_processing.get_efield_antenna_factor(*args, **kwargs)


def get_channel_voltage_from_efield(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.get_channel_voltage_from_efield`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("get_channel_voltage_from_efield is moved to NuRadioReco.utilities.signal_processing.get_channel_voltage_from_efield", DeprecationWarning)
    return signal_processing.get_channel_voltage_from_efield(*args, **kwargs)

def upsampling_fir(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.upsampling_fir`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("upsampling_fir is moved to NuRadioReco.utilities.signal_processing.upsampling_fir", DeprecationWarning)
    return signal_processing.upsampling_fir(*args, **kwargs)


def butterworth_filter_trace(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.butterworth_filter_trace`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("butterworth_filter_trace is moved to NuRadioReco.utilities.signal_processing.butterworth_filter_trace", DeprecationWarning)
    return signal_processing.butterworth_filter_trace(*args, **kwargs)


def apply_butterworth(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.apply_butterworth`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("apply_butterworth is moved to NuRadioReco.utilities.signal_processing.apply_butterworth", DeprecationWarning)
    return signal_processing.apply_butterworth(*args, **kwargs)


def delay_trace(*args, **kwargs):
    """
    **DeprecationWarning**: This function has moved to `NuRadioReco.utilities.signal_processing.delay_trace`.
    """
    from NuRadioReco.utilities import signal_processing  # lazy: avoids circular import
    warnings.warn("delay_trace is moved to NuRadioReco.utilities.signal_processing.delay_trace", DeprecationWarning)
    return signal_processing.delay_trace(*args, **kwargs)


def get_electric_field_energy_fluence(
        electric_field_trace, times, signal_window_mask=None, noise_window_mask=None,
        return_uncertainty=False, method="noise_subtraction", estimator_kwargs={}):
    """
    Returns the energy fluence of each component of a 3-dimensional electric field trace.

    Parameters
    ----------
    electric_field_trace : numpy.ndarray
        The electric field trace to calculate the energy fluence for
    times : numpy.ndarray
        The time grid for the electric field trace
    signal_window_mask : numpy.ndarray (optional)
        A boolean mask that selects the signal window in which the energy fluence is calculated
    noise_window_mask : numpy.ndarray (optional)
        A boolean mask that selects the noise window. Only used if method is "noise_subtraction"
    return_uncertainty : bool (optional)
        If True, the uncertainty of the energy fluence is returned
    method : str (optional)
        The method to use for the energy fluence calculation.
        Can be either "noise_subtraction" or "rice".
        The Rice distribution method implementation is based on the code published by S. Martinelli et al.: https://arxiv.org/abs/2407.18654

    Returns
    -------
    signal_energy_fluence : numpy.ndarray
        The energy fluence of each component of the electric field trace
    signal_energy_fluence_error : numpy.ndarray
        The uncertainty of the energy fluences. Only returned if return_uncertainty is True

    Other Parameters
    ----------------
    estimator_kwargs : dict (optional)
        Additional keyword arguments passed to ``_get_noise_fluence_estimators`` and ``_get_signal_fluence_estimators`` functions.
        Only used if method is "rice".

    """

    dt = times[1] - times[0]

    if method == "noise_subtraction":
        if signal_window_mask is None:
            f_signal = np.sum(electric_field_trace ** 2, axis=1)
        else:
            f_signal = np.sum(electric_field_trace[:, signal_window_mask] ** 2, axis=1)

        if noise_window_mask is not None and np.sum(noise_window_mask) > 0:
            f_noise = np.sum(electric_field_trace[:, noise_window_mask] ** 2, axis=1)
            f_signal -= f_noise * np.sum(signal_window_mask) / np.sum(noise_window_mask)
            f_signal[f_signal < 0] = 0

            # calculate RMS noise for error estimation
            RMSNoise = np.sqrt(np.mean(electric_field_trace[:, noise_window_mask] ** 2, axis=1))
        else:
            RMSNoise = None

        signal_energy_fluence = f_signal * dt * conversion_factor_integrated_signal

        # calculate error if RMSNoise is known:
        if RMSNoise is not None and return_uncertainty:
            signal_window_duration = sum(signal_window_mask) * dt if signal_window_mask is not None else len(times) * dt
            signal_energy_fluence_error = (4 * np.abs(signal_energy_fluence / conversion_factor_integrated_signal) * RMSNoise ** 2 * dt + 2 * signal_window_duration * RMSNoise ** 4 * dt) ** 0.5  * conversion_factor_integrated_signal
        else:
            signal_energy_fluence_error = np.zeros(3)
    
    elif method.lower() == "rice":
        signal_energy_fluence = np.zeros(len(electric_field_trace))
        signal_energy_fluence_error = np.zeros(len(electric_field_trace))
        for i_pol in range(len(electric_field_trace)):
            noise_estimators, frequencies_window = _get_noise_fluence_estimators(
                trace = electric_field_trace[i_pol, :],
                times = times,
                signal_window_mask = signal_window_mask,
                **estimator_kwargs
                )
            estimators, variances = _get_signal_fluence_estimators(
                trace = electric_field_trace[i_pol, :],
                times = times,
                signal_window_mask = signal_window_mask,
                noise_estimators = noise_estimators,
                **estimator_kwargs
                )

            #sample frequency (after the windowing) in MHz
            delta_f = frequencies_window[1] - frequencies_window[0]

            #get the fluence of the trace summing up the frequency estimators and converting in eV/m^2
            fluence_freq = np.sum(estimators) * delta_f * conversion_factor_integrated_signal

            if estimator_kwargs.get("truncate_negative_estimators") == "after_sum":
                fluence_freq = np.maximum(fluence_freq, 0)

            #get the variance of the trace fluence summing up the frequency variances and converting in (eV/m^2)^2
            fluence_freq_variance = np.sum(variances) * (delta_f * conversion_factor_integrated_signal)**2

            #get the fluence uncertainty as the root square of the variance
            fluence_freq_error = np.sqrt(fluence_freq_variance)

            signal_energy_fluence[i_pol] = fluence_freq
            signal_energy_fluence_error[i_pol] = fluence_freq_error
    else:
        raise NotImplementedError(f"method '{method}' is not implemented, valid options are 'noise_subtraction' or 'rice'.")

    if return_uncertainty:
        return signal_energy_fluence, signal_energy_fluence_error
    else:
        return signal_energy_fluence

      
def _get_noise_fluence_estimators(
        trace, times, signal_window_mask, *,
        spacing_noise_signal=20*units.ns, relative_taper_width=0.142857143,
        use_median_value=False, **kwargs):
    """
    Estimate the noise fluence from the trace.

    Parameters
    ----------
    trace : np.ndarray
        Trace to estimate the noise fluence from.
    times : np.ndarray
        Time grid for the trace.
    signal_window_mask : np.ndarray
        Boolean mask for the signal window.
    spacing_noise_signal : float (optional)
        Spacing between noise windows and signal window. Makes sure no signal leaks into the noise windows. (default: 20 ns,
        which should be enough for most applications, otherwise the signal_window_mask is too small)
    relative_taper_width : float (optional)
        Width of the taper region for the Tukey window relative to the full window length. (default: 0.142857143,
        which corresponds to 1/7 of the window length at each end)
    use_median_value : bool (optional)
        If True, the median of the squared spectra of the noise windows is used as estimator. Otherwise, the mean is used. (default: False)

    Returns
    -------
    estimators : np.ndarray
        Estimators for the noise fluence.
    frequencies_window : np.ndarray
        Frequencies corresponding to the estimators.
    """

    dt = times[1] - times[0]
    n_samples_window = sum(signal_window_mask)
    signal_start = times[signal_window_mask][0] - spacing_noise_signal
    signal_stop = times[signal_window_mask][-1] + spacing_noise_signal
    list_ffts_squared = []

    if signal_start < times[0]:
        signal_start = times[0]
        logger.warning("The signal window overlaps with the start of the trace. The efield pulse may be partialy outside the trace.")
    elif signal_stop > times[-1]:
        logger.warning("The signal window overlaps with the end of the trace. The efield pulse may be partialy outside the trace.")

    #generate Tukey window
    window = scipy.signal.windows.tukey(n_samples_window, relative_taper_width * 2)

    #loop over the trace defining noise windows (excluding the signal window)
    noise_start = times[0]
    while noise_start < times[-1]:

        noise_stop = noise_start + n_samples_window * dt
        if noise_stop > times[-1]:
            break

        elif (noise_stop <= signal_start and noise_start < signal_start) or (noise_stop > signal_stop and noise_start >= signal_stop):

            #clipping the noise window (rounding is needed because noise_stop = noise_start + n_samples_window * dt has numerical uncertainties)
            mask_time = np.all([np.round(times, 5) >= np.round(noise_start, 5), np.round(times, 5) < np.round(noise_stop, 5)], axis=0)
            time_trace_clipped = trace[mask_time]

            #applying the Tukey window
            windowed_trace = time_trace_clipped * window

            #calculating the spectrum and frequencies
            frequencies_window = fft.freqs(n_samples_window, 1/dt)
            spectrum_window = np.abs(fft.time2freq(windowed_trace, 1/dt))

            list_ffts_squared.append(spectrum_window**2)
            noise_start = noise_stop

        elif noise_stop > signal_start and noise_start <= signal_start:
            noise_start = signal_stop

        else:
            logger.error("The noise window does not fulfill any of the conditions. This should not happen.")
            raise RuntimeError("The noise window does not fulfill any of the conditions. This should not happen.")

    list_ffts_squared = np.array(list_ffts_squared, dtype=float)

    if use_median_value:
        #robust estimator in presence of outliers from the noise windows
        estimators = np.median(list_ffts_squared, axis=0) / 1.405 #from chi2 distribution
    else:
        #it works well in presence of small number of outliers
        estimators=np.mean(list_ffts_squared, axis=0)

    return estimators, frequencies_window


def _get_signal_fluence_estimators(
        trace, times, signal_window_mask, noise_estimators, *,
        relative_taper_width=0.142857143, truncate_negative_estimators="before_sum", **kwargs):
    """
    Estimate the signal fluence from the trace.

    Parameters
    ----------
    trace : np.ndarray
        Trace to estimate the signal fluence from.
    times : np.ndarray
        Time grid for the trace.
    signal_window_mask : np.ndarray
        Boolean mask for the signal window.
    noise_estimators : np.ndarray
        Estimators for the noise fluence.
    relative_taper_width : float (optional)
        Width of the taper region for the Tukey window relative to the full window length. (default: 0.142857143,
        which corresponds to 1/7 of the window length at each end)
    truncate_negative_estimators : str (optional)
        If "before_sum", negative estimators are set to zero before summing over frequencies,
        which is consistent with S. Martinelli et al.: https://arxiv.org/abs/2407.18654.
        If "after_sum", negative estimators are set to zero after summing over frequencies. Note
        that this is done in get_electric_field_energy_fluence. (default: "before_sum")

    Returns
    -------
    signal_estimators : np.ndarray
        Estimators for the signal fluence.
    variances : np.ndarray
        Variance of the signal fluence estimators.
    """

    dt = times[1] - times[0]
    n_samples_window = sum(signal_window_mask)
    signal_start = times[signal_window_mask][0]
    signal_stop = times[signal_window_mask][-1] + dt

    #generate Tukey window
    window = scipy.signal.windows.tukey(n_samples_window, relative_taper_width * 2)

    #clipping the signal window around the pulse position
    mask_time = np.all([times >= signal_start, times < signal_stop], axis=0)
    trace_clipped = trace[mask_time]

    #applying the Tukey window
    windowed_trace = trace_clipped * window

    #calculating the spectrum and frequencies
    spectrum_window = np.abs(fft.time2freq(windowed_trace, 1/dt))

    #signal estimator and variance for each frequency bin
    signal_estimators = spectrum_window**2 - noise_estimators
    if truncate_negative_estimators == "before_sum":
        signal_estimators[signal_estimators < 0] = 0
    variances = noise_estimators * (noise_estimators + 2*signal_estimators)

    return signal_estimators, variances


def get_stokes(trace_u, trace_v, window_samples=128, squeeze=True):
    """
    Compute the stokes parameters for electric field traces

    Parameters
    ----------
    trace_u : 1d array (float)
        The u component of the electric field trace
    trace_v : 1d array (float)
        The v component of the electric field trace.
        The two components should have equal lengths,
        and the (u, v) coordinates should be perpendicular.
        Common choices are (theta, phi) or (vxB, vxvxB)
    window_samples : int | None, default: 128
        If not None, return a running average
        of the stokes parameters over ``window_samples``.
        If None, compute the stokes parameters over the
        whole trace (equivalent to ``window_samples=len(trace_u)``).
    squeeze : bool, default: True
        Only relevant if ``window_samples=None``. Squeezes
        out the second axis (which has a length of one)
        and returns an array of shape (4,)

    Returns
    -------
    stokes : 2d array of floats
        The stokes parameters I, Q, U, V. The shape of
        the returned array is ``(4, len(trace_u) - window_samples +1)``,
        i.e. stokes[0] returns the I parameter,
        stokes[1] corresponds to Q, and so on.

    Examples
    --------
    For an electric field defined in (eR, eTheta, ePhi) components,
    the stokes parameters can be given simply by:

    .. code-block::

        get_stokes(electric_field.get_trace()[1], electric_field.get_trace()[2])

    To instead get the stokes parameters in vxB and vxvxB, we need to first obtain
    the appropriate electric field components

    .. code-block::

        cs = radiotools.coordinatesystems.cstrafo(zenith, azimuth, magnetic_field_vector)

        efield_trace_vxB_vxvxB = cs.transform_to_vxB_vxvxB(
            cs.transform_from_onsky_to_ground(efield.get_trace())
        )

    """

    assert len(trace_u) == len(trace_v)
    h1 = scipy.signal.hilbert(trace_u)
    h2 = scipy.signal.hilbert(trace_v)
    stokes_i = np.abs(h1)**2 + np.abs(h2)**2
    stokes_q = np.abs(h1)**2 - np.abs(h2)**2
    uv = 2 * h1 * np.conjugate(h2)
    stokes_u = np.real(uv)
    stokes_v = np.imag(uv)
    stokes = np.array([stokes_i, stokes_q, stokes_u, stokes_v])
    if window_samples == 1: # no need to average
        return stokes
    elif window_samples is None:
        window_samples = len(h1)

    stokes = np.asarray([
        scipy.signal.convolve(i, np.ones(window_samples), mode='valid') for i in stokes
    ])
    stokes /= window_samples

    if squeeze:
        return np.squeeze(stokes)

    return stokes


def peak_to_peak_amplitudes(trace, coincidence_window_size):
    """
    Calculates all local peak to peak amplitudes of a given trace.

    Parameters
    ----------
    trace: array of floats
        Array containing the trace (or a 2D array of traces, one per row)
    coincidence_window_size: int
        Length along which to calculate minimum

    Returns
    -------
    amplitudes: array of floats (same shape as the input trace)
        Local peak to peak amplitudes
    """
    amplitudes = scipy.ndimage.maximum_filter1d(trace, coincidence_window_size) - scipy.ndimage.minimum_filter1d(trace, coincidence_window_size)
    return amplitudes


def get_split_trace_noise_RMS(trace, segments=4, lowest=2):
    """
    Calculates the noise root mean square (RMS) of a given trace.

    This method splits the trace into segments,
    then calculates the RMS of each segment,
    and then takes the mean of the lowest few segemts' RMS values.

    Parameters
    ----------
    trace: array of floats
        Array containing the trace (or a 2D array of traces, one per row)
    segments: int
        Amount of segments to cut the trace int
    lowest: int
        Amount of lowest segment rms values to use when calculating the mean RMS end result

    Returns
    -------
    noise_root_mean_square: float or array of floats
        The mean of the lowest few segments' RMS values (one value per row for 2D input)
    """
    rms_of_splits = np.array([np.std(split, axis=-1) for split in np.array_split(trace, segments, axis=-1)])
    ordered_rmss = np.sort(rms_of_splits, axis=0)
    noise_root_mean_square = np.mean(ordered_rmss[:lowest], axis=0)

    return noise_root_mean_square


def get_signal_to_noise_ratio(trace, noise_rms, window_size=3):
    """
    Computes the Signal to Noise Ratio (SNR) of a given trace.

    The signal to noise ratio is calculated as the peak to peak amplitude
    within a given window size divided by twice the noise root mean square (RMS).

    Parameters
    ----------
    trace : array of floats
        Trace of a waveform
    noise_rms: float
        Noise root mean square (RMS)
    window_size: int
        Coincidence window size (default: 3)

    Returns
    -------
    signal_to_noise_ratio: float
        Signal to Noise Ratio (SNR) value
    """
    if not window_size >= 2:
        logger.error(f"Window size must be greater-equal 2 (but is {window_size})")
        raise ValueError(f"Window size must be greater-equal 2 (but is {window_size})")

    p2p = np.amax(peak_to_peak_amplitudes(trace, window_size))
    signal_to_noise_ratio = p2p / (2 * noise_rms)

    return signal_to_noise_ratio


def get_root_power_ratio(trace, times, noise_rms, window=25 * units.ns):
    """
    Computes the Root Power Ratio (RPR) of a given trace.

    It compares the peak signal strength to the baseline noise.
    The waveform’s power is smoothed using a sliding window (25 ns by default),
    and the square root of this smoothed power gives the rolling root power.
    The RPR is the maximum root power divided by the noise RMS

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform (or a 2D array of traces, one per row, with a common sampling rate)
    times: array of floats
        Times of a waveform (1D, shared by all rows for 2D input)
    noise_rms: float or array of floats
        noise root mean square (RMS) (one value per row for 2D input)
    window: float, default 25 ns
        Length of the sliding window over which the power is averaged, with time units

    Returns
    -------
    root_power_ratio: float or array of floats
        Root Power Ratio (RPR) value (inf where the noise RMS is zero)
    """

    # Convert the window length to a number of samples
    dt = times[1] - times[0]
    sum_win_idx = int(np.round(window / dt))
    if sum_win_idx < 1:
        raise ValueError(f"Window of {window / units.ns:.3g} ns is shorter than half a sample ({dt / units.ns:.3g} ns).")

    # Clip at 0: the running mean can come out slightly negative (rounding) where the trace is exactly zero
    smoothed_power = scipy.ndimage.uniform_filter1d(trace ** 2, size=sum_win_idx, axis=-1, mode='constant')
    smoothed_root_power = np.sqrt(np.maximum(smoothed_power, 0))
    max_val = np.max(smoothed_root_power, axis=-1)

    with np.errstate(divide='ignore', invalid='ignore'):
        root_power_ratio = np.where(noise_rms == 0, np.inf, max_val / noise_rms)

    return root_power_ratio[()]  # [()] turns a 0-d array into a scalar


def get_hilbert_envelope(trace):
    """
    Applies the Hilbert Tranform to a given waveform trace,
    then it will give us an envelope trace.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform

    Returns
    -------
    envelope: array of floats
        Hilbert envelope of the waveform trace
    """
    # Get the Hilbert envelope of the waveform trace
    envelope = np.abs(scipy.signal.hilbert(trace))
    return envelope


def get_impulsivity(trace, envelope=None):
    """
    Calculates the impulsivity of a signal (trace).

    The impulsivity is a measure of how impulsive a signal is.
    This function computes the impulsivity of a trace by first performing the Hilbert Transform
    to obtain an analytic signal (Hilbert envelope) and then determining the
    cumulative distribution function (CDF) of the square of the sorted envelope values i.e. power values based on their
    closeness to the maximum value. The average of the CDF is then scaled and returned
    as the impulsivity value, 2 * mean(CDF) - 1, in [-1, 1]: 1 for all power in the maximum sample,
    about 0 for power spread evenly over the trace, negative for less power near the envelope maximum
    than an even spread would put there.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform (or a 2D array of traces, one per row)
    envelope: array of floats, optional
        Hilbert envelope of the trace, if already available (avoids recomputing it)

    Returns
    -------
    impulsivity: float or array of floats
        Impulsivity of the signal, between -1 and 1 (one value per row for 2D input)
    """

    if envelope is None:
        envelope = get_hilbert_envelope(trace)

    cdf = _power_cdf(envelope)
    impulsivity = np.mean(cdf, axis=-1) * 2.0 - 1.0

    return impulsivity


def _power_cdf(envelope):
    """
    Cumulative power fraction of the envelope samples, sorted by their distance to the envelope maximum
    (the CDF of `get_impulsivity`): ``cdf[k - 1]`` is the fraction of the total power (envelope**2) in
    the k samples closest to the maximum (both sides together).
    """
    maxv = np.argmax(envelope, axis=-1, keepdims=True)
    distance_to_max = np.abs(np.arange(envelope.shape[-1]) - maxv)
    # sort by index distance to the maximum, ties (left and right of the maximum) are ordered by
    # envelope value (high to low): the envelope scaled to [0, 0.5] only shifts the (integer)
    # distance by less than 1 (a single argsort is ~4x faster than a lexsort)
    sort_key = distance_to_max - envelope / (2 * np.max(envelope, axis=-1, keepdims=True))
    order = np.argsort(sort_key, axis=-1)
    sorted_envelope = np.take_along_axis(envelope, order, axis=-1)
    cdf = np.cumsum(sorted_envelope ** 2, axis=-1)
    return cdf / cdf[..., -1:]


def get_power_widths(trace, sampling_rate, fractions=(0.1, 0.3, 0.5), envelope=None):
    """
    Width of the signal around the envelope maximum from the power excess of `get_impulsivity`.

    With the samples sorted by distance to the envelope maximum (both sides together) and
    ``CDF_k`` the fraction of the total power in the k closest samples, the power excess
    ``Δ_k = CDF_k - k / N`` is the power concentrated closer to the maximum than an even spread
    over the N samples of the trace would put there; its maximum D is the total excess. The width
    for a fraction q is the first k with ``Δ_k >= q D``, interpolated linearly between k - 1
    and k (``Δ_0 = 0``) to the crossing of q D, divided by the sampling rate: the q-quantile of
    the excess power in time, not limited to whole samples. It needs a signal: for noise, D is
    small and the widths are random.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform (or a 2D array of traces, one per row)
    sampling_rate: float
        Sampling rate of the trace
    fractions: list of floats, default (0.1, 0.3, 0.5)
        Fractions q of the power excess D
    envelope: array of floats, optional
        Hilbert envelope of the trace, if already available (avoids recomputing it)

    Returns
    -------
    widths: dict of float or array of floats
        Width (with time units) per fraction (one value per row for 2D input; nan for a trace
        without power or with a flat envelope, D = 0)
    """
    if envelope is None:
        envelope = get_hilbert_envelope(trace)

    cdf = _power_cdf(envelope)
    n_samples = cdf.shape[-1]
    excess = cdf - np.arange(1, n_samples + 1) / n_samples
    total_excess = np.max(excess, axis=-1, keepdims=True)
    # excess[..., k] is Δ_k, with Δ_0 = 0 (no samples, no excess) as the start of the interpolation
    excess = np.concatenate([np.zeros_like(total_excess), excess], axis=-1)
    step = np.diff(excess, axis=-1)  # step[..., k - 1] = Δ_k - Δ_{k-1}

    widths = {}
    for fraction in fractions:
        threshold = fraction * total_excess
        # first k >= 1 where the excess reaches the threshold (argmax of a boolean: first True)
        k = np.argmax(excess[..., 1:] >= threshold, axis=-1) + 1
        # linear interpolation in the interval [j, j + 1] = [k - 1, k] of the crossing: the excess
        # rises from Δ_j by step_j there; 0 / 0 (D = 0 or a trace without power) gives nan
        j = k[..., None] - 1  # take_along_axis needs the index as (..., 1)
        excess_j = np.take_along_axis(excess, j, axis=-1)
        step_j = np.take_along_axis(step, j, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            n_crossing = (j + (threshold - excess_j) / step_j)[..., 0]
        width = n_crossing / sampling_rate
        widths[float(fraction)] = width[()]  # [()] turns a 0-d array into a scalar

    return widths


def get_coherent_lags(trace_set, ref_trace, use_envelope = False, ref_window = None):
    """
    Finds the lags which align a set of traces with a reference trace (or template).

    For each trace, the lag is the maximum of its (linear, i.e., zero-padded) cross correlation
    with the reference trace: ``np.roll(trace, lag)`` aligns the trace with the reference trace.
    The traces may have another length than the reference trace.
    A constant trace (or a constant reference trace) has no defined lag: it gets lag 0 and correlation 0.
    Used by `get_coherent_sum`.

    Parameters
    ----------
    trace_set: 2-D array of floats
        Traces to align (all of the same length)
    ref_trace: 1-D array of floats
        Reference trace
    use_envelope: bool
        If True, correlate the Hilbert envelopes instead of the traces (default: False)
    ref_window: tuple of (int, int) or None
        ``(start, stop)`` sample indices (half-open) of the reference trace used for the
        cross correlation. The processed reference trace is set to zero outside this window,
        i.e., only this part of the reference contributes to the correlation.
        If None (default), the full reference trace is used.

    Returns
    -------
    lags: 1-D array of int
        Lag (in samples) of each trace of ``trace_set``
    correlations: 1-D array of floats
        Pearson-like correlation coefficient (in [-1, 1]) at the selected lag, computed between the
        (processed) reference trace within ``ref_window`` and the overlapping part of the shifted
        (not rolled) trace.
    """
    # Normalize: subtract mean, divide by std (z-score); a constant trace becomes zero (correlation 0)
    def process(trace):
        if use_envelope:
            trace = get_hilbert_envelope(trace)
        centered = trace - np.mean(trace, axis=-1, keepdims=True)
        std = np.std(trace, axis=-1, keepdims=True)
        return np.divide(centered, std, out=np.zeros_like(centered, dtype=float), where=std > 0)

    n_ref = len(ref_trace)
    if not len(trace_set):
        return np.zeros(0, dtype=int), np.zeros(0)
    ref_processed = process(ref_trace)

    window_mask = np.ones(n_ref, dtype=bool)
    if ref_window is not None:
        window_mask[:] = False
        window_mask[slice(*ref_window)] = True
        if not np.any(window_mask):
            raise ValueError(f"ref_window {ref_window} (in samples) contains no sample.")
        ref_processed = np.where(window_mask, ref_processed, 0)

    trace_set = np.stack(trace_set)  # Make sure it's 2D
    traces_processed = process(trace_set)
    n_samples = trace_set.shape[-1]
    constant = (np.ptp(trace_set, axis=-1) == 0) | (np.ptp(ref_trace) == 0)

    lag_array = scipy.signal.correlation_lags(n_ref, n_samples, mode='full')

    lags = np.zeros(len(trace_set), dtype=int)
    correlations = np.zeros(len(trace_set))
    for i in range(len(trace_set)):
        if not constant[i]:
            corr = scipy.signal.correlate(ref_processed, traces_processed[i], mode='full') / n_samples
            lags[i] = lag_array[np.argmax(corr)]

        # Normalize over the overlap (zero-filled shift onto the reference samples, as in the correlation)
        shifted = _shift_onto(traces_processed[i], lags[i], n_ref)
        shifted[~window_mask] = 0
        norm = np.sqrt(np.sum(ref_processed ** 2) * np.sum(shifted ** 2))
        correlations[i] = np.sum(ref_processed * shifted) / norm if norm > 0 else 0.

    return lags, correlations


def _shift_onto(trace, lag, n_out):
    """ Returns ``out`` of length ``n_out`` with ``out[n] = trace[n - lag]`` where defined, else 0 (no wrap-around) """
    out = np.zeros(n_out, dtype=np.result_type(trace))
    start, stop = max(0, lag), min(n_out, len(trace) + lag)
    if start < stop:
        out[start:stop] = trace[start - lag:stop - lag]
    return out


def get_coherent_sum(trace_set, ref_trace, use_envelope = False, ref_window = None,
                     crop_to_overlap = False, return_lags = False, return_correlations = False):
    """
    Generates the coherently-summed waveform (CSW) of a sets of traces.

    This function finds the correlation between each trace from a set and the reference trace
    (see `get_coherent_lags`), then shifts all traces to align with the reference trace,
    and then add them up to get the CSW.

    The cross correlation is linear, i.e., the traces are zero-padded (``scipy.signal.correlate``
    with ``mode='full'``): at a lag ``L`` only the ``N - |L|`` overlapping samples contribute.
    The summation, however, uses circular shifts (``np.roll``) by default: the first/last ``|L|``
    samples of an aligned trace are wrapped around from the other end of the trace and do not
    correspond to the alignment found by the correlation. Use ``crop_to_overlap=True`` to avoid this.

    Parameters
    ----------
    trace_set: 2-D array of floats
        Traces of multiple channel waveforms without the reference trace
        (of the same length as the reference trace)
    ref_trace: 1-D array of floats
        Trace of the reference channel
    use_envelope, ref_window:
        See `get_coherent_lags`
    crop_to_overlap: bool
        If False (default), traces are rolled (circular shift, see above) and the CSW has the
        same length as the input traces. If True, traces are shifted with zero filling (consistent
        with the correlation) and the CSW is cropped to the samples covered by all traces, i.e.,
        to the reference-trace sample indices ``[max(0, max(lags)), N + min(0, min(lags)))``.
        If this range has an odd length, its last sample is dropped (traces in NuRadioReco must have
        an even number of samples). The length of the CSW then depends on the lags.
    return_lags: bool
        If True, also return the lags (default: False)
    return_correlations: bool
        If True, also return the correlation coefficients (default: False)

    Returns
    -------
    sum_trace: 1-D array of floats
        CSW of the set of traces (cropped if ``crop_to_overlap``)
    lags: 1-D array of int
        Only if ``return_lags``: lag (in samples) by which each trace of ``trace_set`` was shifted
        to align with the reference trace (``np.roll(trace, lag)`` without ``crop_to_overlap``).
    correlations: 1-D array of floats
        Only if ``return_correlations``: see `get_coherent_lags`

    Notes
    -----
    The returned objects are ``sum_trace``, then ``lags``, then ``correlations``
    (the latter two only if requested).
    """
    n_samples = len(ref_trace)
    trace_set = np.stack(trace_set) if len(trace_set) else np.zeros((0, n_samples))  # Make sure it's 2D
    if trace_set.shape[-1] != n_samples:
        raise ValueError(f"The traces have {trace_set.shape[-1]} samples, the reference trace {n_samples}.")

    lags, correlations = get_coherent_lags(
        trace_set, ref_trace, use_envelope, ref_window=ref_window)

    sum_trace = np.copy(ref_trace)
    for trace, lag in zip(trace_set, lags):
        if crop_to_overlap:
            sum_trace += _shift_onto(trace, lag, n_samples)
        else:
            sum_trace += np.roll(trace, lag)

    if crop_to_overlap:
        start, stop = lags.max(initial=0), n_samples + lags.min(initial=0)
        stop -= (stop - start) % 2  # keep an even number of samples (required by BaseTrace)
        if start >= stop:
            raise ValueError(f"No sample is covered by all traces (lags: {lags} samples).")
        sum_trace = sum_trace[start:stop]

    # return only sum-trace or sum_trace + extras
    extras = [x for x, ret in ((lags, return_lags), (correlations, return_correlations)) if ret]
    return (sum_trace, *extras) if extras else sum_trace


def get_entropy(trace, n_hist_bins = 50):
    """
    Calculates the shannon entropy (randomness measurement) of a trace.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform
    n_hist_bins: int
        Number of bins for the histogram (default: 50)

    Returns
    -------
    entropy: float
        Shannon entropy of the signal (trace)
    """

    # Step 1: Discretize the signal into bins
    # If density = True, the result is the value of the probability density function at the bin,
    # normalized such that the integral over the range is 1.
    hist, bin_edges = np.histogram(trace, bins = n_hist_bins, density = True)

    # Step 2: Calculate the probability distribution (normalized)
    probabilities = hist / np.sum(hist)

    # Step 3: Calculate Shannon Entropy
    # Using base = 2 for entropy in bits
    # Same as scipy.stats.entropy, which is not used as its input handling costs ~20x more than the computation
    nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(nonzero * np.log2(nonzero))

    return entropy


def get_kurtosis(trace):
    """
    Calculates the kurtosis (tailedness) of a trace.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform (or a 2D array of traces, one per row)

    Returns
    -------
    kurtosis: float or array of floats
        Kurtosis of the signal (trace) (one value per row for 2D input)
    """
    # Same as scipy.stats.kurtosis (Fisher, biased), which is not used as its input handling costs ~7x more than
    # the computation
    deviation = trace - np.mean(trace, axis=-1, keepdims=True)
    m2 = np.mean(deviation ** 2, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        kurtosis = np.where(m2 > 0, np.mean(deviation ** 4, axis=-1) / m2 ** 2 - 3.0, np.nan)
    return kurtosis[()]  # [()] turns a 0-d array into a scalar


def _band_mask(freqs, band):
    """ Returns boolean array (mask), takes frequency vector and lower and upper freqeuncy bound (tuple) """
    return (freqs >= band[0]) & (freqs < band[1])


def get_band_energy_ratio(freqs, spec, target_band, ref_band, normalize_bandwidth=True, log=False):
    """
    Ratio of the spectral energy in a target band to that in a reference band.

    ``|spec|**2`` is an energy spectral density (see `NuRadioReco.utilities.fft`); the trace
    length cancels in the ratio.

    Parameters
    ----------
    freqs: array of floats
        Frequencies of the (rfft) spectrum
    spec: array of complex
        One-sided frequency spectrum (1-d)
    target_band, ref_band: tuple of floats
        (f_min, f_max) of the bands; lower edge inclusive, upper edge exclusive
    normalize_bandwidth: bool
        If True, use the mean spectral density per band, i.e. a flat spectrum gives 1.
        If False, use the integrated band energies, i.e. a flat spectrum gives
        the ratio of the band widths.
    log: bool
        If True, return log10 of the ratio.

    Returns
    -------
    ratio: float
        NaN if a band contains no frequency bin; inf (NaN if also the target energy is zero)
        if the reference energy is zero.
    """
    esd = np.abs(spec) ** 2
    mask_target = _band_mask(freqs, target_band)
    mask_ref = _band_mask(freqs, ref_band)
    if not (mask_target.any() and mask_ref.any()):
        logger.warning("Band %s or %s contains no frequency bin, returning NaN.", target_band, ref_band)
        return np.nan

    e_target = np.sum(esd[mask_target])
    e_ref = np.sum(esd[mask_ref])
    if normalize_bandwidth:
        e_target = e_target / mask_target.sum()
        e_ref = e_ref / mask_ref.sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = e_target / e_ref
        return np.log10(ratio) if log else ratio


def get_spectral_energy_quantile_frequency(freqs, spec, quantile=0.5, band=None):
    """
    Frequency below which a given fraction of the spectral energy lies (0.5: median frequency).

    The cumulative energy is linearly interpolated between frequency bins. The DC bin is excluded.

    Parameters
    ----------
    freqs: array of floats
        Frequencies of the (rfft) spectrum
    spec: array of complex
        One-sided frequency spectrum (1-d)
    quantile: float
        Fraction of the energy in (0, 1)
    band: tuple of floats or None
        (f_min, f_max) restricting the calculation to a band. Default: full spectrum

    Returns
    -------
    frequency: float
        NaN if the selected energy is zero or no bin is selected.
    """
    mask = freqs > 0
    if band is not None:
        mask &= _band_mask(freqs, band)
    esd = np.abs(spec[mask]) ** 2
    if not mask.any() or esd.sum() == 0:
        return np.nan

    cumulative = np.cumsum(esd) / esd.sum()
    return np.interp(quantile, cumulative, freqs[mask])


def get_spectral_centroid(freqs, spec, band=None):
    """
    Energy-weighted mean frequency, sum(f * |spec|**2) / sum(|spec|**2). The DC bin is excluded.

    More sensitive to spectral tails than the median frequency
    (`get_spectral_energy_quantile_frequency`).

    Parameters
    ----------
    freqs: array of floats
        Frequencies of the (rfft) spectrum
    spec: array of complex
        One-sided frequency spectrum (1-d)
    band: tuple of floats or None
        (f_min, f_max) restricting the calculation to a band. Default: full spectrum

    Returns
    -------
    centroid: float
        NaN if the selected energy is zero or no bin is selected.
    """
    mask = freqs > 0
    if band is not None:
        mask &= _band_mask(freqs, band)
    esd = np.abs(spec[mask]) ** 2
    if not mask.any() or esd.sum() == 0:
        return np.nan

    return np.sum(freqs[mask] * esd) / esd.sum()


def get_teager_kaiser_energy(trace):
    """
    Uses the Teager-Kaiser Energy Operator (TKEO) on a trace.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform

    Returns
    -------
    np.abs(tkeo): array of floats
        TKEO of the input trace
    """
    tkeo = np.zeros_like(trace)
    tkeo[1:-1] = trace[1:-1]**2 - trace[0:-2] * trace[2:]

    return np.abs(tkeo)


def is_NAN_or_INF(trace):
    """
    To see if a trace has any NAN or INF.

    If there's any NAN or any INF,
    this function will tell us how many points of NAN and INF there are.

    Parameters
    ----------
    trace: array of floats
        Trace of a waveform

    Returns
    -------
    is_bad_trace: bool
        True if there's any or False if the trace doesn't have any unreadable point
    npoints_NAN: int
        Number of NAN points
    npoints_INF: int
        Number of INF points
    """
    is_bad_trace = False

    trace = np.array(trace)

    npoints_NAN = len(np.argwhere(np.isnan(trace)))
    npoints_INF = len(np.argwhere(np.isinf(trace)))

    if npoints_NAN or npoints_INF:
        is_bad_trace = True

    return is_bad_trace, npoints_NAN, npoints_INF


def get_variable_window_size_correlation(data_trace, template_trace, window_size, sampling_rate=3.2*units.GHz, return_time_difference=False, debug=False):
    """
    Calculate the correlation between two traces using a variable window size and matrix multiplication

    Parameters
    ----------
    data_trace: array
        full trace of the data event
    template_trace: array
        full trace of the template
    window_size: float
        Size of the template window in nanoseconds
    sampling_rate: float
        sampling rate of the data and template trace
    return_time_difference: boolean
        if true, the time difference (for the maximal correlation value) between the starting of the data
        trace and the starting of the (cut) template trace is returned (returned time is in units.ns)
    debug: boolean
        if true, debug plots are created

    Returns
    -------
    correlation : array of floats
    time_diff : float, optional
        The time difference of the maximal correlation value. Returned only if ``return_time_difference==True``
    """
    # preparing the traces
    data_trace = np.asarray(data_trace, dtype=float)
    template_trace = np.asarray(template_trace, dtype=float)

    # create the template window
    window_steps = int(window_size * sampling_rate)

    max_amp = np.max(abs(template_trace))
    max_amp_i = np.where(abs(template_trace) == max_amp)[0][0]
    lower_bound = int(max_amp_i - window_steps / 3)
    upper_bound = int(max_amp_i + 2 * window_steps / 3)
    template_trace = template_trace[lower_bound:upper_bound]

    # zero padding on the data trace
    data_trace = np.append(np.zeros(len(template_trace) - 1), data_trace)
    data_trace = np.append(data_trace, np.zeros(len(template_trace) - 1))

    if debug:
        plot_data_trace = data_trace.copy()

    # only calculate the correlation of the part of the trace where at least 10% of the maximum is visible (fastens the calculation)
    max_amp_data = np.max(abs(data_trace))
    help_val = np.where(abs(data_trace) >= 0.1 * max_amp_data)[0]
    lower_bound_data = help_val[0] - (len(template_trace) - 1)
    upper_bound_data = help_val[len(help_val) - 1] + (len(template_trace) - 1)
    data_trace = data_trace[lower_bound_data:upper_bound_data]

    # run the correlation using matrix multiplication
    dataMatrix = np.lib.stride_tricks.sliding_window_view(data_trace, len(template_trace))
    corr_numerator = dataMatrix.dot(template_trace)
    norm_dataMatrix = np.linalg.norm(dataMatrix, axis=1)
    norm_template_trace = np.linalg.norm(template_trace)
    corr_denominator = norm_dataMatrix * norm_template_trace
    correlation = corr_numerator / corr_denominator

    max_correlation = np.max(abs(correlation))
    max_corr_i = np.where(abs(np.asarray(correlation)) == max_correlation)[0][0]

    if return_time_difference:
        # calculate the time difference between the beginning of the template and data trace for the largest correlation value
        # time difference is given in ns
        time_diff = (max_corr_i + (lower_bound_data - len(template_trace))) / sampling_rate

    logger.debug('max correlation: {}'.format(max_correlation))
    if return_time_difference:
        logger.debug('time difference: {:.2f} ns'.format(time_diff))

    if debug:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2)
        axs[0].plot(correlation)
        axs[0].plot(np.array([np.where(abs(correlation) == max(abs(correlation)))[0][0]]), np.array([max_correlation]), marker="x", markersize=12, color='tab:red')
        axs[0].set_ylim(-1.1, 1.1)
        axs[0].set_ylabel(r"$\chi$")
        axs[0].set_xlabel('N')
        axs[1].plot(plot_data_trace, label='complete data trace')
        x_data = np.arange(0, len(data_trace), 1)
        x_data = x_data + lower_bound_data
        axs[1].plot(x_data, data_trace, label='scanned data trace')
        x_template = np.arange(0, len(template_trace), 1)
        x_template = x_template + max_corr_i + lower_bound_data
        axs[1].plot(x_template, template_trace, label='template')
        axs[1].set_xlabel('time')
        axs[1].set_ylabel('amplitude')
        axs[1].legend()
        fig.savefig('debug_plots_get_variable_window_size_correlation.png')

    if return_time_difference:
        return correlation, time_diff
    else:
        return correlation
