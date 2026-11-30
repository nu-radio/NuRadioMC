from NuRadioReco.framework.parameters import stationParametersRNOG as stpRNOG

from NuRadioReco.modules.base.module import register_run
from NuRadioReco.utilities import trace_utilities, units

import matplotlib
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

import logging
logger = logging.getLogger('NuRadioReco.RNO_G.stationCoherentlySummedWaveforms')


class stationCoherentlySummedWaveforms:
    """
    Generates a coherently-summed waveform (CSW) and calculates its signal-to-noise-ratio (SNR).

    When multiple waveforms and a referance waveform are given,
    one can find the cross correlation between each waveform and the referance waveform,
    then each waveform will be rolled to line up the signal position with the referance
    based on the time lag when both waveforms are most correlated,
    and then all waveforms including the reference will be summed up
    to become a coherently-summed waveform (CSW).
    Thermal noise is random so it scales with the square root of added waveforms while coherent signals
    will added up linearly. Once summed the CSW is treated as a regular waveform and different analysis variables
    are calculated.
    """

    def __init__(self):
        """(Unused)"""
        pass

    def begin(self, coincidence_window_size=6 * units.ns, pad_length=500, channel_ids=[0, 1, 2, 3],
              ref_time_window=None, crop_to_overlap=False, lag_channel_ids=None, lag_template="sum",
              power_width_fractions=(0.1, 0.3, 0.5),
              root_power_ratio_windows=(5 * units.ns, 10 * units.ns, 25 * units.ns)):
        """
        Parameters
        ----------
        coincidence_window_size: float (default: 6 * units.ns)
            Window size used for calculating the maximum peak to peak amplitude in nanoseconds

        pad_length: int (default: 500)
            Padding length used for calculating the coherent sum

        channel_ids: array of int (default: [0, 1, 2, 3])
            Channels which are summed (and for which time lags are calculated). A channel with a constant
            trace (e.g. not read out) raises a ValueError in ``run``.

        ref_time_window: tuple of (float, float) or None (default: None)
            ``(start, stop)`` time window of the reference channel used for the cross correlation,
            in units of time and relative to the trace start of the reference channel (i.e., ``(0, 100 * units.ns)``
            are the first 100 ns of the trace). Only this part of the reference trace contributes to the
            correlation. If None, the full reference trace is used.

        crop_to_overlap: bool (default: False)
            If False, traces are aligned with circular shifts (``np.roll``), i.e., samples shifted out
            at one end re-enter at the other (the cross correlation itself uses zero padding).
            If True, traces are shifted with zero filling and the coherent sum is cropped to the
            samples covered by all channels. See `NuRadioReco.utilities.trace_utilities.get_coherent_sum`.

        lag_channel_ids: array of int or None (default: None)
            Additional channels for which only the time lags (and correlations) are calculated:
            they are not part of the coherent sum, i.e., do not change its SNR, impulsivity, etc.
            Must not overlap with ``channel_ids``.

        lag_template: str (default: "sum")
            Template onto which the channels of ``lag_channel_ids`` are correlated: "sum" (the coherently-summed
            waveform, aligned with the reference channel) or "ref_channel" (the trace of the reference channel).

        power_width_fractions: list of floats (default: (0.1, 0.3, 0.5))
            Fractions of the power excess for the widths of the coherently summed waveform
            (``coherent_power_widths``), see `NuRadioReco.utilities.trace_utilities.get_power_widths`.

        root_power_ratio_windows: list of floats (default: (5 * units.ns, 10 * units.ns, 25 * units.ns))
            Lengths of the sliding window over which the power of the coherently summed waveform is averaged
            for its root power ratio (``coherent_root_power_ratio``, one value per window), see
            `NuRadioReco.utilities.trace_utilities.get_root_power_ratio`.
        """
        if lag_template not in ("sum", "ref_channel"):
            raise ValueError(f"lag_template must be 'sum' or 'ref_channel', not {lag_template!r}.")

        overlap = sorted(set(lag_channel_ids or []) & set(channel_ids))
        if overlap:
            raise ValueError(f"Channels {overlap} are in both channel_ids and lag_channel_ids.")

        self.__coincidence_window_size = coincidence_window_size
        self.__pad_length = pad_length
        self.__channel_ids = channel_ids
        self.__ref_time_window = ref_time_window
        self.__crop_to_overlap = crop_to_overlap
        self.__lag_channel_ids = list(lag_channel_ids or [])
        self.__lag_template = lag_template
        self.__power_width_fractions = power_width_fractions
        self.__root_power_ratio_windows = [float(window) for window in root_power_ratio_windows]
        # Channels with a constant trace already logged (once per channel)
        self.__logged_constant = set()

    def __get_snr(self, channel):
        """
        SNR of a single channel, as for the coherent sum (peak to peak amplitude in ``coincidence_window_size``
        over the split noise RMS)
        """
        trace = channel.get_trace()
        window = int(round(self.__coincidence_window_size * channel.get_sampling_rate()))
        rms = trace_utilities.get_split_trace_noise_RMS(trace, segments=4, lowest=2)
        return trace_utilities.get_signal_to_noise_ratio(trace, rms, window_size=window)

    @register_run()
    def run(self, evt, station, det, ref_ch_id=0, use_envelope=True):
        """
        Calculate the SNR of the coherently-summed waveform and add to the station object.

        Stores ``coherent_time_lags`` {channel id: T_ref - T_i}, the time by which channel i is shifted onto the
        reference channel (0 for the reference channel), ``coherent_correlations`` {channel id: correlation with
        the reference channel or template} (not for the reference channel) and ``coherent_ref_channel_id``.

        A channel of ``channel_ids`` with a constant trace (e.g. not read out) raises a ValueError. A channel of
        ``lag_channel_ids`` with a constant trace has no defined lag: its time lag and correlation are NaN.

        Parameters
        ----------
        evt, station, det
            Event, Station, Detector
        ref_ch_id: int or str (default: 0)
            Reference channel of the coherent sum and the time lags: a channel id, or "max_snr" for the channel
            of ``channel_ids`` with the highest SNR, chosen per event (peak to peak amplitude in
            ``coincidence_window_size`` over the split noise RMS, as for the coherent sum).
        use_envelope: bool (default: True)
            If use Hilbert envelopes to find the cross correlation or not
        """
        sum_channels = list(station.iter_channels(use_channels=self.__channel_ids))
        lag_channels = list(station.iter_channels(use_channels=self.__lag_channel_ids))

        constant = [ch.get_id() for ch in sum_channels if np.ptp(ch.get_trace()) == 0]
        if constant:
            raise ValueError(f"Summed channels {constant} have a constant trace (not read out?).")

        if ref_ch_id == "max_snr":
            ref_ch = max(sum_channels, key=self.__get_snr)
        elif isinstance(ref_ch_id, (int, np.integer)):
            ref_ch = station.get_channel(ref_ch_id)
        else:
            raise ValueError(f"ref_ch_id must be a channel id or 'max_snr', not {ref_ch_id!r}.")

        ref_id = ref_ch.get_id()
        ref_trace = ref_ch.get_trace()
        sampling_rate = ref_ch.get_sampling_rate()
        channels = [ch for ch in sum_channels if ch.get_id() != ref_id]

        coincidence_window_size_bins_ref = int(round(self.__coincidence_window_size * sampling_rate))
        if coincidence_window_size_bins_ref < 2:
            logger.warning(f"Coincidence window size of {coincidence_window_size_bins_ref} samples is too small for channel {ref_id}.")

        for ch in lag_channels:
            if ch.get_sampling_rate() != sampling_rate or ch.get_number_of_samples() != len(ref_trace):
                raise ValueError(f"Channel {ch.get_id()} has another sampling rate or number of samples "
                                 f"than the reference channel {ref_id}.")

        ref_window_samples = None
        if self.__ref_time_window is not None:
            ref_times = ref_ch.get_times() - ref_ch.get_trace_start_time()
            idxs = np.nonzero((ref_times >= self.__ref_time_window[0]) & (ref_times < self.__ref_time_window[1]))[0]
            if not len(idxs):
                raise ValueError(
                    f"ref_time_window {self.__ref_time_window} does not overlap with the trace of "
                    f"channel {ref_id} ({ref_times[0]:.1f} - {ref_times[-1]:.1f} ns).")
            ref_window_samples = (idxs[0], idxs[-1] + 1)

        sum_trace, lags_samples, correlations = trace_utilities.get_coherent_sum(
            [ch.get_trace() for ch in channels], ref_trace, use_envelope, ref_window=ref_window_samples, crop_to_overlap=self.__crop_to_overlap,
            return_lags=True, return_correlations=True)

        lag_lags_samples, lag_correlations = np.zeros(0, dtype=int), np.zeros(0)
        if lag_channels:
            # The template's sample 0 is the reference channel's sample start
            if self.__lag_template == "sum":
                template = sum_trace
                start = lags_samples.max(initial=0) if self.__crop_to_overlap else 0
            else:
                template, start = ref_trace, 0

            template_window = None
            if ref_window_samples is not None:
                template_window = tuple(int(np.clip(i - start, 0, len(template))) for i in ref_window_samples)

            if template_window is not None and template_window[0] >= template_window[1]:
                logger.warning(f"ref_time_window {self.__ref_time_window} is outside the cropped coherent sum: "
                               f"the time lags and correlations of the lag-only channels are NaN.")
                lag_lags_samples = lag_correlations = np.full(len(lag_channels), np.nan)
            else:
                lag_lags_samples, lag_correlations = trace_utilities.get_coherent_lags(
                    [ch.get_trace() for ch in lag_channels], template, use_envelope, ref_window=template_window)

            lag_lags_samples = lag_lags_samples + start

        time_lags = {ref_id: 0.}
        time_lags.update({ch.get_id(): lag / sampling_rate for ch, lag in
                          zip(channels + lag_channels, np.concatenate([lags_samples, lag_lags_samples]))})
        coherent_correlations = {ch.get_id(): float(corr) for ch, corr in
                                 zip(channels + lag_channels, np.concatenate([correlations, lag_correlations]))}

        # Lag-only channels with a constant trace: no lag (see get_coherent_lags)
        constant = {ch.get_id() for ch in lag_channels if np.ptp(ch.get_trace()) == 0}
        for ch_id in sorted(constant - self.__logged_constant):
            logger.warning(f"Channel {ch_id} has a constant trace: its time lag and correlation are NaN "
                           f"(logged once per channel).")

        self.__logged_constant |= constant
        for ch_id in constant:
            time_lags[ch_id] = coherent_correlations[ch_id] = np.nan

        rms = trace_utilities.get_split_trace_noise_RMS(sum_trace, segments=4, lowest=2)
        snr = trace_utilities.get_signal_to_noise_ratio(sum_trace, rms, window_size=coincidence_window_size_bins_ref)
        envelope = trace_utilities.get_hilbert_envelope(sum_trace)
        impulsivity = trace_utilities.get_impulsivity(sum_trace, envelope=envelope)
        power_widths = trace_utilities.get_power_widths(
            sum_trace, sampling_rate, self.__power_width_fractions, envelope=envelope)
        sum_times = np.arange(len(sum_trace)) / sampling_rate
        root_power_ratio = {window: float(trace_utilities.get_root_power_ratio(sum_trace, sum_times, rms, window=window))
                            for window in self.__root_power_ratio_windows}
        entropy = trace_utilities.get_entropy(sum_trace)
        kurtosis = trace_utilities.get_kurtosis(sum_trace)

        station.set_parameter(stpRNOG.coherent_snr, snr)
        station.set_parameter(stpRNOG.coherent_impulsivity, impulsivity)
        station.set_parameter(stpRNOG.coherent_power_widths, {q: float(w) for q, w in power_widths.items()})
        station.set_parameter(stpRNOG.coherent_root_power_ratio, root_power_ratio)
        station.set_parameter(stpRNOG.coherent_entropy, entropy)
        station.set_parameter(stpRNOG.coherent_kurtosis, kurtosis)
        station.set_parameter(stpRNOG.coherent_time_lags, time_lags)
        station.set_parameter(stpRNOG.coherent_correlations, coherent_correlations)
        station.set_parameter(stpRNOG.coherent_ref_channel_id, ref_id)

    def end(self):
        """(Unused)"""
        pass

    def coherent_sum_step_by_step(self, station):
        """ Plot the four original waveforms before any alignment and save """

        matplotlib.rcParams.update({"font.size": 20})
        plt.figure(figsize = (10, 6))
        for channel in station.iter_channels(use_channels = self.__channel_ids):
            plt.plot(channel.get_trace(), label = f'Original wf[{channel.get_id()}]')
        plt.title('Original Waveforms')
        plt.xlabel('Sample')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.savefig('original_waveforms.png')
        plt.show()

        # Iterate over each channel as a potential reference
        for ref_ch in station.iter_channels(use_channels = self.__channel_ids):
            fig, axs = plt.subplots(2, 2, figsize = (12, 10))  # Create 2x2 grid for each step with a single reference
            fig.suptitle(f'Coherent Sum Steps with Reference: wf[{ref_ch.get_id()}]', fontsize = 16)

            sum_chan = np.pad(ref_ch.get_trace(), self.__pad_length, mode = 'constant')  # Pad reference waveform
            channels = [ch for ch in station.iter_channels(use_channels = self.__channel_ids) if ch.get_id() != ref_ch.get_id()]  # Exclude the reference channel

            # Initialize the coherent sum with the padded reference waveform
            current_sum = sum_chan.copy()

            for step, ch in enumerate(channels):
                ax = axs[step // 2, step % 2]  # Select subplot for each step

                # Perform full-range cross-correlation to find the necessary shift
                cor = signal.correlate(current_sum[self.__pad_length:-self.__pad_length], ch.get_trace(), mode = 'full')
                shift = np.argmax(cor) - (len(ch.get_trace()) - 1)  # Calculate shift based on maximum correlation

                # Pad and shift the waveform to align with the reference sum
                padded_wf = np.pad(ch.get_trace(), self.__pad_length, mode = 'constant')
                aligned_wf = np.roll(padded_wf, shift)

                # Plot the current coherent sum before adding the next waveform
                ax.plot(current_sum[self.__pad_length:-self.__pad_length], label = 'Current Coherent Sum', linestyle = '--')
                ax.plot(aligned_wf[self.__pad_length:-self.__pad_length], label = f'Next wf[{ch.get_id()}]', alpha = 0.7)

                # Add the aligned waveform to the current sum
                current_sum += aligned_wf

                # Customize plot
                ax.legend(loc = 'upper right')
                ax.set_xlabel('Sample')
                ax.set_ylabel('Amplitude')
                ax.set_title(f'Step {step + 1}: Adding wf[{ch.get_id()}]')

            # Save each coherent summing figure for the current reference
            plt.tight_layout(rect = [0, 0, 1, 0.96])
            plt.savefig(f'coherent_sum_steps_reference_{ref_ch.get_id()}.png')
            plt.show()
