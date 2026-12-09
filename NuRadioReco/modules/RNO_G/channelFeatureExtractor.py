"""
Per-channel signal features: peak to peak SNR, impulsivity, root power ratio and signal time.

The features are computed as for the coherently summed waveform in
`NuRadioReco.modules.RNO_G.stationCoherentlySummedWaveforms`, but on each channel trace.
"""
import logging
from collections import defaultdict

import numpy as np

from NuRadioReco.framework.parameters import channelParameters as chp
from NuRadioReco.modules.base.module import register_run
from NuRadioReco.utilities import trace_utilities, units

logger = logging.getLogger('NuRadioReco.RNO_G.channelFeatureExtractor')


class channelFeatureExtractor:
    """
    Computes signal features of each channel and stores them as channel parameters.

    The noise RMS is the split-trace estimate (`NuRadioReco.utilities.trace_utilities.get_split_trace_noise_RMS`
    with 4 segments, mean of the lowest 2), as for the coherent sum. Per channel, `run` stores:

    - ``noise_rms``: that noise RMS
    - ``SNR``: the entry ``'peak_2_peak_amplitude_split_noise_rms'`` of the SNR definitions dict, i.e. the
      maximum peak to peak amplitude within ``coincidence_window_size`` over twice the noise RMS
      (as `NuRadioReco.utilities.trace_utilities.get_signal_to_noise_ratio`). An SNR already stored on the
      channel (e.g. by `NuRadioReco.modules.channelSignalReconstructor`) is overwritten, with a warning
      (logged once per channel).
    - ``impulsivity``: impulsivity of the Hilbert envelope (`NuRadioReco.utilities.trace_utilities.get_impulsivity`)
    - ``root_power_ratio``: {window length: root power ratio}
      (`NuRadioReco.utilities.trace_utilities.get_root_power_ratio`)
    - ``signal_time``: time of the maximum of the Hilbert envelope (relative to the station time, as
      ``channel.get_times()``)

    A channel with a constant trace (e.g. not read out) or with NaN / inf samples gets NaN for these features
    (logged once per channel).
    A channel with a noise RMS of 0 but a signal (e.g. a noiseless simulation, with at least half of the trace
    zero) gets an SNR and root power ratio of inf (logged once per channel).
    """

    def __init__(self):
        """(Unused)"""
        pass

    def begin(self, channel_ids=None, coincidence_window_size=6 * units.ns,
              root_power_ratio_windows=(5 * units.ns, 10 * units.ns)):
        """
        Parameters
        ----------
        channel_ids: list of int or None (default: None)
            Channels to process; None: all channels of the station. ``channel_ids`` of `run` overrides it.
        coincidence_window_size: float (default: 6 * units.ns)
            Window within which the peak to peak amplitude of the SNR is taken
        root_power_ratio_windows: list of floats (default: (5 * units.ns, 10 * units.ns))
            Lengths of the sliding window over which the power is averaged for the root power ratio
            (one value per window)
        """
        self.__channel_ids = channel_ids
        self.__coincidence_window_size = coincidence_window_size
        self.__root_power_ratio_windows = [float(window) for window in root_power_ratio_windows]
        # Channels with a constant or non-finite trace already logged (once per channel)
        self.__logged_constant = set()
        # Channels whose existing SNR parameter was overwritten, already logged (once per channel)
        self.__logged_snr = set()
        # Channels with a noise RMS of 0 already logged (once per channel)
        self.__logged_zero_rms = set()

    @register_run()
    def run(self, evt, station, det=None, channel_ids=None):
        """
        Compute the features of the channels and store them as channel parameters (see class docstring).

        Channels with the same sampling rate and number of samples are processed together as one 2D array.

        Parameters
        ----------
        evt, station, det
            Event, Station, Detector (unused)
        channel_ids: list of int or None (default: None)
            Channels to process; None: the ``channel_ids`` of `begin`
        """
        if channel_ids is None:
            channel_ids = self.__channel_ids

        groups = defaultdict(list)
        for channel in station.iter_channels(use_channels=channel_ids):
            trace = channel.get_trace()
            if not np.all(np.isfinite(trace)) or np.ptp(trace) == 0:
                if channel.get_id() not in self.__logged_constant:
                    logger.warning(f"Channel {channel.get_id()} has a constant trace or NaN / inf samples: its "
                                   f"features are NaN (logged once per channel).")
                    self.__logged_constant.add(channel.get_id())

                self.__store(channel, np.nan, np.nan, np.nan,
                             {window: np.nan for window in self.__root_power_ratio_windows}, np.nan)
            else:
                groups[(channel.get_sampling_rate(), channel.get_number_of_samples())].append(channel)

        for (sampling_rate, n_samples), channels in groups.items():
            traces = np.array([channel.get_trace() for channel in channels])

            window = int(round(self.__coincidence_window_size * sampling_rate))
            if window < 2:
                raise ValueError(f"Coincidence window of {window} samples is too small (must be at least 2).")

            rms = trace_utilities.get_split_trace_noise_RMS(traces, segments=4, lowest=2)
            p2p = np.amax(trace_utilities.peak_to_peak_amplitudes(traces, window), axis=-1)
            with np.errstate(divide='ignore'):
                snr = p2p / (2 * rms)

            for channel in np.array(channels, dtype=object)[rms == 0]:
                if channel.get_id() not in self.__logged_zero_rms:
                    logger.warning(f"Channel {channel.get_id()} has a noise RMS of 0 (noiseless trace?): its SNR and "
                                   f"root power ratio are inf (logged once per channel).")
                    self.__logged_zero_rms.add(channel.get_id())

            envelopes = trace_utilities.get_hilbert_envelope(traces)
            impulsivity = trace_utilities.get_impulsivity(traces, envelope=envelopes)
            max_envelope_idx = np.argmax(envelopes, axis=-1)

            times = np.arange(n_samples) / sampling_rate
            root_power_ratio = {
                window: trace_utilities.get_root_power_ratio(traces, times, rms, window=window)
                for window in self.__root_power_ratio_windows}

            for i, channel in enumerate(channels):
                self.__store(channel, rms[i], snr[i], impulsivity[i],
                             {window: float(values[i]) for window, values in root_power_ratio.items()},
                             channel.get_times()[max_envelope_idx[i]])

    def __store(self, channel, rms, snr, impulsivity, root_power_ratio, signal_time):
        if channel.has_parameter(chp.SNR) and channel.get_id() not in self.__logged_snr:
            logger.warning(f"Channel {channel.get_id()} already has an SNR parameter: it is overwritten "
                           f"(logged once per channel).")
            self.__logged_snr.add(channel.get_id())

        channel.set_parameter(chp.noise_rms, float(rms))
        channel.set_parameter(chp.SNR, {'peak_2_peak_amplitude_split_noise_rms': float(snr)})
        channel.set_parameter(chp.impulsivity, float(impulsivity))
        channel.set_parameter(chp.root_power_ratio, root_power_ratio)
        channel.set_parameter(chp.signal_time, float(signal_time))

    def end(self):
        """(Unused)"""
        pass
