"""
Per-channel signal features: peak to peak SNR, impulsivity and root power ratio.

The features are computed as for the coherently summed waveform in
`NuRadioReco.modules.RNO_G.stationCoherentlySummedWaveforms`, but on each channel trace.
"""
import logging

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
      (`NuRadioReco.utilities.trace_utilities.get_signal_to_noise_ratio`). Other definitions already stored
      on the channel (e.g. by `NuRadioReco.modules.channelSignalReconstructor`) are kept.
    - ``impulsivity``: impulsivity of the Hilbert envelope (`NuRadioReco.utilities.trace_utilities.get_impulsivity`)
    - ``root_power_ratio``: {window length: root power ratio}
      (`NuRadioReco.utilities.trace_utilities.get_root_power_ratio`)

    A channel with a constant trace (e.g. not read out) gets NaN for these features (logged once per channel).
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
        # Channels with a constant trace already logged (once per channel)
        self.__logged_constant = set()

    @register_run()
    def run(self, evt, station, det=None, channel_ids=None):
        """
        Compute the features of the channels and store them as channel parameters (see class docstring).

        Parameters
        ----------
        evt, station, det
            Event, Station, Detector (unused)
        channel_ids: list of int or None (default: None)
            Channels to process; None: the ``channel_ids`` of `begin`
        """
        if channel_ids is None:
            channel_ids = self.__channel_ids

        for channel in station.iter_channels(use_channels=channel_ids):
            trace = channel.get_trace()
            sampling_rate = channel.get_sampling_rate()

            if np.ptp(trace) == 0:
                if channel.get_id() not in self.__logged_constant:
                    logger.warning(f"Channel {channel.get_id()} has a constant trace: its features are NaN "
                                   f"(logged once per channel).")
                    self.__logged_constant.add(channel.get_id())

                self.__store(channel, np.nan, np.nan, np.nan, {window: np.nan for window in self.__root_power_ratio_windows})
                continue

            window = int(round(self.__coincidence_window_size * sampling_rate))
            rms = trace_utilities.get_split_trace_noise_RMS(trace, segments=4, lowest=2)
            snr = trace_utilities.get_signal_to_noise_ratio(trace, rms, window_size=window)

            envelope = trace_utilities.get_hilbert_envelope(trace)
            impulsivity = trace_utilities.get_impulsivity(trace, envelope=envelope)

            times = np.arange(len(trace)) / sampling_rate
            root_power_ratio = {
                window: float(trace_utilities.get_root_power_ratio(trace, times, rms, window=window))
                for window in self.__root_power_ratio_windows}

            self.__store(channel, rms, snr, impulsivity, root_power_ratio)

    @staticmethod
    def __store(channel, rms, snr, impulsivity, root_power_ratio):
        snr_definitions = {}
        if channel.has_parameter(chp.SNR) and isinstance(channel.get_parameter(chp.SNR), dict):
            snr_definitions = dict(channel.get_parameter(chp.SNR))

        snr_definitions['peak_2_peak_amplitude_split_noise_rms'] = float(snr)

        channel.set_parameter(chp.noise_rms, float(rms))
        channel.set_parameter(chp.SNR, snr_definitions)
        channel.set_parameter(chp.impulsivity, float(impulsivity))
        channel.set_parameter(chp.root_power_ratio, root_power_ratio)

    def end(self):
        """(Unused)"""
        pass
