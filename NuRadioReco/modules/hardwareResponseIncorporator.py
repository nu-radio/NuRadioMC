from NuRadioReco.modules.base.module import register_run
from NuRadioReco.modules.channelAddCableDelay import add_cable_delay
from NuRadioReco.utilities.logging import deprecated

import numpy as np
import logging
import warnings


def _resolve_min_gain_fraction(min_gain_fraction, mingainlin):
    """ Returns `min_gain_fraction`, accepting the deprecated alias `mingainlin` """
    if mingainlin is None:
        return min_gain_fraction
    if min_gain_fraction is not None:
        raise ValueError("Specify only `min_gain_fraction`, not also its deprecated alias `mingainlin`.")
    warnings.warn("The argument `mingainlin` is deprecated, use `min_gain_fraction` instead.",
                  DeprecationWarning, stacklevel=3)
    return mingainlin


class hardwareResponseIncorporator:
    """
    Incorporates the amplifier and cable response of a channel, both taken from the detector description.

    The amplifier response is obtained with ``det.get_amplifier_response`` (amplifier types of RNO-G,
    ARIANNA and custom amplifiers), the cable response with ``det.get_cable_response``.
    Works with `NuRadioReco.detector.detector_base.DetectorBase` and
    `NuRadioReco.detector.generic_detector.GenericDetector`.

    Gives the same results as `NuRadioReco.modules.ARIANNA.hardwareResponseIncorporator`, except that:

    * a per-channel amplifier measurement (``amp_reference_measurement``) is not supported (raises a ValueError)
    * ``phase_only`` applies ``exp(1j * angle)`` of the amplifier and cable response
    * an unknown ``mode`` raises a NotImplementedError
    * when removing the response (``sim_to_data=False``), frequencies where the response is 0 are set to 0
    * ``mingainlin`` is called ``min_gain_fraction`` (``mingainlin`` is a deprecated alias)
    """

    def __init__(self):
        self.logger = logging.getLogger("NuRadioReco.hardwareResponseIncorporator")
        self.__debug = False
        self.__min_gain_fraction = None
        self.begin()

    def begin(self, debug=False):
        self.__debug = debug

    def get_filter(self, frequencies, station_id, channel_id, det, sim_to_data=False, phase_only=False,
                   mode=None, min_gain_fraction=None, mingainlin=None):
        """
        Helper function to return the filter that the module applies.

        Parameters
        ----------
        frequencies: array of floats
            the frequency array for which the filter should be returned
        station_id: int
            the station id
        channel_id: int
            the channel id
        det: Detector or GenericDetector
            the detector description
        sim_to_data: bool (default False)
            if False, deconvolve the hardware response;
            if True, convolve with the hardware response
        phase_only: bool (default False)
            if True, only the phase response is applied but not the amplitude response
            (identical to ``mode='phase_only'``)
        mode: {None, 'phase_only', 'relative'}, default None
            Options:

            * 'phase_only': only the phase response is applied but not the amplitude response
            * 'relative': gain of the amp is divided by the maximum of the gain, i.e. at the maximum
              the filter response is 1 (before applying the cable response). This makes it easier
              to compare the filtered to the unfiltered signal
            * None: default, gain and phase effects are applied 'normally'

        min_gain_fraction: float
            In frequency ranges where the gain gets very small, the reconstruction of the original signal (obtained by
            dividing the measured signal by the gain) leads to excessively high values, due to the effect of
            post-amplifier noise. In order to mitigate this effect, a minimum gain (linear scale!) as fraction of the
            maximum gain can be defined. If specified, any gain smaller than ``min_gain_fraction`` times the maximum
            gain is raised to that value (phase unchanged).
            Note: The adjustment to the minimal gain is NOT visible in ``det.get_amplifier_response``.
        mingainlin: float
            Deprecated alias of ``min_gain_fraction``.

        Returns
        -------
        array of complex floats
            the complex filter amplitudes
        """
        min_gain_fraction = _resolve_min_gain_fraction(min_gain_fraction, mingainlin)
        if phase_only:
            mode = 'phase_only'

        try:
            amp_measurement = det.get_amplifier_measurement(station_id, channel_id)
        except KeyError:
            amp_measurement = None
        if amp_measurement is not None:
            raise ValueError(
                f"Channel {channel_id} of station {station_id} has an amplifier measurement "
                f"(`amp_reference_measurement` = {amp_measurement}), which this module does not support. "
                "Use `NuRadioReco.modules.ARIANNA.hardwareResponseIncorporator` instead.")

        amp_response = det.get_amplifier_response(station_id, channel_id, frequencies)

        if min_gain_fraction is not None:
            min_gain = float(min_gain_fraction) * np.max(np.abs(amp_response))
            iamp_gain_low = np.where(np.abs(amp_response) < min_gain)
            amp_response[iamp_gain_low] = min_gain * np.exp(1j * np.angle(amp_response[iamp_gain_low]))

        cable_response = det.get_cable_response(station_id, channel_id, frequencies)

        if mode is None:
            pass
        elif mode == 'phase_only':
            cable_response = np.exp(1j * np.angle(cable_response))
            amp_response = np.exp(1j * np.angle(amp_response))
        elif mode == 'relative':
            amp_response = amp_response / np.max(np.abs(amp_response))
        else:
            raise NotImplementedError(f"Operating mode \"{mode}\" has not been implemented.")

        response = amp_response * cable_response
        if sim_to_data:
            return response
        else:
            # where the response is 0 (e.g. outside the range of a measured amp response), return 0
            return np.divide(1., response, out=np.zeros_like(response, dtype=complex), where=response != 0)

    @register_run()
    def run(self, evt, station, det, sim_to_data=False, phase_only=False, mode=None, min_gain_fraction=None,
            mingainlin=None):
        """
        Applies (``sim_to_data=True``) or removes (``sim_to_data=False``) the hardware response.

        For ``sim_to_data=False`` the cable delay is subtracted as well. For ``sim_to_data=True``
        the cable delay is added in the efieldToVoltageConverter (or with the channelCableDelayAdder).
        Should be used together with a bandpass filter, otherwise noise is blown up when deconvolving.

        Parameters
        ----------
        evt: Event
            the event on which to run the module
        station: Station
            the station on which to run the module
        det: Detector or GenericDetector
            the detector description
        sim_to_data: bool (default False)
            if False, deconvolve the hardware response;
            if True, convolve with the hardware response
        phase_only: bool (default False)
            see `get_filter`
        mode: {None, 'phase_only', 'relative'}, default None
            see `get_filter`
        min_gain_fraction: float
            see `get_filter`
        mingainlin: float
            Deprecated alias of ``min_gain_fraction``.
        """
        min_gain_fraction = _resolve_min_gain_fraction(min_gain_fraction, mingainlin)
        self.__min_gain_fraction = min_gain_fraction

        for channel in station.iter_channels():
            frequencies = channel.get_frequencies()
            trace_fft = channel.get_frequency_spectrum()

            trace_fft *= self.get_filter(
                frequencies, station.get_id(), channel.get_id(), det, sim_to_data, phase_only, mode, min_gain_fraction)
            # zero first bin to avoid DC offset
            trace_fft[0] = 0

            channel.set_frequency_spectrum(trace_fft, channel.get_sampling_rate())

        if not sim_to_data:
            add_cable_delay(station, det, sim_to_data=False, logger=self.logger)

    def end(self):
        pass

    def get_min_gain_fraction(self):
        """ Returns the ``min_gain_fraction`` of the last call of `run` """
        return self.__min_gain_fraction

    @deprecated("`get_mingainlin` is deprecated, use `get_min_gain_fraction` instead.")
    def get_mingainlin(self):
        return self.get_min_gain_fraction()
