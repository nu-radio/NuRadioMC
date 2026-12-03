from NuRadioReco.modules.base.module import register_run
from NuRadioReco.modules.trigger.highLowThreshold import get_majority_logic
from NuRadioReco.framework.trigger import DiodeTrigger
from NuRadioReco.utilities import units
import NuRadioReco.framework.base_trace as base_trace
import NuRadioReco.utilities.fft
import numpy as np
import scipy.signal
import copy
import logging

logger = logging.getLogger('NuRadioReco.diode_trigger')

class triggerSimulator:
    """
    Calculates a diode-based trigger with a bandpass filter, a -10db attenuator and a functional diode response.
    """

    def __init__(self):
        self.begin()

    def begin(self):
        return

    @register_run()
    def run(self, evt, station, det, threshold, number_coincidences=1, triggered_channels=[13, 16, 19],
            coinc_window=60*units.ns, diode_response=lambda v: 30*v**2-1e-5,
            filter_gain=-10, filter_bandpass=[80 * units.MHz, 180 * units.MHz],
            filter_type='cheby1', filter_order=3, filter_rp=5, 
            trigger_name='diode_trigger'):
        """
        Run the surface trigger module and write trigger status into station.

        Parameters
        ----------
        evt: Event
            Event to run the module on
        station: Station
            Station to run the module on
        det: Detector
            The detector description
        threshold: float or dict of floats
            threshold above (or below) a trigger is issued, absolute amplitude
            a dict can be used to specify a different threshold per channel where the key is the channel id
        number_coincidences: int
            number of channels that are required in coincidence to trigger a station
        triggered_channels: array of ints or None
            channels ids that are triggered on, if None trigger will run on all channels
        coinc_window: float
            time window in which number_coincidences channels need to trigger
        diode_reponse: function
            function to be applied to the trace to transform voltage at the diode to the voltage
            seen after the diode
        filter_gain: float 
            gain in dB (power) to be applied to the trace before applying the diode response
        filter_bandpass: 2-entry array or list
            low and high cutoff frequencies of the bandpass filter applied to the trace before
            applying the diode response
        filter_type: string
            name of the bandpass filter (see x for usable names)
        filter_order: int
            order of the bandpass filter
        filter_rp
            passband ripple of the bandpass filter
        trigger_name: string
            a unique name of this particular trigger
        """

        if triggered_channels is None:
            tmp_channel = station.get_trigger_channel(station.get_channel_ids()[0])
        else:
            tmp_channel = station.get_trigger_channel(triggered_channels[0])

        channel_trace_start_time = tmp_channel.get_trace_start_time()
        sampling_rate = tmp_channel.get_sampling_rate()

        dt = 1. / sampling_rate

        triggered_bins_channels = []
        channels_that_passed_trigger = []

        for channel in station.iter_trigger_channels():
            channel_id = channel.get_id()
            logger.debug(f'channel id {channel_id}')
            if triggered_channels is not None and channel_id not in triggered_channels:
                logger.debug("skipping channel {}".format(channel_id))
                continue
            if channel.get_trace_start_time() != channel_trace_start_time:
                logger.warning('Channel has a trace_start_time that differs from '
                               '        the other channels. The trigger simulator may not work properly')

            frequencies = channel.get_frequencies()
            logger.debug(f'trace before trigger {np.abs(np.max(channel.get_trace()))}')
            if filter_bandpass is not None:
                trace_filtered = channel.base_trace.get_filtered_trace(filter_bandpass, filter_type, order=filter_order, rp=filter_rp)
            else:
                trace_filtered = channel.get_trace()
            logger.debug(f'trace after bandpass {np.abs(np.max(trace_filtered))}')
            # apply -10dB attenuator of signal chain
            if filter_gain is not None:
                trace_filtered *= 10**(filter_gain/20)
            logger.debug(f'trace after attenuator {np.abs(np.max(trace_filtered))}')
            trace = trace_filtered

            if(isinstance(threshold, dict)):
                threshold_tmp = threshold[channel_id]
            else:
                threshold_tmp = threshold
            triggered_bins = diode_response(trace) > threshold_tmp
            triggered_bins_channels.append(triggered_bins)
            if True in triggered_bins:
                channels_that_passed_trigger.append(channel.get_id())

        # check for coincidences with get_majority_logic(tts, number_of_coincidences, time_coincidence, dt)
        # returns:
        # triggered: bool; returns True if majority logic is fulfilled --> has_triggered
        # triggered_bins: array of ints; the bins that fulfilled the trigger --> triggered_bins
        # triggered_times = triggered_bins * dt: array of floats;
        # the trigger times relative to the trace --> triggered_times

        has_triggered, triggered_bins, triggered_times = get_majority_logic(triggered_bins_channels,
                                                                            number_coincidences, coinc_window, dt)

        trigger = DiodeTrigger(trigger_name, threshold, number_coincidences, coinc_window, triggered_channels)
        trigger.set_triggered_channels(channels_that_passed_trigger)

        if has_triggered:
            trigger.set_triggered(True)
            trigger.set_trigger_time(triggered_times.min()+channel_trace_start_time)  # trigger_time = time from moment of first interaction
            logger.debug("station has triggered")

        else:
            trigger.set_triggered(False)
            trigger.set_trigger_time(None)
            logger.debug("station has NOT triggered")

        station.set_trigger(trigger)

    def end(self):
        pass
