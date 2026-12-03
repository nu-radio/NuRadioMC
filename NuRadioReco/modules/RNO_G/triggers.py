import numpy as np
from NuRadioReco.utilities import units

import NuRadioReco.modules.trigger.highLowThreshold as high_low
import NuRadioReco.modules.phasedarray.beamformedPowerIntegrationTrigger as phased_array
from NuRadioReco.modules.trigger.diodeTrigger import triggerSimulator as diode_trigger

RNOG_PA_CHANNELS = [0, 1, 2, 3]

def schottky_diode(trace, temperature=250*units.kelvin, Vbias=2*units.volt):
    '''
    Returns the absolute maximum of the diode response depending on the maximum input signal.

    Options for temperature are [300K, 273K, 250K], for the bias voltages [2, 1.5, 1, 0.5]V.
    The triggerpath reduces the voltage by -10dB, hence the threshold is small. The linear fit is obtained from
    measurements stored in rnog_surface_trigger_measurements.

    Parameters
    ----------
    trace: array of floats
        the signal trace
    threshold: float
        the threshold
    temperature: float
        temperature of the board with diode
    Vbias: float
        applied bias voltage to the diode board

    Returns
    -------
    trigger: list of booleans
        trigger evaluation for each entry of the trace
    '''

    if temperature == 300 *units.kelvin:  #measurements taken at 300K
        if Vbias == 2*units.volt:
            a = 38.10032
            b = -9.19654194e-08
        if Vbias == 1.5*units.volt: #measurements taken at 1.6V
            a = 34.6274877
            b = -8.45140238e-05
        if Vbias == 1*units.volt:
            a = 24.6683322
            b = -1.03679002e-03
        if Vbias == 0.5*units.volt:  #measurements taken at 0.6V
            a = 16.0005295
            b = -5.83972425e-04

    if temperature == 273*units.kelvin: #measurements taken at 273K
        if Vbias == 2*units.volt:
            a = 45.9684369
            b = -6.15792586e-06
        if Vbias == 1.5*units.volt:
            a = 38.80661
            b = -3.01491791e-04
        if Vbias == 1*units.volt:
            a = 29.45406
            b = -7.71227505e-04
        if Vbias == 0.5*units.volt:
            a = 15.4192195
            b = -5.10530795e-04

    if temperature == 250*units.kelvin: #measurements taken at 248K
        if Vbias == 2*units.volt:
            a = 55.0380132
            b = -2.13447979e-05
        if Vbias == 1.5*units.volt:
            a = 49.3192486
            b = -1.67121000e-03
        if Vbias == 1*units.volt:
            a = 37.4351427
            b = -9.76368002e-04
        if Vbias == 0.5*units.volt:
            a = 17.4574667
            b = -5.90216182e-04

    v_in = (trace)**2
    v_out = a * v_in + b
    return v_out

class rnogRadiantUpwardShallowTrigger:
    '''
    Wrapper around the DiodeTrigger class specifically for RNO-G's RADIANT triggers on the upward
    facing LPDAs.
    '''
    def __init__(self):
        self.trigger_sim = diode_trigger()

    def begin(self):
        self.trigger_sim.begin()

    def run(self, evt, station, det, threshold, triggered_channels=[13, 16, 19], temperature=250*units.kelvin, Vbias=2*units.volt, trigger_name='RNOG_RADIANT_upward_shallow'):
        '''
        Parameters
        ----------
        evt: Event
            The event to run the module on
        station: Station
            The station to run the module on
        det: Detector
            The detector description
        threshold: float
            Threshold that the ouput of the diode integrator is compared to.
        triggered_channels: list or array of int
            Channels the trigger should be computed on. Default 13, 16, 19 corresponding to stations
            11, 12, 13, 21, 22, 23, 24's layout.
        temperaure: float
            Temperature of the diode/board to model the response.
        Vbias: float
            Bias voltage applied to the diode to model the response.
        trigger_name: string
            Name of the trigger stored in the station object
        '''
        self.trigger_sim.run(evt, station, det, threshold, 
            diode_response = lambda v: self.schottky_diode(v, temperature=temperature, Vbias=Vbias),
            filter_gain=-10, filter_bandpass=[80 * units.MHz, 180 * units.MHz], filter_type='cheby1',
            filter_order=3, filter_rp=5,coinc_window=60*units.ns, number_coincidences=2,
            triggered_channels=triggered_channels, trigger_name=trigger_name)

    def end(self):
        self.trigger_sim.end()

class rnogRadiantDownwardShallowTrigger:
    '''
    Wrapper around the DiodeTrigger class specifically for RNO-G's RADIANT triggers on the downward
    facing LPDAS.
    '''
    def __init__(self):
        self.trigger_sim = diode_trigger()

    def begin(self):
        self.trigger_sim.begin()

    def run(self, evt, station, det, threshold, triggered_channels=[12, 14, 15, 17, 18, 20], temperature=250*units.kelvin, Vbias=2*units.volt, trigger_name='RNOG_RADIANT_downward_shallow'):
        '''
        Parameters
        ----------
        evt: Event
            The event to run the module on
        station: Station
            The station to run the module on
        det: Detector
            The detector description
        threshold: float
            Threshold that the ouput of the diode integrator is compared to.
        triggered_channels: list or array of int
            Channels the trigger should be computed on. Default 12, 14, 15, 17, 18, 20 corresponding 
            to stations 11, 12, 13, 21, 22, 23, 24's layout.
        temperaure: float
            Temperature of the diode/board to model the response.
        Vbias: float
            Bias voltage applied to the diode to model the response.
        trigger_name: string
            Name of the trigger stored in the station object
        '''
        self.trigger_sim.run(evt, station, det, threshold, 
            diode_response = lambda v: self.schottky_diode(v, temperature=temperature, Vbias=Vbias),
            filter_gain=-10, filter_bandpass=[80 * units.MHz, 180 * units.MHz], filter_type='cheby1',
            filter_order=3, filter_rp=5,coinc_window=60*units.ns, number_coincidences=2,
            triggered_channels=triggered_channels, trigger_name=trigger_name)

    def end(self):
        self.trigger_sim.end()

class rnogFlowerHiLoTrigger:
    '''
    Wrapper for the RNO-G hi-lo trigger on the FLOWER board.
    
    '''
    def __init__(self):
        self.trigger_sim = high_low.triggerSimulator()

    def begin(self):
        self.trigger_sim.begin()

    def run(self, evt, station, det, threshold_high, threshold_low, triggered_channels=RNOG_PA_CHANNELS, trigger_name="RNOG-FLOWER-HILO", pre_trigger_time=250*units.ns):
        '''
        Parameters
        ----------
        evt: Event
            The event to run the module on
        station: Station
            The station to run the module on
        det: Detector
            The detector description
        threshold_high: int
            High side voltage threshold in ADU
        threshold_low: int
            Low side voltage threshold in ADU
        triggered_channels: list or array of int
            Channels the trigger should be computed on.  Default PA channels are 0, 1, 2, 3
        trigger_name: string
            Name of the trigger stored in the station object
        pre_trigger_time: float
            Time in ns to offset the readout window from the trigger time

        '''
        triggered = self.trigger_sim.run(evt, station, det, triggered_channels=triggered_channels,
                             high_low_window=(1/.472)*6*units.ns, coinc_window=(1/.472)*20*units.ns,
                             number_concidences=2, trigger_adc=True, trigger_name=trigger_name,
                             threshold_high=threshold_high, threshold_low=threshold_low,
                             step=4, align_strides_to_start=True, pre_trigger_time=pre_trigger_time
                             )
        return triggered

    def end(self):
        self.trigger_sim.end()

class rnogFlowerPhasedArrayTrigger():
    '''
    Wrapper for the RNO-G phased array trigger on the FLOWER board.

    '''
    #FLOWER V0.18 Beam Delays
    beam_delays =  [{0: 0.0, 1: 19.0, 2: 38.0, 3: 56.0}, {0: 0.0, 1: 17.0, 2: 34.0, 3: 51.0},
                    {0: 0.0, 1: 15.0, 2: 31.0, 3: 45.0}, {0: 0.0, 1: 13.0, 2: 27.0, 3: 40.0},
                    {0: 0.0, 1: 12.0, 2: 24.0, 3: 35.0}, {0: 0.0, 1: 10.0, 2: 20.0, 3: 29.0},
                    {0: 0.0, 1: 8.0, 2: 17.0, 3: 24.0}, {0: 0.0, 1: 6.0, 2: 13.0, 3: 19.0},
                    {0: 0.0, 1: 4.0, 2: 10.0, 3: 14.0}, {0: 0.0, 1: 3.0, 2: 6.0, 3: 8.0},
                    {0: 0.0, 1: 1.0, 2: 3.0, 3: 3.0}, {0: 2.0, 1: 1.0, 2: 2.0, 3: 0.0}]

    def __init__(self):
        self.trigger_sim = phased_array.BeamformedPowerIntegrationTrigger()

    def begin(self):
        self.trigger_sim.begin()

    def run(self, evt, station, det, threshold, trigger_name):
        '''
        Parameters
        ----------
        evt: Event
            The event to run the module on
        station: Station
            The station to run the module on
        det: Detector
            The detector description
        triggered_channels:
            Channels the trigger should be computed on. Default PA channels are 0, 1, 2, 3
        trigger_name: string
            Name of the trigger stored in the station object
        '''
        triggered = self.trigger_sim.run(evt, station, det, triggered_channels=RNOG_PA_CHANNELS,
                             Vrms=None, threshold=threshold, phasing_angles=None,
                             beam_delays=self.beam_delays, ref_index=1.75,
                             trigger_adc=True, apply_digitization=False, adc_output="counts",
                             upsampling_factor=4, upsampling_method="fir", window=24, 
                             averaging_divisor=32, step=4, saturation_bits=8, filter_taps=45,
                             coeff_gain=256, trigger_name=trigger_name)
        return triggered

    def end(self):
        self.trigger_sim.end()