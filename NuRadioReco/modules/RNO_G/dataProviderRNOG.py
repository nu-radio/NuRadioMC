from NuRadioReco.modules.base.module import register_run

import NuRadioReco.modules.io.RNO_G.readRNOGDataMattak
import NuRadioReco.modules.RNO_G.channelGlitchDetector
import NuRadioReco.modules.RNO_G.channelBlockOffsetFitter

import NuRadioReco.modules.channelAddCableDelay

import logging
logger = logging.getLogger('NuRadioReco.RNO_G.dataProviderRNOG')

class dataProviderRNOG:
    """
    This module provides an easy access to "processed" RNO-G data.

    It does so by running a set of "processing" modules on the data.
    This module is a wrapper around the following modules (in this order):

    - `NuRadioReco.modules.io.RNO_G.readRNOGDataMattak`
    - `NuRadioReco.modules.RNO_G.channelGlitchDetector`
    - `NuRadioReco.modules.RNO_G.channelBlockOffsetFitter`
    - `NuRadioReco.modules.channelAddCableDelay`

    The module reads RNO-G data, applies a glitch detection algorithm (does not remove/fix them!),
    fits block offsets (and removes them!) and subtracts cable delays. The voltage calibration is applied
    in the readRNOGDataMattak module. The module also updates the detector object with the station time.

    The readRNOGDataMattak module has two different modes to apply the voltage calibration:

    - If ``read_calibrated_data==True`` (default: False), the "bias scan-based" voltage calibration is applied by mattak.
    - If ``convert_to_voltage==True`` (default: True), a "pseudo" fully-linear voltage calibration is applied.

    Hence, by default only the "pseudo" fully-linear voltage calibration is applied. If you want to apply the
    "bias scan-based" voltage calibration, set ``read_calibrated_data=True`` in the `begin` function.
    You have to make sure that mattak finds the necessary calibration files. If you want to retrieve the raw data, set both to False.

    Please refer to he documentation of the individual modules for more information. In particular the readRNOGDataMattak
    which performs the actual reading of the data and applies the voltage calibration. The reader module is
    based on the mattak package (https://github.com/RNO-G/mattak).

    See Also
    --------
    NuRadioReco.modules.io.RNO_G.readRNOGDataMattak
    NuRadioReco.modules.RNO_G.channelGlitchDetector
    NuRadioReco.modules.RNO_G.channelBlockOffsetFitter
    NuRadioReco.modules.channelAddCableDelay
    """

    def __init__(self):
        self.reader = NuRadioReco.modules.io.RNO_G.readRNOGDataMattak.readRNOGData()

        self.channelGlitchDetector = NuRadioReco.modules.RNO_G.channelGlitchDetector.channelGlitchDetector()
        self.channelBlockOffsetFitter = NuRadioReco.modules.RNO_G.channelBlockOffsetFitter.channelBlockOffsets()
        self.channelCableDelayAdder = NuRadioReco.modules.channelAddCableDelay.channelAddCableDelay()

    def begin(self, files, det, reader_kwargs={}, det_no_update=False):
        """ Call the begin method of the modules.

        Parameters
        ----------
        files: list of str
            List of files to read (are passed to the readRNOGDataMattak module).
        det: Detector
            The detector object is used to retrieve the cable delays for the channelAddCableDelay module. 
            If set to None, channelAddCableDelay module will be skipped and no cable delays will be added.
            channelGlitchDetector and channelBlockOffsetFitter do not use the detector object, so they will run regardless of whether the detector object is set or not.
        reader_kwargs: dict (default: {})
            Keyword arguments passed to the reader module `NuRadioReco.modules.io.RNO_G.readRNOGDataMattak`.
        det_no_update: bool
            Flag to disable the automatic update of the detector time to the time of each event.
        """
        self.files = files
        self.detector = det
        self.detector_no_update = det_no_update
        
        if det is None:
            logger.warning("The detector object is not set. Cable delays will not be added.")

        apply_baseline_correction = reader_kwargs.pop('apply_baseline_correction', None)
        if apply_baseline_correction is not None:
            logger.warning(
                "The 'apply_baseline_correction' argument is kwargs will be ignored. "
                "Instead the 'channelBlockOffsetFitter' is used explicitly in the module sequence.")

        self.reader.begin(self.files, apply_baseline_correction=None, **reader_kwargs)

        self.channelBlockOffsetFitter.begin()
        self.channelGlitchDetector.begin()
        self.channelCableDelayAdder.begin()

    @register_run()
    def run(self):
        """ Run the modules

        Yields
        ------
        event: Event
            The processed event
        """

        for event in self.reader.run():

            # This will throw an error if the event has more than one station
            station = event.get_station()
            
            # Detector object is not used in the channelBlockOffsetFitter and channelGlitchDetector, so we set it to None to avoid confusion.
            self.channelBlockOffsetFitter.run(event, station, det=None)
            self.channelGlitchDetector.run(event, station, det=None)

            # channelCableDelayAdder needs the detector object to retrieve the cable delays. 
            # If the detector object is not set, we skip this step and do not add/subtract cable delays.
            if self.detector is not None:
                if self.detector_no_update:
                    logger.warning(
                            "You have the automatic update of the detector time disabled. "
                            "Be aware that this may lead to unexpected or incorrect results.")
                else:
                    self.detector.update(station.get_station_time())
                self.channelCableDelayAdder.run(event, station, self.detector, mode='subtract')

            yield event
