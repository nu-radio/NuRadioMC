import logging
import os
import warnings
from argparse import ArgumentParser
from datetime import datetime
from NuRadioReco.modules.plane_wave_reconstruction.reconstruction import (
    PlaneWaveReconstructor,
    plot_skymap,
)

from NuRadioMC.utilities import medium
from NuRadioReco.detector.RNO_G.rnog_detector import Detector
from NuRadioReco.modules.channelSignalReconstructor import (
    channelSignalReconstructor,
)
from NuRadioReco.modules.RNO_G.dataProviderRNOG import dataProviderRNOG
from NuRadioReco.utilities.logging import set_general_log_level

logging.getLogger("NuRadioMC").setLevel(logging.ERROR)
logging.getLogger("NuRadioMC.analytic_ray_tracing").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

set_general_log_level(logging.CRITICAL)
warnings.filterwarnings("ignore")

arg_parser = ArgumentParser()
arg_parser.add_argument("--data", type = str, required = True, dest = "run_path", 
                        help = "Path to RNO-G run to use")
arg_parser.add_argument("--station", type = int, required = True, dest = "station_id",
                        help = "Station ID of the RNO-G station")
arg_parser.add_argument("--skymap_outdir", type = str, required = False, dest = "skymap_outdir", 
                        help = "Path where skymap plots are stored. If not passed, no skymaps will be plotted.")
args = arg_parser.parse_args()

if args.skymap_outdir is not None:
    os.makedirs(args.skymap_outdir)

detector = Detector()
detector.update(datetime(2024, 1, 2, 0, 0, 0))

channels = [0, 1, 2, 3, 5, 6, 7, 9, 10, 22, 23]

# set up all the standard NuRadio modules
provider = dataProviderRNOG()

reader = provider.reader
reader.logger.setLevel(60)
logging.getLogger("NuRadioMC").setLevel(logging.ERROR)
logging.getLogger("NuRadioReco").setLevel(logging.CRITICAL)

signal_reconstructor = channelSignalReconstructor()

# initialize all the NuRadio modules
reader_kwargs = {
    "mattak_kwargs": {"backend": "uproot"},
    "apply_baseline_correction": None,
}
reader.begin([args.run_path], **reader_kwargs)

provider.channelBlockOffsetFitter.begin()
provider.channelGlitchDetector.begin()
provider.channelCableDelayAdder.begin()

# setup reconstruction
ice_model = medium.greenland_3exp_density()
plane_wave_reconstructor = PlaneWaveReconstructor(
    station = args.station_id,
    detector = detector,
    channels = channels,
    ice_model = ice_model
)
plane_wave_reconstructor.begin()
prep_map = plane_wave_reconstructor.tt_map
signal_reconstructor.begin()

# begin loop over events
for event in reader.run():
    station = event.get_station()
    station_id = station.get_station_id()
    event_id = event.get_id()

    if args.station_id != station_id:
        raise RuntimeError(f"Station ID in event {event_id} does not match what has been passed ({args.station_id})")

    print(f"Now on event {event_id}")

    signal_reconstructor.run(event, station, detector)

    (zenith, azimuth, correlation), corr_map = plane_wave_reconstructor.run(
            event, station, return_corr_map = True
    )
    
    print(f"Event {event_id}: zenith={zenith}, azimuth={azimuth}, correlation={correlation:.2f}")
 
    if args.skymap_outdir:
        skymap_path = os.path.join(skymap_outdir, 
                                   f"station_{station_id}_run_{run_id}_evt_{event_id}_corr_{correlation:.2f}.pdf")
        plot_skymap(skymap_path, corr_map, prep_map["zeniths"], prep_map["azimuths"])

plane_wave_reconstructor.end()
signal_reconstructor.end()
provider.end()
