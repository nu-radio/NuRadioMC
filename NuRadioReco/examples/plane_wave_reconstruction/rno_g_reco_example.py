"""Reconstruct the plane-wave direction of RNO-G events with a travel-time map.

The script reads an RNO-G run with
:class:`NuRadioReco.modules.RNO_G.dataProviderRNOG.dataProviderRNOG`, runs the
:class:`NuRadioReco.modules.channelSignalReconstructor.channelSignalReconstructor`,
and applies the :class:`NuRadioReco.modules.plane_wave_reconstruction.reconstruction.PlaneWaveReconstructor`
to every event. It requires access to RNO-G data and the ``mattak`` reader.

Usage::

    python rno_g_example.py --data /path/to/run --station 11 [--skymap_outdir DIR]
"""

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
    os.makedirs(args.skymap_outdir, exist_ok = True)

detector = Detector()
detector.update(datetime(2024, 1, 2, 0, 0, 0))

channels = [0, 1, 2, 3, 5, 6, 7, 9, 10, 22, 23]

# set up modules
provider = dataProviderRNOG()
signal_reconstructor = channelSignalReconstructor()

# setup reconstruction
ice_model = medium.greenland_3exp_density()
plane_wave_reconstructor = PlaneWaveReconstructor(
    station_id = args.station_id,
    detector = detector,
    channels = channels,
    ice_model = ice_model
)

provider.begin(args.run_path, detector)
plane_wave_reconstructor.begin()
prep_map = plane_wave_reconstructor.tt_map
signal_reconstructor.begin()

# begin loop over events
for event in provider.run():
    station = event.get_station()
    station_id = station.get_id()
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
        skymap_path = os.path.join(args.skymap_outdir, 
                                   f"station_{station_id}_evt_{event_id}_corr_{correlation:.2f}.pdf")
        plot_skymap(skymap_path, corr_map, prep_map["zeniths"], prep_map["azimuths"])

plane_wave_reconstructor.end()
signal_reconstructor.end()
provider.end()
