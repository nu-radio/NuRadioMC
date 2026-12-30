from NuRadioReco.detector.RNO_G import rnog_detector
import logging
import NuRadioReco.modules.io.RNO_G.readRNOGDataMattak
import NuRadioReco.modules.RNO_G.channelBlockOffsetFitter
import NuRadioReco.modules.RNO_G.channelGlitchDetector
from NuRadioReco.framework.parameters import (
    channelParameters as chp, showerParameters as shp,
    particleParameters as pap, generatorAttributes as gta, stationParameters as stp, channelParametersRNOG as chpr)
from astropy.time import Time
from NuRadioReco.utilities.RNOG.glitch_json_single import get_classifications
import argparse
import json 
import numpy as np
from NuRadioReco.utilities.framework_utilities import iso_to_unix

def get_all_classifications(file, station_id):
    """
    Get glitch classifications for a single run

    Parameters
    ----------
    file : str
        Path to the input RNO-G data
    station_id : int
        Station ID

    Returns
    -------
    all_classifications : dict
        Dictionary mapping channel IDs to their glitch classifications.
        Each channel entry contains the output of `get_classifications`,
        mapping Unix timestamps to their corresponding classifications
        ("glitch", "non-glitch", or "transition").
    """

    glitch_ts_all = {}

    det = rnog_detector.Detector(
        detector_file=None, log_level=logging.INFO,
        always_query_entire_description=True, select_stations=station_id)

    reader = NuRadioReco.modules.io.RNO_G.readRNOGDataMattak.readRNOGData()
    channelBlockOffsetFitter = NuRadioReco.modules.RNO_G.channelBlockOffsetFitter.channelBlockOffsets()
    channelGlitchDetector = NuRadioReco.modules.RNO_G.channelGlitchDetector.channelGlitchDetector()
    reader.begin(file, apply_baseline_correction=None)
    channelBlockOffsetFitter.begin()
    channelGlitchDetector.begin()
    for event in reader.run():
        run_number = event.get_run_number()
        station = event.get_station(station_id)
        channelBlockOffsetFitter.run(event, station, det=None)
        channelGlitchDetector.run(event, station, mode = "calculate_ts")
        time = iso_to_unix(station.get_station_time())
        glitch_ts_all[time] = {}
        triggers = station.get_triggers()
        trigger_names = [key for key in triggers]
        if ("FORCE" in trigger_names):
            for channel in station.iter_channels():
                channel.add_parameter_type(chpr)
                glitch_ts_all[time][channel.get_id()] = channel.get_parameter(chpr.glitch_test_statistic)

    all_classifications = {}
    CHANNELS = np.arange(24)
    for channel_id in CHANNELS:
        timestamps = []
        ts = []
        for timestamp in sorted(glitch_ts_all):
            if channel_id not in glitch_ts_all[timestamp]:
                continue

            value = glitch_ts_all[timestamp][channel_id]

            if not np.isfinite(value):
                continue

            timestamps.append(timestamp)
            ts.append(value)
        
        bin_size = 20
        if (len(timestamps) < bin_size * 2 or len(ts) < bin_size * 2):
            all_classifications[channel_id] = ["short_run"]
        else:
            all_classifications[channel_id] = get_classifications(timestamps, ts)

    return all_classifications, run_number

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract glitch classifications from an RNO-G run."
    )

    parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to the input RNO-G data directory.",
    )

    parser.add_argument(
        "--station",
        type=int,
        required=True,
        help="RNO-G station ID.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON file for the glitch classifications.",
    )

    return parser.parse_args()

def convert_to_json_serializable(obj):
    if isinstance(obj, dict):
        return {
            str(k.item() if isinstance(k, np.generic) else k):
            convert_to_json_serializable(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, np.generic):
        return obj.item()
    else:
        return obj

def main():
    args = parse_args()

    logging.basicConfig(level=logging.INFO)

    all_classifications, run_number = get_all_classifications(
        file=args.file,
        station_id=args.station,
    )

    output = f"st{args.station}_run{run_number}_glitch_classifications.json"
    with open(output, "w") as f:
        
        json.dump(convert_to_json_serializable(all_classifications), f, indent=4)

        logging.info("Saved classifications to %s", output)


if __name__ == "__main__":
    main()
