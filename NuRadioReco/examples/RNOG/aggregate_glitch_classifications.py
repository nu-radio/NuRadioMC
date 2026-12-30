import re
import argparse
import logging 
import os
import json
import numpy as np
import gzip

def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate glitch classifications."
    )

    parser.add_argument("--station", type=int, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--input-dir", required=True)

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



def aggregate_classifications(
    station,
    year,
    input_dir,
):
    
    """
    Aggregate glitch classifications across all runs in input_dir for a given station and year.

    Parameters
    ----------
    station : int
        Station ID.

    year : int
        Year.

    input_dir : str
        Path to the directory containing the individual run-level
        glitch classification JSON files.

    Returns
    -------
    all_json_data : dict
        Dictionary mapping run numbers to their corresponding glitch
        classification data. Each run entry contains the channel IDs
        and their associated glitch classifications.
    
        saved as json file that can be used by the channlGlitchDetector
        module in "unscramble" mode
    """

    output_filename = f"station{station}_{year}_glitch.json.gz"

    all_json_data = {}
        
    pattern = re.compile(
        r"st(\d+)_run(\d+)_glitch_classifications\.json"
    )
    for filename in os.listdir(input_dir):

        match = pattern.match(filename)
        if not match:
            raise ValueError(
                f"Unexpected filename format: {filename}"
            )

        file_station = int(match.group(1))
        run = int(match.group(2))
        
        if file_station != station:
            raise ValueError(
                f"Station mismatch in {filename}: "
                f"expected station {station}, found station {file_station}"
            )
        
        filepath = os.path.join(input_dir, filename)
        with open(filepath, "r") as f:
            channels = json.load(f)

            short_channels = [
                channel
                for channel, classification in channels.items()
                if "short_run" in classification
            ]

            short_run = False
            if short_channels:
                short_run = True

            # ------------------------------------------
            # Category: Short run
            # ------------------------------------------
            if short_run:

                json_data = {
                    "run": run,
                    "station": station,
                    "year": year,
                    "status": "short_run",
                    "channels": {},
                }

            # ------------------------------------------
            # Category: Glitch
            # ------------------------------------------
            else:

                json_data = {
                    "run": run,
                    "station": station,
                    "year": year,
                    "status": "glitch",
                    "channels": channels,
                }

        all_json_data[str(run)] = (
            convert_to_json_serializable(json_data)
        )

    # ------------------------------------------
    # Write compressed JSON
    # ------------------------------------------
    with gzip.open(
        output_filename,
        "wt",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_json_data,
            f,
            indent=2
        )

    print(f"\nFinished station {station}, year {year}")
    print(f"Output: {output_filename}")

    return all_json_data


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    aggregate_classifications(
        station=args.station,
        year=args.year,
        input_dir=args.input_dir,
    )


if __name__ == "__main__":
    main()
