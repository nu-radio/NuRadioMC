"""
Export the description of one RNO-G station from the hardware database to a file.

Does nothing if the file already exists. The CI caches the files, so that tests which only need some
detector description do not depend on the connection to the database. To get the current description from
the database into the CI, change the filename in the test and in .github/ci_data.py.
"""
import argparse
import datetime
import os

from NuRadioReco.detector.RNO_G import rnog_detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("station_id", type=int)
    parser.add_argument("time", type=datetime.datetime.fromisoformat,
                        help="Time (ISO format) for which the description has to be valid")
    parser.add_argument("filename", help="Output file, has to end with .json.xz")
    args = parser.parse_args()

    if not args.filename.endswith(".json.xz"):
        parser.error("filename has to end with .json.xz")

    if os.path.exists(args.filename):
        print(f"Using existing detector file {args.filename}")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.filename)), exist_ok=True)

        det = rnog_detector.Detector(select_stations=args.station_id, always_query_entire_description=True)
        det.update(args.time)

        # an interrupted export must not leave an incomplete file behind that later runs would use
        tmp_filename = args.filename.replace(".json.xz", ".tmp.json.xz")
        det.export(tmp_filename)
        os.replace(tmp_filename, args.filename)
        print(f"Exported detector description to {args.filename}")
