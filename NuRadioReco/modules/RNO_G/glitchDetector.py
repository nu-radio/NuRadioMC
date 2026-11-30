import os
import json
import gzip
import warnings
from astropy.time import Time


def iso_to_unix(timestamp):
    return Time(timestamp, format="isot", scale="utc").unix


class GlitchInfo:

    def __init__(self, run_number, station, directory):
        """
        Load and cache timestamp-based glitch information for a single run.

        Parameters
        ----------
        run_number : int
            Run number.

        station : int
            Station number.

        directory : str
            Parent directory containing station subdirectories.
        """

        self.run_number = int(run_number)
        self.station_id = station.get_id()
        self.directory = directory

        # Determine run-range subdirectory
        range_start = (self.run_number // 1000) * 1000
        range_end = range_start + 999

        run_range_dir = f"{range_start:08d}-{range_end:08d}"

        filename = f"run{self.run_number:09d}_glitch.json.gz"

        self.filepath = os.path.join(
            directory,
            f"station{self.station_id}",
            run_range_dir,
            filename
        )

        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Glitch information file not found: {self.filepath}"
            )

        # Load and cache compressed JSON
        with gzip.open(self.filepath, "rt", encoding="utf-8") as f:
            self.data = json.load(f)

        self.status = self.data.get("status", "unknown")
        self.channels = self.data.get("channels", {})

    # --------------------------------------------------
    # Event timestamp extraction
    # --------------------------------------------------

    def _get_timestamp(self, event):
        """
        Extract Unix timestamp from the event.

        Uses the station ID stored in the event.
        """

        station = event.get_station(self.station_id)

        return iso_to_unix(station.get_station_time())

    # --------------------------------------------------
    # Run status
    # --------------------------------------------------
    

    def get_status(self):
        """Return the run status."""

        return self.status

    def is_short_run(self):
        """Return True if the run is classified as short."""

        return self.status == "short_run"

    def is_missing_combined_file(self):
        """Return True if combined.root is missing."""

        return self.status == "empty_run"

    # --------------------------------------------------
    # Timestamp classification
    # --------------------------------------------------

    def _check_run_status(self):
        """
        Raise an error if the run cannot be used for glitch classification.
        """
        problem_run = False

        if self.status == "short_run":
            warnings.warn(
                f"Run {self.run_number}, station {self.station_id} "
                f"is classified as short_run. "
                f"Glitch classification is unavailable.",
                UserWarning
            )
            problem_run = True

        elif self.status == "empty_run":
            warnings.warn(
                f"Run {self.run_number}, station {self.station_id} "
                f"is classified as empty_run. "
                f"Glitch classification is unavailable.",
                UserWarning
            )
            problem_run = True

        return problem_run

    def get_channel_classification(self, event, channel_id):
        """
        Return the classification of a channel at the event timestamp.
        """

        problem_run = self._check_run_status()
        
        if (problem_run == True):
            return None

        timestamp = self._get_timestamp(event)
        channel_id = str(channel_id)

        channel_ranges = self.channels.get(channel_id, [])

        for interval in channel_ranges:

            start = float(interval["start"])
            end = float(interval["end"])

            if start <= timestamp <= end:
                return interval["classification"]

        return None


    def get_glitch_channels(self, event):
        """
        Return channels classified as glitching at the event timestamp.
        """

        problem_run = self._check_run_status()
        
        if (problem_run == True):
            return []

        timestamp = self._get_timestamp(event)

        glitch_channels = []

        for channel_id, channel_ranges in self.channels.items():

            for interval in channel_ranges:

                start = float(interval["start"])
                end = float(interval["end"])

                if start <= timestamp <= end:

                    if interval["classification"] == "glitch":
                        glitch_channels.append(int(channel_id))

                    break

        return glitch_channels


    def get_non_glitch_channels(self, event):
        """
        Return channels classified as non-glitch at the event timestamp.
        """

        problem_run = self._check_run_status()
        
        if (problem_run == True):
            return []
        
        timestamp = self._get_timestamp(event)

        non_glitch_channels = []

        for channel_id, channel_ranges in self.channels.items():

            for interval in channel_ranges:

                start = float(interval["start"])
                end = float(interval["end"])

                if start <= timestamp <= end:

                    if interval["classification"] == "non-glitch":
                        non_glitch_channels.append(int(channel_id))

                    break

        return non_glitch_channels


    def get_classified_channels(self, event):
        """
        Return all channels with a classification at the event timestamp.
        """

        problem_run = self._check_run_status()
        
        if (problem_run == True):
            return {}

        timestamp = self._get_timestamp(event)

        classified_channels = {}

        for channel_id, channel_ranges in self.channels.items():

            for interval in channel_ranges:

                start = float(interval["start"])
                end = float(interval["end"])

                if start <= timestamp <= end:

                    classified_channels[int(channel_id)] = (
                        interval["classification"]
                    )

                    break

        return classified_channels 
