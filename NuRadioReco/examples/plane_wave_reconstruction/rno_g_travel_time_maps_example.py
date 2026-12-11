"""Compressed HDF5 storage for travel-time maps."""

from __future__ import annotations

import os
import tempfile
from argparse import ArgumentParser
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RectSphereBivariateSpline

from NuRadioReco.detector.RNO_G.rnog_detector import Detector


def save_map(path: str | Path, tt_map: dict, compression_level: int = 4) -> None:
    """Save a travel-time map to gzip-compressed HDF5.

    The zenith and azimuth grids are stored as top-level datasets and every
    channel-pair array is written to the ``maps`` group under the name
    ``"<channel_a>_<channel_b>"``. The file is first written to a temporary
    file in the destination directory and then moved into place atomically, so
    an existing file is not left partially written.

    Parameters
    ----------
    path : str or path-like
        Destination path of the HDF5 file.
    tt_map : dict
        Travel-time map as returned by ``_build_travel_time_map``. It must
        contain the ``"zeniths"`` and ``"azimuths"`` arrays (in radians) and
        one array for every ``(channel_a, channel_b)`` tuple key.
    compression_level : int, default 4
        gzip compression level between 0 (no compression) and 9 (maximum).

    Returns
    -------
    None

    Raises
    ------
    OSError
        If the destination directory does not exist or the file cannot be
        written.

    See Also
    --------
    load_map, load_map_non_interp
    """
    destination = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        with h5py.File(temporary_path, "w") as output:
            output["zeniths"] = tt_map["zeniths"]
            output["azimuths"] = tt_map["azimuths"]
            maps = output.create_group("maps")
            for pair, values in tt_map.items():
                if isinstance(pair, tuple):
                    channel_a, channel_b = pair
                    maps.create_dataset(f"{channel_a}_{channel_b}", data=values, compression="gzip",
                                        compression_opts=compression_level)
        os.replace(temporary_path, destination)
    except Exception:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise




class InterpolatedMap(Mapping):
    """Lazily interpolated travel-time map.

    The object behaves like a read-only mapping. The keys ``"zeniths"`` and
    ``"azimuths"`` return the requested target grids, while a
    ``(channel_a, channel_b)`` key returns that pair's travel-time map
    interpolated onto the target grid with a spherical bivariate spline. The
    interpolation is computed on first access and cached for the lifetime of
    the object.
    """
    def __init__(self, source_zeniths, source_azimuths, target_zeniths, target_azimuths,
                 pairs, dtype=np.float32, path=None, group=None, raw_map=None):
        """Create an interpolated map from an HDF5 file or an in-memory dict.

        Parameters
        ----------
        source_zeniths : np.ndarray
            Zenith angles of the stored grid in radians.
        source_azimuths : np.ndarray
            Azimuth angles of the stored grid in radians.
        target_zeniths : np.ndarray
            Zenith angles onto which the maps are interpolated, in radians.
        target_azimuths : np.ndarray
            Azimuth angles onto which the maps are interpolated, in radians.
        pairs : list of tuple of int
            Channel pairs to make available through the mapping.
        dtype : data-type, default np.float32
            Data type of the interpolated arrays.
        path : str or path-like, optional
            HDF5 file containing the travel-time map. Required unless
            ``raw_map`` is given.
        group : str, optional
            HDF5 group containing the channel-pair datasets, for example
            ``"/maps"``. Required when ``path`` is used.
        raw_map : dict, optional
            In-memory mapping from channel-pair tuples to raw arrays. Takes
            precedence over ``path``.

        Raises
        ------
        ValueError
            If neither ``path`` nor ``raw_map`` is provided.
        """
        
        if path is None and raw_map is None:
            raise ValueError("Must provide either `path`/`group` (HDF5) or `raw_map` (in-memory dict)")
        self.path, self.group, self.raw_map, self.pairs = path, group, raw_map, pairs
        self.source_zeniths, self.source_azimuths = source_zeniths, source_azimuths
        self.target_zeniths, self.target_azimuths = target_zeniths, target_azimuths
        self.dtype = dtype
        self.cache = {}  # computed interpolations persist for the lifetime of this object

    def _build_interpolator(self, values):
        """Build a spherical spline interpolator for one channel-pair map.

        The source azimuth grid is nudged by ``1e-6`` rad away from the strict
        0 and 2 pi boundaries, which :class:`RectSphereBivariateSpline` does
        not accept. A small smoothing factor ``s=1e-5`` is used.

        Parameters
        ----------
        values : np.ndarray
            Travel-time values of shape
            ``(source_zeniths.size, source_azimuths.size)``.

        Returns
        -------
        scipy.interpolate.RectSphereBivariateSpline
            Spline that interpolates ``values`` over the source grid.
        """
        theta = self.source_zeniths
        phi = self.source_azimuths

        # nudge off the strict 0 / 2pi boundary if azimuths hit it dead-on
        eps = 1e-6
        if phi[0] <= 0:
            phi = phi.copy()
            phi[0] = eps
        if phi[-1] >= 2 * np.pi:
            phi[-1] = 2 * np.pi - eps

        return RectSphereBivariateSpline(theta, phi, values, s=1e-5)

    def _get_raw_values(self, key):
        """Return the raw travel-time array for one channel pair.

        Parameters
        ----------
        key : tuple of int
            Channel pair ``(channel_a, channel_b)``.

        Returns
        -------
        np.ndarray
            Array of shape ``(source_zeniths.size, source_azimuths.size)`` with
            the stored travel times.

        Raises
        ------
        KeyError
            If the pair is not present in the in-memory map or HDF5 group.
        """
        if self.raw_map is not None:
            return self.raw_map[key]
        with h5py.File(self.path, "r") as source:
            return source[self.group][f"{key[0]}_{key[1]}"][:]

    def __getitem__(self, key):
        """Return a target grid or an interpolated channel-pair map.

        Parameters
        ----------
        key : str or tuple of int
            ``"zeniths"`` or ``"azimuths"`` for the target grids, otherwise a
            channel pair ``(channel_a, channel_b)``.

        Returns
        -------
        np.ndarray
            Target zenith/azimuth grid or the interpolated map for the pair.

        Raises
        ------
        KeyError
            If the channel pair is not part of this map.
        """
        if key in ("zeniths", "azimuths"):
            return self.target_zeniths if key == "zeniths" else self.target_azimuths
        if key not in self.cache:
            spline = self._build_interpolator(self._get_raw_values(key))
            result = spline(self.target_zeniths, self.target_azimuths, grid=True)
            self.cache[key] = result.astype(self.dtype, copy=False)
        return self.cache[key]

    def __iter__(self):
        """Iterate over ``"zeniths"``, ``"azimuths"`` and all channel pairs."""
        return iter(("zeniths", "azimuths", *self.pairs))

    def __len__(self):
        """Return the number of mapping entries (two grids plus all pairs)."""
        return 2 + len(self.pairs)


def load_map(path: str | Path, zeniths=90 * 10, azimuths=360 * 10) -> InterpolatedMap:
    """Load a travel-time map with lazy spline interpolation.

    The stored channel-pair arrays are not interpolated during loading. Each
    pair is interpolated on first access to the requested target grid.

    Parameters
    ----------
    path : str or path-like
        HDF5 file written by :func:`save_map`.
    zeniths : int or np.ndarray, default 900
        Target zenith grid. An integer creates that many linearly spaced angles
        between 0.001 and pi/2 radians; an array is used as given.
    azimuths : int or np.ndarray, default 3600
        Target azimuth grid. An integer creates that many linearly spaced
        angles between 0 and 2 pi radians; an array is used as given.

    Returns
    -------
    InterpolatedMap
        Read-only mapping with the target grids and lazily interpolated
        channel-pair maps.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    KeyError
        If the file does not contain the expected grid or map datasets.

    See Also
    --------
    save_map, map_from_dict, load_map_non_interp
    """
    with h5py.File(path, "r") as source:
        source_zeniths = source["zeniths"][:]
        source_azimuths = source["azimuths"][:]
        zeniths = np.linspace(0.001, np.pi / 2, zeniths) if isinstance(zeniths, int) else np.asarray(zeniths)
        azimuths = np.linspace(0, 2 * np.pi, azimuths) if isinstance(azimuths, int) else np.asarray(azimuths)
        maps = source["maps"] if "maps" in source else source["time_differences"]
        pairs = [tuple(map(int, name.split("_"))) for name in maps]
        group = maps.name

    return InterpolatedMap(source_zeniths, source_azimuths, zeniths, azimuths, pairs, path=path, group=group)


def map_from_dict(tt_map: dict, zeniths=90 * 10, azimuths=360 * 10) -> InterpolatedMap:
    """Create a lazily interpolated map directly from an in-memory dictionary.

    This avoids writing the map to HDF5 and reading it back. The source arrays
    are held by the returned object.

    Parameters
    ----------
    tt_map : dict
        Travel-time map containing ``"zeniths"`` and ``"azimuths"`` arrays (in
        radians) and one array for every ``(channel_a, channel_b)`` key.
    zeniths : int or np.ndarray, default 900
        Target zenith grid. An integer creates that many linearly spaced angles
        between 0.001 and pi/2 radians; an array is used as given.
    azimuths : int or np.ndarray, default 3600
        Target azimuth grid. An integer creates that many linearly spaced
        angles between 0 and 2 pi radians; an array is used as given.

    Returns
    -------
    InterpolatedMap
        Read-only mapping with the target grids and lazily interpolated
        channel-pair maps.

    See Also
    --------
    load_map, save_map
    """
    source_zeniths = np.asarray(tt_map["zeniths"])
    source_azimuths = np.asarray(tt_map["azimuths"])
    zeniths = np.linspace(0.001, np.pi / 2, zeniths) if isinstance(zeniths, int) else np.asarray(zeniths)
    azimuths = np.linspace(0, 2 * np.pi, azimuths) if isinstance(azimuths, int) else np.asarray(azimuths)
    pairs = [key for key in tt_map if isinstance(key, tuple)]
    raw_map = {pair: tt_map[pair] for pair in pairs}

    return InterpolatedMap(source_zeniths, source_azimuths, zeniths, azimuths, pairs, raw_map=raw_map)


def load_map_non_interp(path: str | Path) -> dict:
    """Load the raw travel-time arrays from an HDF5 map without interpolation.

    Parameters
    ----------
    path : str or path-like
        HDF5 file written by :func:`save_map`.

    Returns
    -------
    dict
        Dictionary with ``"zeniths"`` and ``"azimuths"`` arrays (in radians)
        and one array per ``(channel_a, channel_b)`` channel pair.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    KeyError
        If the expected datasets are missing.

    See Also
    --------
    load_map, save_map
    """
    with h5py.File(path, "r") as source:
        tt_map = {
            "zeniths": source["zeniths"][:],
            "azimuths": source["azimuths"][:],
        }
        maps = source["maps"] if "maps" in source else source["time_differences"]
        for name, values in maps.items():
            tt_map[tuple(map(int, name.split("_")))] = values[:]
    return tt_map


if __name__ == "__main__":

    ## Build and save the travel-time map for the specified station and calibration.
    import pandas as pd
    from NuRadioReco.modules.plane_wave_reconstruction.reconstruction import _build_travel_time_map
    
    arg_parser = ArgumentParser()
    arg_parser.add_argument("--station", type=int, required=True, help="Station number")
    arg_parser.add_argument("--detector", type=str, default=None, required = False,
                            help="Path to detector geometry; if not specified, load from DB")
    arg_parser.add_argument("--detector-time", type = lambda s: datetime.datetime.strptime(s, '%Y-%m-%d'),
                            required = True, help = "Detector time to use.")
    arg_parser.add_argument("--map", type=str, required=True, help="Prefix for the generated travel-time HDF5 file")
    arg_parser.add_argument("--compression-level", type=int, default=4, help="gzip compression level (0-9)")
    arg_parser.add_argument("--channels", type=int, nargs = '+', help="Channels to create travel-time maps for",
                            default = [0, 1, 2, 3, 5, 6, 7, 9, 10, 22, 23])
    args = arg_parser.parse_args()

    station_ = args.station
    det_file = args.calibration
    channels = args.channels 
    map_path = args.map

    if det_file is not None:
        # Load RNO-G detector and ice model from file
        detector = Detector(detector_file=det_file, select_stations=station_)
        ice_model = detector.get_ice_model(station_)
    else:
        detector = Detector(select_stations=station_)

        # load standard ice model
        from NuRadioMC.utilities import medium
        ice_model = medium.greenland_3exp_density()

    detector.update(detector_time)

    print(f"Building travel-time map for station {station_} with calibration: {args.calibration}")

    prep_map = _build_travel_time_map(detector, ice_model, station_, channels,
                                      zeniths_steps=90,
                                      azimuths_steps=360)

    save_map(map_path, prep_map, compression_level=args.compression_level)

    file_size = os.path.getsize(map_path) / (1024 * 1024)  # Size in MB
    print(f"Travel-time map saved to {map_path} (Size: {file_size:.2f} MB)")
