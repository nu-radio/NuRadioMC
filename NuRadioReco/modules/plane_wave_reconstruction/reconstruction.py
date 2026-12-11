"""In-air plane-wave reconstruction for RNO-G in-borehole antennas.

Generates reconstruction maps parameterized in terms of the in-air arrival
direction of the plane wave (in-air zenith and azimuth). For each arrival 
direction, the map value is defined as the waveform cross-correlation averaged
over all antenna baselines participating in the reconstruction.
"""

from __future__ import annotations

import itertools
import json
import logging
import lzma

import numpy as np
import scipy.signal

from NuRadioMC.utilities import medium_base
from NuRadioReco.framework.parameters import channelParameters as chp
from NuRadioReco.modules.base.module import register_run
from NuRadioReco.utilities import trace_utilities, units
from NuRadioReco.utilities.signal_processing import butterworth_filter_trace, resample

logger = logging.getLogger(__name__)

def tqdm(*args, **kwargs):
    kwargs.setdefault("mininterval", 5)
    try:
        from tqdm.auto import tqdm as tqdm_
    except ImportError:
        tqdm_ = lambda x, **kwargs: x
    return tqdm_(*args, **kwargs)

# =============================================================================
# TRAVEL-TIME MAPS
# =============================================================================

def _compute_pair_tt_map(pos_a: np.ndarray, pos_b: np.ndarray, 
                         delay_a: float, delay_b: float, zeniths: np.ndarray, azimuths: np.ndarray, rt) -> np.ndarray:
    """Compute the predicted arrival-time difference for one channel pair.

    For each direction on the (zenith, azimuth) grid, the plane-wave travel time
    between both channel positions is evaluated with the analytic ray tracer,
    including refraction at the air/ice interface. The per-channel signal-chain
    delays are added so that the result is the lag expected between the recorded
    traces of the two channels.

    Parameters
    ----------
    pos_a : np.ndarray
        ``(x, y, z)`` position of channel A relative to the station center, in m.
    pos_b : np.ndarray
        ``(x, y, z)`` position of channel B relative to the station center, in m.
    delay_a : float
        Signal-chain time delay of channel A, in NuRadioReco time units (ns).
    delay_b : float
        Signal-chain time delay of channel B, in NuRadioReco time units (ns).
    zeniths : np.ndarray
        In-air zenith angles of the incoming plane wave in radians, measured from the
        surface normal.
    azimuths : np.ndarray
        Azimuth angles of the incoming plane wave in radians (NuRadioReco
        convention: 0 east, pi/2 north).
    rt : NuRadioMC.SignalProp.analyticraytracing.AnalyticRayTracing
        Configured ray-tracing instance. Both receivers must be in the ice.

    Returns
    -------
    tt_map : np.ndarray
        Array of shape ``(zeniths.size, azimuths.size)`` containing the
        expected arrival-time difference ``t(A) - t(B)`` in NuRadioReco time
        units (ns).

    Notes
    -----
    The ray-tracing instance is mutated and must not be shared between threads.
    """
    tt_map = np.empty((zeniths.size, azimuths.size), dtype=np.float32)

    rt.set_start_and_end_point_no_swap(pos_a, pos_b)

    for iz, zen in enumerate(zeniths):
        for ia, az in enumerate(azimuths):
            tt_map[iz, ia] = rt.get_time_difference_plane_wave(zen, az) + delay_a - delay_b

    return tt_map

def _build_travel_time_map(det, ice_model, station_id: int, channels: list[int],
                           zeniths_steps: int = 90,
                           azimuths_steps: int = 360,
                           use_multiprocessing: bool = False):
    """Build travel-time maps for all channel pairs of an RNO-G station.

    The map is evaluated on a regular grid in zenith and azimuth with the
    multilayer analytic ray tracer. Channel positions and signal-chain delays
    are taken from ``det``, so the detector must provide
    ``get_relative_position`` and ``get_time_delay`` (currently RNO-G-specific).

    Parameters
    ----------
    det : NuRadioReco.detector.RNO_G.rnog_detector.Detector
        Detector containing the station geometry and channel delays.
    ice_model : IceModel
        Ice model that should be used for ray tracing.
    station_id : int
        ID of the station for which to build the travel-time map.
    channels : list of int
        Channel IDs to include. Maps will be generated for all baselines that can be built from the list.
    zeniths_steps : int, default 90
        Number of zenith samples, linearly spaced from 1e-5 to pi/2 radians.
    azimuths_steps : int, default 360
        Number of azimuth samples, linearly spaced from 0 to 2 pi radians.
        The first and last columns correspond to the same direction.
    use_multiprocessing : bool, default False
        If True, compute channel pairs in parallel with joblib using eight
        worker processes.

    Returns
    -------
    tt_maps : dict
        Dictionary with the keys ``"zeniths"`` and ``"azimuths"`` (arrays in
        radians) and one entry per channel pair. Pair keys are
        ``(channel_a, channel_b)`` tuples and values are float32 arrays of shape
        ``(zeniths_steps, azimuths_steps)`` in NuRadioReco time units (ns).

    Notes
    -----
    The plane-wave time-difference calculation is only implemented by the
    multilayer analytic ray tracer and requires an exponential-layers ice model
    (for example :func:`NuRadioMC.utilities.medium.greenland_3exp_density`).
    Building a full-station map can take a long time; store it with
    :func:`NuRadioReco.modules.plane_wave_reconstruction.travel_time_maps.save_map`
    and reload it later.
    """
    from NuRadioMC.SignalProp import propagation
    art = propagation.get_propagation_module("analytic")
    rt = art(ice_model, compile_numba=True)

    zeniths = np.linspace(1e-5, np.pi / 2, zeniths_steps)
    azimuths = np.linspace(0.0, 2 * np.pi, azimuths_steps)
    tt_maps = {"zeniths": zeniths, "azimuths": azimuths}

    channel_pairs = list(itertools.combinations(channels, 2))
    channel_positions = {ch: det.get_relative_position(station_id, ch) \
                          for ch in channels}
    channel_delays = {ch: det.get_time_delay(station_id, ch) \
            for ch in channels}
    pair_args = (
        (channel_positions[ch_a], channel_positions[ch_b],
         channel_delays[ch_a], channel_delays[ch_b], zeniths, azimuths, rt)
        for ch_a, ch_b in channel_pairs
    )

    if use_multiprocessing:
        from joblib import Parallel, delayed

        maps = tqdm(Parallel(n_jobs=8, backend="loky")(
            delayed(_compute_pair_tt_map)(*args) for args in pair_args
            ),     
            total=len(channel_pairs))
    else:
        maps = (_compute_pair_tt_map(*args) for args in tqdm(pair_args, total=len(channel_pairs)))

    tt_maps.update(zip(channel_pairs, maps))
    return tt_maps



# =============================================================================
# XCORR RECONSTRUCTION
# =============================================================================

def _deep_plane_reco(trace_by_channel: dict[int, np.ndarray], fs: float, tt_maps: dict, 
                     lags: np.ndarray = None, normfact: np.ndarray = None,
                     per_channel_weight = lambda ch: 1.0):
    """Cross-correlate all channel pairs and sample them on a direction grid.

    Each pair of traces is cross-correlated with :func:`scipy.signal.correlate`.
    For every direction in ``tt_maps`` the correlation is evaluated at the lag
    predicted by the corresponding travel-time map; the average over all pairs
    forms the correlation sky map. Pairs involving channels 0-3 are
    down-weighted by a factor of 0.25 per affected channel, a hard-coded
    choice for the current RNO-G configuration.

    Parameters
    ----------
    trace_by_channel : dict of int to np.ndarray
        Pre-processed traces keyed by channel ID. All traces must have the same
        length and sampling rate.
    fs : float
        Sampling rate of the traces in NuRadioReco units (GHz). Multiplication
        with the travel times in ns yields lags in samples.
    tt_maps : Mapping
        Travel-time map as returned by
        :func:`NuRadioReco.modules.plane_wave_reconstruction.travel_time_maps.load_map`
        or
        :func:`NuRadioReco.modules.plane_wave_reconstruction.travel_time_maps.map_from_dict`.
        It must provide ``"zeniths"``, ``"azimuths"`` and an array for every
        channel pair.
    lags : np.ndarray, optional
        Correlation lags in samples corresponding to the full-mode
        correlation. If None, they are computed from the trace length of the
        first pair and reused for all pairs.
    normfact : np.ndarray, optional
        Normalization array for the full-mode correlation. If None, it is
        computed for the first pair and reused for all others baselines.
    per_channel_weight : callable, optional
        Function that maps the channel number to the weight with which that
        channel enters the reconstruction.

    Returns
    -------
    corr_map : np.ndarray
        Mean correlation as a function of direction, with shape
        ``(len(tt_maps["zeniths"]), len(tt_maps["azimuths"]))``.

    Notes
    -----
    The optional ``lags`` and ``normfact`` arguments are only valid for traces
    of a common length. Pass them explicitly to avoid recomputing them when the
    function is called repeatedly with traces of the same shape.
    """
    
    corrs = []
    
    for ((ch_a, trace_a), (ch_b, trace_b)) in itertools.combinations(trace_by_channel.items(), 2):
        weight = per_channel_weight(ch_a) * per_channel_weight(ch_b)
        
        if lags is None:
            n_samples = len(trace_a)
            lags = scipy.signal.correlation_lags(n_samples, n_samples, mode='full')

        if normfact is None:
            normfact = scipy.signal.correlate(np.ones_like(trace_a), np.ones_like(trace_b), mode = "full")

        delta_t_map = tt_maps[(ch_a, ch_b)]
        correlation = scipy.signal.correlate(
                trace_a, trace_b,
                mode="full") / normfact * weight

        expected_lags = delta_t_map * fs
        corrs.append(np.interp(expected_lags, lags, correlation, left=0.0, right=0.0))

    corr_map = np.mean(corrs, axis = 0)
    return corr_map

def _run_deep_reco(channels: list[int], station, tt_maps: dict, trace_preprocessor=None):
    """Preprocess the traces, build the correlation map and find its maximum.

    The traces of ``channels`` are passed through ``trace_preprocessor``, then
    correlated with :func:`_deep_plane_reco`, and the direction of maximum
    correlation is returned. By default the traces are upsampled by a factor of
    eight, zero-padded, band-pass filtered to 50-500 MHz, stripped of the
    padding and normalized to unit standard deviation.

    Parameters
    ----------
    channels : list of int
        Channel IDs to use. The first channel determines the sampling rate.
    station : NuRadioReco.framework.station.Station
        Station containing the channel traces.
    tt_maps : Mapping
        Travel-time map with ``"zeniths"``, ``"azimuths"`` and one array per
        channel pair.
    trace_preprocessor : callable, optional
        Function applied to every trace before correlation. It must accept a
        one-dimensional trace array and return an array of the same length. By
        default, a preprocessing chain tuned for RNO-G is used.

    Returns
    -------
    best_result : tuple of float
        ``(zenith, azimuth, correlation)`` at the maximum of the correlation
        map. The angles are in radians.
    corr_map : np.ndarray
        Correlation map of shape
        ``(len(tt_maps["zeniths"]), len(tt_maps["azimuths"]))``.

    Notes
    -----
    The default preprocessing assumes an RNO-G signal band and resamples by a
    fixed factor of eight.
    """

    # Trace preprocessing
    resample_factor = 8
    fs = station.get_channel(channels[0]).get_sampling_rate() * resample_factor
    
    if trace_preprocessor is None:
        
        def trace_preprocessor(trace):
            """Resample, filter and normalize a single trace for correlation.

            Parameters
            ----------
            trace : np.ndarray
                One-dimensional waveform at the original sampling rate.

            Returns
            -------
            np.ndarray
                Filtered waveform at ``resample_factor`` times the original
                sampling rate, normalized to unit standard deviation.
            """
        
            mod_trace = resample(trace, sampling_factor=resample_factor)

            pad_width = 512
            padded_trace = np.pad(
                mod_trace,
                (pad_width, pad_width),
                mode="constant",
                constant_values=0,
            )

            filtered_trace = butterworth_filter_trace(
                padded_trace,
                fs,
                [0.05, 0.5],
                order=8,
            )

            # Remove the padding after filtering.
            mod_trace = filtered_trace[pad_width:-pad_width]

            std = np.std(mod_trace)
            if std > 0:
                mod_trace = mod_trace / std

            return mod_trace

    trace_by_channel = {ch: trace_preprocessor(station.get_channel(ch).get_trace()) for ch in channels}

    # Correlation map calculation
    corr_map = _deep_plane_reco(trace_by_channel, fs, tt_maps) 
   
    # Extraction of maximum-correlation direction
    corr_index = np.unravel_index(np.argmax(corr_map), corr_map.shape)
    
    best_result = (tt_maps["zeniths"][corr_index[0]], 
                   tt_maps["azimuths"][corr_index[1]], 
                   corr_map[corr_index])

    return best_result, corr_map

class PlaneWaveReconstructor():
    """Reconstruct the plane-wave direction of an event from channel timing.

    The module builds or loads a travel-time map in :meth:`begin` and
    cross-correlates the station traces in :meth:`run`. It currently assumes an
    RNO-G detector and the channel list passed to the constructor.
    """
    def __init__(self, station_id, detector, channels, ice_model=None, tt_map_path=None):
        """Initialize the plane-wave reconstructor.

        Parameters
        ----------
        station_id : int
            Station ID whose channels are used.
        detector : NuRadioReco.detector.RNO_G.rnog_detector.Detector
            Detector providing channel positions and signal-chain delays. The
            detector must implement ``get_time_delay``.
        channels : list of int
            Channel IDs to use for the reconstruction.
        ice_model : NuRadioMC.utilities.medium_base.IceModel, optional
            Ice model used to build the travel-time map. Ignored when
            ``tt_map_path`` is given.
        tt_map_path : str or path-like, optional
            Path to a previously saved travel-time map. If None, the map is
            built from ``detector`` and ``ice_model`` in :meth:`begin`.
        """
        self.station_id = station_id
        self.detector = detector
        self.channels = channels
        self.ice_model = ice_model
        self.tt_map_path = tt_map_path

    def begin(self):
        """Load the travel-time map or build it from the detector geometry.

        If ``tt_map_path`` was set in the constructor, the stored map is loaded
        and interpolated lazily. Otherwise maps for all channel pairs are
        calculated.

        Returns
        -------
        None
        """
        if self.tt_map_path is not None:
            from NuRadioReco.modules.plane_wave_reconstruction.travel_time_maps import load_map
            self.tt_map = load_map(self.tt_map_path)
        else:
            if self.ice_model is None:
                raise RuntimeError("You must specify either a path to the travel-time maps or an ice model to generate them for.")
            from NuRadioReco.modules.plane_wave_reconstruction.travel_time_maps import map_from_dict
            self.tt_map = map_from_dict( _build_travel_time_map(self.detector, self.ice_model, 
                                                                self.station_id, self.channels) )
    
    @register_run()
    def run(self, evt, station, return_corr_map=False):
        """Reconstruct the plane-wave direction for the given event.

        Parameters
        ----------
        evt : NuRadioReco.framework.event.Event
            Event containing ``station``. Currently unused, but required by the
            module interface.
        station : NuRadioReco.framework.station.Station
        return_corr_map : bool, default False
            If True, also return the full correlation map.

        Returns
        -------
        result : tuple of float
            ``(zenith, azimuth, correlation)`` of the best-fit direction. The
            angles are in radians.
        corr_map : np.ndarray, optional
            Correlation map, only returned if ``return_corr_map`` is True. Its
            axes correspond to ``tt_map["zeniths"]`` and ``tt_map["azimuths"]``.
        """
        
        (zenith, azimuth, correlation), corr_map = _run_deep_reco(
            self.channels, station, self.tt_map,
        )
        if return_corr_map:
            return (zenith, azimuth, correlation), corr_map
        return (zenith, azimuth, correlation)

    def end(self):
        """Clean up the module.

        This implementation has no resources to release.
        """

def plot_skymap(outpath, corrmap, zen, az):
    """Plot a correlation sky map in polar coordinates and save it to a file.

    Zenith is the radial coordinate and azimuth the angular coordinate; north
    is at 90 degrees. The global maximum is marked together with secondary
    local maxima above 90% of the maximum absolute correlation. Peak
    diagnostics are printed to stdout.

    Parameters
    ----------
    outpath : str or path-like
        Output file path. The format is inferred from the extension by
        :meth:`matplotlib.figure.Figure.savefig`.
    corrmap : np.ndarray
        Two-dimensional correlation map of shape
        ``(zen.size, az.size)``.
    zen : np.ndarray
        Zenith angles in radians corresponding to the rows of ``corrmap``.
    az : np.ndarray
        Azimuth angles in radians corresponding to the columns of ``corrmap``
        (0 east, pi/2 north).

    Returns
    -------
    None

    Notes
    -----
    The figure is closed after saving; the matplotlib objects are not returned.
    """
    
    import matplotlib.pyplot as plt
    import scipy.ndimage
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize = (5, 4), layout = "constrained")
    gs = GridSpec(1, 1, figure = fig)
    ax = fig.add_subplot(gs[0], projection="polar")

    cmax = np.max(np.abs(corrmap))

    im = ax.pcolormesh(az, zen, corrmap,
                       cmap='bwr', rasterized=True, vmin=-cmax, vmax=cmax)
    
    cbar = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.05, pad = 0.03)
        
    # Run peak finder
    max_zenith_index, max_azimuth_index = np.unravel_index(
        np.argmax(corrmap), corrmap.shape
    )

    ax.scatter(
        az[max_azimuth_index],
        zen[max_zenith_index],
        edgecolor="green",
        facecolor="none",
        s=100,
        label="Max Correlation",
        zorder=10,
    )
    ax.annotate(
        f"{corrmap[max_zenith_index, max_azimuth_index]:.2f}",
        (az[max_azimuth_index], zen[max_zenith_index]),
        textcoords="offset points",
        xytext=(0, 5),
        ha='center',
        fontsize=8,
        color="green",
        zorder=11,
    )
    
    data_max = scipy.ndimage.maximum_filter(corrmap, size=10)
    mask = (corrmap == data_max) & (corrmap > 0.9 * cmax)
    y, x = mask.nonzero()
    # remove maxima from secondary peaks
    max_mask = (y == max_zenith_index) & (x == max_azimuth_index)
    x = x[~max_mask]
    y = y[~max_mask]
    
    if len(x) != len(y):
        print(f"Warning: Found {len(x)} secondary peaks but {len(y)} zenith indices. This should not happen.")
        return 
    
    value = corrmap[y, x]
    
    print(f"Found {len(x)} peaks at 2-sigma")
    
    ax.scatter(az[x], zen[y], edgecolor="black", facecolor="none", s=50, 
               label="Secondary Peaks $2\\sigma$", zorder=10)
    for i in range(len(x)):
        ax.annotate(f"{value[i]:.2f}", (az[x[i]], zen[y[i]]), textcoords="offset points", 
                    xytext=(0, 5), ha='center', fontsize=8, color="black", zorder=11)
    
    fig.legend(loc="outside upper right", fontsize=10)
    
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(
        ["E (0°)", "NE (45°)", "N (90°)", "NW (135°)",
         "W (180°)", "SW (225°)", "S (270°)", "SE (315°)"],
        fontsize=10, 
    )
    ax.set_rlim(0, np.pi / 2)
    rticks = [np.deg2rad(r) for r in (0, 15.1, 30.1, 45.1, 60.1, 75.1, 90)]
    ax.set_rticks(rticks)
    
    ax.set_yticklabels([f"{int(np.degrees(r))}°" for r in rticks],
                       color="black", fontsize=10, zorder=10)

    cbar.set_label("Correlation")

    fig.savefig(outpath)
    plt.close()
