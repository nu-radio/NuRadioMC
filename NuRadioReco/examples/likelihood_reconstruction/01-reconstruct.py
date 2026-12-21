"""Reconstruct a simulated neutrino event with the likelihood reconstructor.

Reads the ``.npz`` file written by ``00-simulate.py`` and writes the fit result
(including the best-fit parameters and uncertainties) to a second ``.npz`` file
that can be used as the starting point for the 2D likelihood scan.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
from radiotools import helper as hp

from NuRadioReco.utilities import units
from NuRadioReco.modules.likelihood_reconstruction import neutrinoLikelihoodReconstructor
from NuRadioReco.framework.event import Event
from NuRadioReco.framework.station import Station
from NuRadioReco.framework.channel import Channel
import NuRadioReco.modules.channelBandPassFilter
import NuRadioReco.detector.RNO_G.rnog_detector
import NuRadioReco.detector.RNO_G.rnog_detector_unc as rnog_detector_unc


def parse_datetime(value):
    return datetime.datetime.fromisoformat(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--event", default="simulated_event.npz",
                        help="Input .npz file written by 00-simulate.py.")
    parser.add_argument("-o", "--output", default="reconstructed_event.npz",
                        help="Output .npz file for the reconstruction result.")
    parser.add_argument("--n_nuis", "--n-nuis", dest="n_nuis", type=int, default=-1,
                        help="Number of leading detector nuisance parameters to fit (-1 = all).")
    parser.add_argument("--llh_scan_1D", "--llh-scan-1D", dest="llh_scan_1D", action="store_true",
                        help="Run the reconstructor's internal 1D/2D likelihood scans.")
    parser.add_argument("--no-detector-uncertainties", action="store_false",
                        dest="reconstruct_with_uncertainties", default=True,
                        help="Reconstruct with the nominal detector and do not fit nuisance parameters.")
    parser.add_argument("--detector-file", default=None,
                        help="Override the nominal detector file stored in the event file.")
    parser.add_argument("--detector-folder", default=None,
                        help="Override the uncertainty-aware detector folder stored in the event file.")
    parser.add_argument("--detector-prefix", "--detector_prefix", dest="detector_prefix",
                        default="station_11_20230101",
                        help="Filename prefix of the uncertainty-aware detector files.")
    parser.add_argument("--config", default=None,
                        help="Override the simulation/reconstruction config stored in the event file.")
    parser.add_argument("--no-debug", action="store_false", dest="debug", default=True,
                        help="Disable the reconstructor's debug plots/printouts.")
    return parser.parse_args()


def reconstruct(args):

    # Load the simulated event and its metadata:
    with np.load(args.event, allow_pickle=False) as data:
        traces = np.array(data["traces"])
        signal_true = np.array(data["signal_true"])
        trace_start_times = np.array(data["trace_start_times"])
        use_channels = [int(ch) for ch in np.atleast_1d(data["use_channels"])]
        noise_spectrum = np.array(data["noise_spectrum"])
        noise_amplitude = float(data["noise_amplitude"])
        station_id = int(data["station_id"])
        ref_ch = int(data["ref_ch"])
        n_channels = int(data["n_channels"])
        n_samples = int(data["n_samples"])
        sampling_rate = float(data["sampling_rate"])
        E_shower = float(data["E_shower"])
        zenith = float(data["zenith"])
        azimuth = float(data["azimuth"])
        vertex_xyz = np.array(data["vertex_xyz"])
        detector_file = str(data["detector_file"].item())
        detector_folder = str(data["detector_folder"].item())
        detector_time_string = str(data["detector_time"].item())
        event_time_string = str(data["event_time"].item())
        config_file = str(data["config_file"].item())
        min_freq = float(data["min_freq"])
        max_freq = float(data["max_freq"])
        filter_type = str(data["filter_type"].item())
        order_high_pass = int(data["order_high_pass"])
        order_low_pass = int(data["order_low_pass"])

    if args.detector_file is not None:
        detector_file = args.detector_file
    if args.detector_folder is not None:
        detector_folder = args.detector_folder
    if args.config is not None:
        config_file = args.config

    detector_time = parse_datetime(detector_time_string)
    event_time = parse_datetime(event_time_string)

    # Load nominal detector and optionally the uncertainty-aware detector:
    det_nominal = NuRadioReco.detector.RNO_G.rnog_detector.Detector(detector_file = detector_file)
    det_nominal.update(detector_time)

    if args.reconstruct_with_uncertainties:
        det_unc = rnog_detector_unc.UncertaintyAwareDetector(detector_folder = detector_folder,
                                                             prefix = args.detector_prefix)
        det_unc.setup(detector_time)
        det = det_unc
        num_nuisance_parameters = det_unc.get_num_nuisances()
        use_n_leading_detector_nps = args.n_nuis
    else:
        det_unc = None
        det = det_nominal
        num_nuisance_parameters = 0
        use_n_leading_detector_nps = 0

    # Rebuild the event and station from the saved traces:
    evt = Event(1, 1)
    station = Station(station_id)
    for channel_id, trace, trace_start_time in zip(use_channels, traces, trace_start_times):
        channel = Channel(channel_id)
        channel.set_trace(trace, sampling_rate, trace_start_time=float(trace_start_time))
        station.add_channel(channel)
    station.set_station_time(event_time)

    # Filter applied during simulation and reconstruction:
    channel_band_pass_filter = NuRadioReco.modules.channelBandPassFilter.channelBandPassFilter()

    def detector_simulation_filter_amp(evt, station, det):

        channel_band_pass_filter.run(evt, station, det, passband=[min_freq, 1000 * units.GHz],
                                    filter_type=filter_type, order=order_high_pass)
        channel_band_pass_filter.run(evt, station, det, passband=[0, max_freq],
                                    filter_type=filter_type, order=order_low_pass)

    # Initialize likelihood reconstructor:
    reco = neutrinoLikelihoodReconstructor.neutrinoLikelihoodReconstructor()
    reco.begin(
        n_channels,
        n_samples,
        sampling_rate,
        noise_spectrum,
        noise_amplitude,
        config_file = config_file,
        detector_simulation_filter_amp = detector_simulation_filter_amp,
        debug = args.debug
    )
    minus_two_llh_true = reco._function_to_minimize_llh(traces, signal_true)

    # The reconstructor class uses different parameters (that are better for minimization) than the
    # ones we used to simulate the event. Here we convert the vertex position to the spherical coordinates
    # relative to the reference antenna, and find the pulse time relative to the start of the trace:
    vertex_xyz_rel = vertex_xyz - det_nominal.get_relative_position(station_id, ref_ch) - det_nominal.get_absolute_position(station_id)
    vertex_zenith_rel, vertex_azimuth_rel = hp.cartesian_to_spherical(vertex_xyz_rel[0], vertex_xyz_rel[1], vertex_xyz_rel[2])
    vertex_r_rel = np.linalg.norm(vertex_xyz_rel)
    reference_index = use_channels.index(ref_ch)
    pulse_time_guess = np.argmax(abs(traces[reference_index])) / sampling_rate

    # Set initial parameters close to the MC true parameters:
    signal_parameters_initial = [
        E_shower * 1.00,
        zenith + 0.0 * units.deg,
        azimuth - 0.0 * units.deg,
        vertex_r_rel + 0 * units.m,
        vertex_zenith_rel + 0.0 * units.deg,
        vertex_azimuth_rel - 0.0 * units.deg,
        pulse_time_guess
    ]
    num_signal_parameters = len(signal_parameters_initial)

    # Run reconstruction:
    parameters_fit, uncertainties_fit, signal_fit, minus_two_llh_initial, minus_two_llh_fit, p_value_fit = reco.run(
        evt, station, det, signal_parameters_initial,
        use_channels=use_channels, reference_channel=ref_ch, full_output=True,
        likelihood_scan = args.llh_scan_1D, use_n_leading_detector_nps = use_n_leading_detector_nps)

    signal_parameters_fit = parameters_fit[:7]
    nuisance_parameters_fit = parameters_fit[7:]

    shower_reconstructed = list(evt.get_showers())[0]

    # If the fitted -2 LLH is smaller that the -2 LLH of the true signal, the reconstruction
    # is likely to have found the global minimum of the likelihood landscape. If the fit failed,
    # the p-value will be very close to 0:
    print()
    print("-2 LLH of true signal:", minus_two_llh_true)
    print("Initial -2 LLH:", minus_two_llh_initial)
    print("Fitted -2 LLH:", minus_two_llh_fit)
    print("p-value for fitted signal:", p_value_fit)

    print()
    print("True parameters:", [E_shower, zenith, azimuth, vertex_r_rel, vertex_zenith_rel, vertex_azimuth_rel, pulse_time_guess])
    print("Initial parameters:", signal_parameters_initial)
    print("Fitted parameters:", signal_parameters_fit)
    print("Fitted nuisance parameters:", nuisance_parameters_fit)
    print("Uncertainties on fitted parameters:", uncertainties_fit)

    print()
    print("Reconstructed shower parameters (standard NuRadioMC units):")
    for i_param, key in enumerate(shower_reconstructed.get_parameters().keys()):
        if shower_reconstructed.has_parameter_error(key):
            print(key, ":", shower_reconstructed.get_parameter(key), "+/-", shower_reconstructed.get_parameter_error(key))
        else:
            print(key, ":", shower_reconstructed.get_parameter(key))

    # Save the reconstruction result for the likelihood-scan script:
    output_path = Path(args.output)
    if str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": 1,
        "event_file": str(args.event),
        "detector_file": detector_file,
        "detector_folder": detector_folder,
        "detector_prefix": args.detector_prefix,
        "detector_time": detector_time.isoformat(),
        "config_file": config_file,
        "reconstruct_with_uncertainties": args.reconstruct_with_uncertainties,
        "use_n_leading_detector_nps": use_n_leading_detector_nps,
    }
    tmp_output = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_output, "wb") as f:
        np.savez(
            f,
            parameters_fit=parameters_fit,
            signal_parameters_fit=signal_parameters_fit,
            nuisance_parameters_fit=nuisance_parameters_fit,
            uncertainties_fit=uncertainties_fit,
            signal_fit=signal_fit,
            minus_two_llh_true=minus_two_llh_true,
            minus_two_llh_initial=minus_two_llh_initial,
            minus_two_llh_fit=minus_two_llh_fit,
            p_value_fit=p_value_fit,
            signal_parameters_initial=np.asarray(signal_parameters_initial),
            num_signal_parameters=num_signal_parameters,
            num_nuisance_parameters=num_nuisance_parameters,
            reconstruct_with_uncertainties=args.reconstruct_with_uncertainties,
            use_n_leading_detector_nps=use_n_leading_detector_nps,
            station_id=station_id,
            use_channels=np.asarray(use_channels, dtype=int),
            ref_ch=ref_ch,
            n_channels=n_channels,
            n_samples=n_samples,
            sampling_rate=sampling_rate,
            event_file=str(args.event),
            detector_file=detector_file,
            detector_folder=detector_folder,
            detector_prefix=args.detector_prefix,
            detector_time=detector_time.isoformat(),
            config_file=config_file,
            metadata=np.array(json.dumps(metadata))
        )
    os.replace(tmp_output, output_path)
    print(f"Saved reconstruction result to {output_path}")

if __name__ == "__main__":

    args = parse_args()

    reconstruct(args)
