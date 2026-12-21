
"""Simulate a single neutrino event and save the noisy traces plus truth information.

The output is a single ``.npz`` file that can be read by the reconstruction and
likelihood-scan scripts. Arrays are stored in the internal NuRadioReco units.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import scipy.integrate
import matplotlib.pyplot as plt
from radiotools import helper as hp

from NuRadioReco.utilities import units, signal_processing
from NuRadioReco.modules.channelGenericNoiseAdder import channelGenericNoiseAdder
from NuRadioReco.modules.likelihood_reconstruction import shower_simulator
from NuRadioReco.framework.event import Event
import NuRadioReco.modules.channelBandPassFilter
import NuRadioReco.detector.RNO_G.rnog_detector

DEFAULT_DETECTOR_FILE = "/cvmfs/rnog.opensciencegrid.org/support_files/calibration/v0.0/station_11/2023-01-01/station_11_20230101_calibrated.json.xz"
DEFAULT_DETECTOR_FOLDER = "/cvmfs/rnog.opensciencegrid.org/support_files/calibration/v0.0/station_11/2023-01-01/station_11_20230101_uncertainties/"
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "neutrino_reco_sim_config_with_uncertainties.yaml"


def parse_datetime(value):
    return datetime.datetime.fromisoformat(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", default="simulated_event.npz",
                        help="Output .npz file for the simulated event.")
    parser.add_argument("--detector-file", default=DEFAULT_DETECTOR_FILE,
                        help="Nominal RNO-G detector description.")
    parser.add_argument("--detector-folder", default=DEFAULT_DETECTOR_FOLDER,
                        help="Folder with the uncertainty-aware detector variations (stored for later scripts).")
    parser.add_argument("--detector-time", default="2023-03-01",
                        help="Detector time in ISO format.")
    parser.add_argument("--event-time", default="2022-07-01",
                        help="Event time in ISO format.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_FILE),
                        help="Simulation/reconstruction YAML config.")
    parser.add_argument("--station-id", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2, help="Seed for the noise generator.")
    parser.add_argument("--energy-pev", type=float, default=200.0)
    parser.add_argument("--zenith-deg", type=float, default=90.0)
    parser.add_argument("--azimuth-deg", type=float, default=135.0)
    parser.add_argument("--vertex-r-km", type=float, default=1.0)
    parser.add_argument("--vertex-zenith-offset-deg", type=float, default=58.0,
                        help="Vertex zenith = shower zenith + this offset.")
    parser.add_argument("--vertex-azimuth-deg", type=float, default=None,
                        help="Vertex azimuth. Defaults to the shower azimuth.")
    parser.add_argument("--vertex-time-ns", type=float, default=0.0)
    parser.add_argument("--charge-excess-profile-id", type=int, default=5)
    parser.add_argument("--pre-pulse-time-ns", type=float, default=80.0)
    parser.add_argument("--noise-temperature-kelvin", type=float, default=300.0)
    parser.add_argument("--plot-output", default="simulated_traces.png",
                        help="Path for the trace plot.")
    parser.add_argument("--no-plot", action="store_true", help="Do not save the trace plot.")
    return parser.parse_args()


def simulate(args):

    # Load nominal detector
    det_nominal_path = args.detector_file
    detector_time = parse_datetime(args.detector_time)
    det_nominal = NuRadioReco.detector.RNO_G.rnog_detector.Detector(detector_file = det_nominal_path)
    det_nominal.update(detector_time)

    evt = Event(1, 1)
    station_id = args.station_id
    n_channels_total = det_nominal.get_number_of_channels(station_id)
    n_samples = det_nominal.get_number_of_samples(station_id, 0)
    sampling_rate = det_nominal.get_sampling_frequency(station_id, 0)
    use_channels = [0, 1, 2, 3, 4, 8, 5, 6, 7, 9, 10, 11, 21, 22, 23]
    ref_ch = 0 
    n_channels = len(use_channels)

    filter_type = "butter"
    min_freq = 80 * units.MHz
    order_high_pass = 2
    max_freq = 500 * units.MHz
    order_low_pass = 8
    frequencies = np.fft.rfftfreq(n_samples, 1/sampling_rate)
    filt = signal_processing.get_filter_response(frequencies, [min_freq, max_freq], "butter", 8)
    bandwidth = scipy.integrate.trapezoid(np.abs(filt) ** 2, frequencies)
    noise_temperature = args.noise_temperature_kelvin * units.kelvin
    noise_amplitude = signal_processing.calculate_vrms_from_temperature(noise_temperature, bandwidth)

    filter_settings_low = {'passband': [0 * units.MHz, max_freq],
                                'filter_type': 'butter',
                                'order': 10}
    filter_settings_high = {'passband': [min_freq, 1000 * units.MHz],
                                'filter_type': 'butter',
                                'order': 5}

    channel_band_pass_filter = NuRadioReco.modules.channelBandPassFilter.channelBandPassFilter()
    channel_generic_noise_adder = channelGenericNoiseAdder()
    channel_generic_noise_adder.begin(seed=args.seed)

    def detector_simulation_filter_amp(evt, station, det):

        channel_band_pass_filter.run(evt, station, det, passband=[min_freq, 1000 * units.GHz],
                                    filter_type=filter_type, order=order_high_pass)
        channel_band_pass_filter.run(evt, station, det, passband=[0, max_freq],
                                    filter_type=filter_type, order=order_low_pass)

    event_time = parse_datetime(args.event_time)
    signal_model = shower_simulator.ShowerSimulator(
                config_file = args.config,
                det = det_nominal,
                station_id = station_id,
                reference_channel = ref_ch,
                evt_time = event_time,
                use_channels = use_channels,
                detector_simulation_filter_amp = detector_simulation_filter_amp,
                pre_pulse_time = args.pre_pulse_time_ns * units.ns
            )

    # Simple neutrino event that is likely to give a strong signal in the detector:
    E_shower = args.energy_pev * units.PeV
    zenith = args.zenith_deg * units.deg
    azimuth = args.azimuth_deg * units.deg
    vertex_r = args.vertex_r_km * units.km
    vertex_zenith_temp = zenith + args.vertex_zenith_offset_deg * units.deg # the same as zenith plus Cherenkov angle
    if args.vertex_azimuth_deg is None:
        vertex_azimuth_temp = azimuth
    else:
        vertex_azimuth_temp = args.vertex_azimuth_deg * units.deg

    vertex_xyz = hp.spherical_to_cartesian(vertex_zenith_temp, vertex_azimuth_temp) * vertex_r \
            + det_nominal.get_relative_position(station_id, ref_ch) + det_nominal.get_absolute_position(station_id)
    vertex_time = args.vertex_time_ns * units.ns
    charge_excess_profile_id = args.charge_excess_profile_id

    # Simulate the event:
    station, traces, trace_start_times = signal_model.simulate_single_shower(
        energy = E_shower,
        zenith = zenith,
        azimuth = azimuth,
        vertex = vertex_xyz,
        vertex_time = vertex_time,
        type = "HAD",
        charge_excess_profile_id = charge_excess_profile_id,
        trace_start_times = None # <- Automatically calculates start times based on pulse in reference antenna
    )

    # Save true signal:
    signal_true = np.copy(traces)

    # Add noise to the traces:
    for i_channel, channel in enumerate(station.iter_channels()):
        trace = channel.get_trace()
        trace += channel_generic_noise_adder.bandlimited_noise_from_spectrum(
            len(trace), channel.get_sampling_rate(), filt, amplitude=noise_amplitude, type='rayleigh')
        channel.set_trace(trace, sampling_rate=channel.get_sampling_rate())
        traces[i_channel] = trace

    # Plot the traces:
    if not args.no_plot:
        fig, ax = plt.subplots(n_channels, 1, figsize=[10, 2*n_channels], sharex=True)
        for i_channel, channel in enumerate(station.iter_channels()):
            trace = channel.get_trace()
            time_axis = np.arange(len(trace)) * 1/channel.get_sampling_rate() + channel.get_trace_start_time()
            ax[i_channel].plot(time_axis, trace, label=f"Channel {channel.get_id()}")
            ax[i_channel].legend()
            #ax[i_channel].set_xlim(0, max(time_axis))
            if i_channel == n_channels - 1: ax[i_channel].set_xlabel("Time [ns]")
            ax[i_channel].set_ylabel("Voltage [V]")
        plt.tight_layout()
        plt.savefig(args.plot_output, dpi=300)
        plt.close()

    # Save the simulated event. The noisy traces, noiseless truth signal and
    # trace start times are arrays; all other values are saved as scalars so the
    # reconstruction and scan scripts can reconstruct the station and settings.
    output_path = Path(args.output)
    if str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": 1,
        "detector_file": str(det_nominal_path),
        "detector_folder": str(args.detector_folder),
        "detector_time": detector_time.isoformat(),
        "event_time": event_time.isoformat(),
        "sim_config_file": str(args.config),
        "station_id": station_id,
        "use_channels": use_channels,
        "reference_channel": ref_ch,
        "seed": args.seed,
    }
    tmp_output = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_output, "wb") as f:
        np.savez(
            f,
            traces=traces,
            signal_true=signal_true,
            trace_start_times=trace_start_times,
            use_channels=np.asarray(use_channels, dtype=int),
            frequencies=frequencies,
            noise_spectrum=np.abs(filt),
            noise_amplitude=noise_amplitude,
            noise_temperature=noise_temperature,
            bandwidth=bandwidth,
            station_id=station_id,
            ref_ch=ref_ch,
            n_channels=n_channels,
            n_samples=n_samples,
            sampling_rate=sampling_rate,
            E_shower=E_shower,
            zenith=zenith,
            azimuth=azimuth,
            vertex_r=vertex_r,
            vertex_zenith_temp=vertex_zenith_temp,
            vertex_azimuth_temp=vertex_azimuth_temp,
            vertex_xyz=vertex_xyz,
            vertex_time=vertex_time,
            charge_excess_profile_id=charge_excess_profile_id,
            detector_file=str(det_nominal_path),
            detector_folder=str(args.detector_folder),
            detector_time=detector_time.isoformat(),
            event_time=event_time.isoformat(),
            config_file=str(args.config),
            min_freq=min_freq,
            max_freq=max_freq,
            filter_type=filter_type,
            order_high_pass=order_high_pass,
            order_low_pass=order_low_pass,
            seed=args.seed,
            metadata=np.array(json.dumps(metadata))
        )
    os.replace(tmp_output, output_path)
    print(f"Saved simulated event to {output_path}")

if __name__ == "__main__":

    args = parse_args()

    # Run simulation
    simulate(args)
