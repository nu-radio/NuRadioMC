
def simulate(args):

    # Load nominal detector
    det_nominal = NuRadioReco.detector.RNO_G.rnog_detector.Detector(detector_file = det_nominal_path)
    detector_time = datetime.datetime(2023, 3, 1)
    det_nominal.update(detector_time)

    evt = Event(1, 1)
    station_id = 11 
    n_channels_total = det_nominal.get_number_of_channels(station_id)
    n_samples = det_nominal.get_number_of_samples(station_id, 0)
    sampling_rate = det_nominal.get_sampling_frequency(station_id, 0)
    use_channels = [0, 1, 2, 3, 5, 6, 7, 9, 10, 22, 23]  # only Vpols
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
    noise_amplitude = signal_processing.calculate_vrms_from_temperature(300 * units.kelvin, bandwidth)

    filter_settings_low = {'passband': [0 * units.MHz, max_freq],
                                'filter_type': 'butter',
                                'order': 10}
    filter_settings_high = {'passband': [min_freq, 1000 * units.MHz],
                                'filter_type': 'butter',
                                'order': 5}

    def detector_simulation_filter_amp(evt, station, det):

        channelBandPassFilter.run(evt, station, det, passband=[min_freq, 1000 * units.GHz],
                                    filter_type=filter_type, order=order_high_pass)
        channelBandPassFilter.run(evt, station, det, passband=[0, max_freq],
                                    filter_type=filter_type, order=order_low_pass)

    signal_model = shower_simulator.ShowerSimulator(
                config_file = "./neutrino_reco_sim_config_with_uncertainties.yaml",
                det = det_nominal,
                station_id = station_id,
                reference_channel = ref_ch,
                evt_time = datetime.datetime(2022, 7, 1),
                use_channels = use_channels,
                detector_simulation_filter_amp = detector_simulation_filter_amp,
                pre_pulse_time = 80 * units.ns
            )

    # Simple neutrino event that is likely to give a strong signal in the detector:
    E_shower = 200 * units.PeV
    zenith = 90 * units.deg
    azimuth = 135 * units.deg
    vertex_r = 1 * units.km
    vertex_zenith_temp = 90 * units.deg + 58 * units.deg # the same as zenith plus Cherenkov angle
    vertex_azimuth_temp = 135 * units.deg # the same as azimuth
    vertex_xyz = hp.spherical_to_cartesian(vertex_zenith_temp, vertex_azimuth_temp) * vertex_r \
            + det_nominal.get_relative_position(station_id, ref_ch) + det_nominal.get_absolute_position(station_id)
    vertex_time = 0

    # Simulate the event:
    station, traces, trace_start_times = signal_model.simulate_single_shower(
        energy = E_shower,
        zenith = zenith,
        azimuth = azimuth,
        vertex = vertex_xyz,
        vertex_time = vertex_time,
        type = "HAD",
        charge_excess_profile_id = 5,
        trace_start_times = None # <- Automatically calculates start times based on pulse in reference antenna
    )

    # Save true signal:
    signal_true = np.copy(traces)

    # Add noise to the traces:
    for i_channel, channel in enumerate(station.iter_channels()):
        trace = channel.get_trace()
        trace += channelGenericNoiseAdder.bandlimited_noise_from_spectrum(
            len(trace), channel.get_sampling_rate(), filt, amplitude=noise_amplitude, type='rayleigh')
        channel.set_trace(trace, sampling_rate=channel.get_sampling_rate())
        traces[i_channel] = trace

    # Plot the traces:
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
    plt.savefig("simulated_traces.png", dpi=300)
    plt.close()

    # TODO: save simulated event here

if __name__ == "__main__":

    # TODO: parse arguments here

    # Run simulation
    simulate()
