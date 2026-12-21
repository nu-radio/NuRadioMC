
def reconstruct():
    # Initialize likelihood reconstructor:
    reco = neutrinoLikelihoodReconstructor.neutrinoLikelihoodReconstructor()
    reco.begin(
        n_channels,
        n_samples,
        sampling_rate,
        np.abs(filt),
        noise_amplitude,
        config_file = "./neutrino_reco_sim_config_with_uncertainties.yaml",
        detector_simulation_filter_amp = detector_simulation_filter_amp,
        debug = True
    )
    minus_two_llh_true = reco._function_to_minimize_llh(traces, signal_true)

    # The reconstructor class uses different parameters (that are better for minimization) than the
    # ones we used to simulate the event. Here we convert the vertex position to the spherical coordinates
    # relative to the reference antenna, and find the pulse time relative to the start of the trace:
    vertex_xyz_rel = vertex_xyz - det_nominal.get_relative_position(station_id, ref_ch) - det_nominal.get_absolute_position(station_id)
    vertex_zenith_rel, vertex_azimuth_rel = hp.cartesian_to_spherical(vertex_xyz_rel[0], vertex_xyz_rel[1], vertex_xyz_rel[2])
    vertex_r_rel = np.linalg.norm(vertex_xyz_rel)
    pulse_time_guess = np.argmax(abs(traces[ref_ch])) / sampling_rate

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
    num_nuisance_parameters = det_unc.get_num_nuisances()

    # Run reconstruction:

    parameters_fit, uncertainties_fit, signal_fit, minus_two_llh_initial, minus_two_llh_fit, p_value_fit = reco.run(
        evt, station, det_unc if reconstruct_with_uncertainties else det_nominal, signal_parameters_initial, 
        use_channels=use_channels, reference_channel=ref_ch, full_output=True, 
        likelihood_scan = args.llh_scan_1D, use_n_leading_detector_nps = args.n_nuis)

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
    print("True parameters:", [E_shower, zenith, azimuth, vertex_r_rel, vertex_zenith_rel, vertex_azimuth_rel, 100*units.ns])
    print("Initial parameters:", signal_parameters_initial)
    print("Fitted parameters:", signal_parameters_fit)
    print("Fitted nuisance parameters:", nuisance_parameters_fit)
    print("Uncertainties on fitted parameters:", uncertainties_fit)

    print()
    print("Reconstructed shower parmaeters (standard NuRadioMC units):")
    for i_param, key in enumerate(shower_reconstructed.get_parameters().keys()):
        if shower_reconstructed.has_parameter_error(key):
            print(key, ":", shower_reconstructed.get_parameter(key), "+/-", shower_reconstructed.get_parameter_error(key))
        else:
            print(key, ":", shower_reconstructed.get_parameter(key))

if __name__ == "__main__":
    
    # TODO: parse arguments here

    reconstruct()
