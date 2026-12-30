def scan():

    def reconstruct_event_scan(theta_zenith, theta_azimuth, prev_best_fit_parameters):
        try:
            prev_best_fit_signal_parameters = prev_best_fit_parameters[:num_signal_parameters]

            # Reconstruct the event for a given zenith and azimuth, using the best-fit parameters 
            # of the last successful fit as initial guess:
            if reconstruct_with_uncertainties:
                det_unc = rnog_detector_unc.UncertaintyAwareDetector(detector_folder = det_unc_path)
                det_unc.setup(detector_time)
            else:
                det_nominal = NuRadioReco.detector.RNO_G.rnog_detector.Detector(detector_file = det_nominal_path)
                det_nominal.update(detector_time)

            evt = Event(1, 1)
            signal_parameters_initial = np.copy(prev_best_fit_signal_parameters)
            signal_parameters_initial[1] = theta_zenith
            signal_parameters_initial[2] = theta_azimuth
            reco = neutrinoLikelihoodReconstructor.neutrinoLikelihoodReconstructor()
            reco.begin(
                n_channels,
                n_samples,
                sampling_rate,
                np.abs(filt),
                noise_amplitude,
                config_file = "./neutrino_reco_sim_config_with_uncertainties.yaml",
                detector_simulation_filter_amp = detector_simulation_filter_amp,
                additional_fixed_parameters = [1, 2],
                debug = False
            )
            parameters_fit, uncertainties_fit, signal_fit, minus_two_llh_initial, minus_two_llh_fit, p_value_fit = reco.run(
                evt, station, det_unc if reconstruct_with_uncertainties else det_nominal, signal_parameters_initial, use_channels=use_channels, reference_channel=ref_ch, full_output=True, use_n_leading_detector_nps = args.n_nuis)
            return parameters_fit, minus_two_llh_fit, parameters_fit
        except Exception:
            traceback.print_exc()
            print(f"Reconstruction failed for zenith={theta_zenith:.4g}, azimuth={theta_azimuth:.4g}; recording NaN.")
            nan_parameters = np.full(num_signal_parameters + num_nuisance_parameters, np.nan)
            # Use the previous set of parameters as seed for the next fits, such that failures
            # do not propagate
            return nan_parameters, np.nan, np.copy(prev_best_fit_parameters)


if __name__ == "__main__":

    # TODO: parse arguments
    # - event (path to signal)
    # - azimuths (list)
    # - zeniths (list)
    # - outfile
