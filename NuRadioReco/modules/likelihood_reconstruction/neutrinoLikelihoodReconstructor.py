from NuRadioReco.modules.base.module import register_run

import os
import numpy as np
import matplotlib.pyplot as plt
import scipy as scp

from NuRadioReco.utilities import units, fft, minimization, matched_filter
from NuRadioReco.framework.parameters import stationParameters as stnp
from NuRadioReco.framework.parameters import showerParameters as shp
import NuRadioReco.modules.efieldToVoltageConverter
import NuRadioReco.modules.channelBandPassFilter
import NuRadioReco.modules.electricFieldBandPassFilter
import NuRadioReco.modules.channelLengthAdjuster
from NuRadioReco.modules.likelihood_reconstruction import likelihood_calculator
from NuRadioReco.modules.likelihood_reconstruction.shower_simulator import ShowerSimulator
from radiotools import helper as hp
from NuRadioReco.detector.RNO_G.rnog_detector_unc import UncertaintyAwareDetector

efieldToVoltageConverter = NuRadioReco.modules.efieldToVoltageConverter.efieldToVoltageConverter()
efieldToVoltageConverter.begin(pre_pulse_time=200*units.ns, post_pulse_time=200*units.ns, caching=False)
channelBandPassFilter = NuRadioReco.modules.channelBandPassFilter.channelBandPassFilter()
channelBandPassFilter.begin()
electricFieldBandPassFilter = NuRadioReco.modules.electricFieldBandPassFilter.electricFieldBandPassFilter()
channelLengthAdjuster = NuRadioReco.modules.channelLengthAdjuster.channelLengthAdjuster()

import logging
logger = logging.getLogger('NuRadioReco.neutrinoLikelihoodReconstructor')

class neutrinoLikelihoodReconstructor:
    """
    Class for reconstructing a neutrino shower in a station. This class forward-folds a simulated hadronic
    shower E-field calculated using the Alvarez2009 parameterization through the detector response and compares
    it to a data traces in the provided station object using a likelihood objective function. The -2DeltaLLH is
    minimized in two stages, first using a matched filter (profiling over amplitude and time) to fit the shape
    of the signal and second a -2DeltaLLH minimization to fine-tune the reconstructed parameters. The likelihood
    is calculated using the spectrum of the noise, which enables correct error estimates of reconstructed parameters.

    In the current implementation of this class, the initial guess of the signal parameters needs to be very close
    to the true parameter values. A good guess for the vertex position can be found with interferometric vertex
    reconstruction modules. The time can be estimated from the peak of the trace of the reference antenna, and it is
    anyway profiled over in the first fitting stage. The energy probably doesn't need a good guess, since it is also
    profiled over analytically in the first fitting stage. Finally, educated guesses of the neutrino arrival direction
    can be obtained by assuming that we observe the signal close to the Cherenkov cone (i.e., signal launch angle + ~56 deg)

    For a full description of the method, see https://arxiv.org/abs/2510.21925.
    """

    def __init__(self):
        pass

    def begin(
            self,
            n_channels,
            n_samples,
            sampling_rate,
            noise_spectra,
            Vrms,
            config_file,
            detector_simulation_filter_amp = None,
            signal_search_width = 30 * units.ns,
            n_grid_matched_filter = 200,
            overwrite_speedup_options = True,
            use_chi2 = False,
            debug = False,
            additional_fixed_parameters = [],
            ):
        """

        Parameters
        ----------
            n_channels: int
                Number of channels to be used in the reconstruction

            n_samples: int
                Number of samples in the traces

            sampling_rate: float
                Sampling rate of the traces

            noise_spectra: np.ndarray
                Noise spectrum for each channel to be used for the likelihood calculation, i.e., sqrt(mean(abs(rfft(noise_traces))^2)).
                The overall normalizations of the spectra are ignored and set through the parameter Vrms.

            Vrms: float
                RMS of the noise in each channel. Used for the likelihood calculation

            config_file: string
                path to the simulation config file to use for the reconstruction signal model

            detector_simulation_filter_amp: function, optional
                Function to use as the _detector_simulation_filter_amp in the simulation class, e.g,
                hardware response and/or bandpass filter of the detector.

            signal_search_width: float, optional
                The width of the window to search for the signal in relative to the initial guess pulse_time. This is used as
                the width of the matched filter time grid, which will be profiled over in the first stage of the fit. And it
                is used as the bound in the final -2LLH minimization. If the peak of the signal in the trace is within the
                initial guess of the pulse_time +/- signal_search_width, the fit is likely to converge to a good minimum.
                Default: 30 * units.ns

            n_grid_matched_filter: int, optional
                Number of grid points to divide the matched filter time grid into. It is recommended that the matched filter time
                steps are at least a factor of 2 smaller than the detector sampling rate. Default: 200

            overwrite_speedup_options: bool, optional
                Some speedup options cause discrete jumps in the signal traces and hence the likelihood. This can cause the
                minimizer to get stuck in local minima and fail. The speedup options overwritten in the config file are:
                - delta_C_cut: set to 180 deg to not cut out the signal for any viewing angle
                - min_efield_amplitude: set to 0 to run the simulation for any efield amplitude
                - distance_cut: set to False to run simulation for any distance

            use_chi2: bool, optional
                Whether to use chi2 minimization instead of likelihood. Mostly used for debugging and method comparison.

            additional_fixed_parameters: list[int] or int, optional
                List of additional parameters to fix during the fit. The signal parameters are indexed as follows:
                0: energy, 1: zenith, 2: azimuth, 3: vertex_r_rel, 4: vertex_theta_rel, 5: vertex_phi_rel, 6: pulse_time.
                Detector nuisance parameters (when an ``UncertaintyAwareDetector`` is used) follow at indices
                7, 8, ... and can be fixed in the same way.
                If a single integer is provided, it will be converted to a list with one element.
                This is, e.g., useful to fix the neutrino zenith and azimuth angles for an externally performed profile
                likelihood scan by setting additional_fixed_parameters = [1, 2].

            use_n_leading_detector_nps: int, optional
                Only used if ``det`` passed to `run` is an ``UncertaintyAwareDetector``. Number of leading detector
                nuisance parameters (ordered by ascending variation id) to keep free in the fit; the remaining
                nuisance parameters are fixed to zero. Set to -1 to fit all nuisance parameters, or 0 (default) to
                fix all of them. A nonzero value with a regular detector raises a ``RuntimeError``.

            debug: bool, optional
                Extra plots and printouts for debugging
        """

        self.n_channels = n_channels
        self.n_samples = n_samples
        self.sampling_rate = sampling_rate
        self.Vrms = Vrms
        self.use_chi2 = use_chi2
        self.debug = debug
        self.config_file = config_file
        self.overwrite_speedup_options = overwrite_speedup_options
        self.additional_fixed_parameters = additional_fixed_parameters

        self.signal_search_width = signal_search_width
        self.delta_t = 1 / self.sampling_rate
        self.delta_t_array_matched_filter = np.linspace(-signal_search_width, signal_search_width, n_grid_matched_filter)
        self.i_shift_cc = (np.arange(-int(signal_search_width / self.delta_t), int(signal_search_width / self.delta_t) + 1)).astype(int)
        self.frequencies = np.fft.rfftfreq(self.n_samples, 1. / self.sampling_rate)

        # Initialize likelihood calculator:
        self.likelihood_calculator = likelihood_calculator.LikelihoodCalculator(
            n_antennas = self.n_channels,
            n_samples = self.n_samples,
            sampling_rate = self.sampling_rate,
            matrix_inversion_method = "pseudo_inv",
            threshold_amplitude = 0.1
        )
        self.likelihood_calculator.initialize_with_spectra(noise_spectra, self.Vrms)
        self.noise_psd = self.likelihood_calculator.noise_psd

        # Initialize matched filter:
        self.matched_filter = matched_filter.MatchedFilter(
            n_samples = self.n_samples,
            sampling_rate = self.sampling_rate,
            n_antennas = self.n_channels,
            noise_power_spectral_density = self.noise_psd,
            spectra_threshold_fraction = 0.1
        )

        self.detector_simulation_filter_amp = detector_simulation_filter_amp

    @register_run()
    def run(
        self,
        evt,
        station,
        det,
        signal_parameters_initial,
        charge_excess_profile_id = 0,
        use_channels = None,
        reference_channel = 0,
        two_step_optimization = True,
        full_output = True,
        bounds = None,
        likelihood_scan = False,
        use_n_leading_detector_nps = 0
        ):
        """
        Run the likelihood reconstruction to fit a hadronic shower signal model to the traces in the station object.

        The reconstructed values are saved to the station and a shower object which is added to the station.
        If ``full_output`` is ``True``, the reconstructed parameters, likelihood values, and fit p-values are returned.

        Parameters
        ----------
        evt : NuRadioReco.framework.event.Event
            The event to run the module on.
        station : NuRadioReco.framework.station.Station
            The station object containing the channels with the data traces.
        det : NuRadioReco.framework.detector.Detector or UncertaintyAwareDetector
            The detector description. If an ``UncertaintyAwareDetector`` is provided, its nuisance
            parameters are included in the fit (see ``begin`` and ``use_n_leading_detector_nps``).
        signal_parameters_initial : np.ndarray
            Initial guess of the parameters for the reconstruction. The array should contain seven values in the
            order ``[energy, zenith, azimuth, vertex_r_rel, vertex_theta_rel, vertex_phi_rel, pulse_time]``.
            The first three describe the shower energy and direction, the next three describe the shower vertex
            relative to the reference antenna, and the last value is the approximate pulse time relative to the
            trace start.
        charge_excess_profile_id : int, optional
            ID of the charge excess profile to use in the shower simulation. Not used for Alvarez2009.
        use_channels : list, optional
            List of channel IDs to be used for the reconstruction. If ``None``, all channels are used.
        reference_channel : int, optional
            Index of the reference channel for the reconstruction.
        two_step_optimization : bool, optional
            If ``True``, the reconstruction performs two minimizations. The first uses a matched filter approach to
            profile over amplitude and time for every step of the minimization, and the fit is then fine-tuned in a
            second ``-2LLH`` fit. If ``False``, the first step is skipped.
        full_output : bool, optional
            If ``True``, return the reconstructed signal, the signal parameters and the minus two log-likelihood of
            the reconstructed signal.
        bounds : np.ndarray, optional
            Bounds for the parameters to reconstruct. If set to None, the default values are used:
            - energy: 1 PeV to 100 EeV
            - zenith: 0 to 180 deg
            - azimuth: -360 to 360 deg
            - vertex_r_rel: 20 m to 5 km
            - vertex_theta_rel: 90 to 180 deg
            - vertex_phi_rel: -360 to 360 deg
            - pulse_time: initial guess +/- self.signal_search_width
            - detector nuisance parameters (if present): -5 to 5 sigma
        likelihood_scan : bool, optional
            If ``True``, non-profiled 1D likelihood scans are performed for each parameter and a 2D scan in
            zenith/azimuth around the fitted values. The plots are saved to the current working directory. This is
            useful for debugging, checking the fit quality, and the stability of the signal model.
        use_n_leading_detector_nps : int, optional
            Number of leading detector nuisance parameters to fit if ``det`` is an ``UncertaintyAwareDetector``.
            See `begin` for details. Default: 0 (all fixed).

        Returns
        -------
        parameters_fit: np.ndarray
            The best fit parameters of the signal model, followed by the fitted detector nuisance parameters
            when an ``UncertaintyAwareDetector`` is used.
            Only returned if `full_output` enabled

        uncertainties_fit: np.ndarray
            Estimated marginalized uncertainties on the fitted parameters using the Fisher
            information matrix.
            Only returned if `full_output` enabled

        signal_fit: np.ndarray
            The reconstructed signal in the readout traces.
            Only returned if `full_output` enabled

        minus_two_llh_initial: float
            The minus two log-likelihood value of the initial guess parameters.
            Only returned if `full_output` enabled

        minus_two_llh_fit: float
            The minus two log-likelihood value of the reconstructed signal.
            Only returned if `full_output` enabled

        p_value_fit: float
            The goodness-of-fit p-value of the reconstructed signal. This is calculated from minus_two_llh_fit
            and the degrees of freedom in the likelihood_calculator.
            Only returned if `full_output` enabled
        """

        if use_n_leading_detector_nps > 0:
            print(f"Keeping only the first {use_n_leading_detector_nps} detector nuisance parameters")

        if isinstance(det, UncertaintyAwareDetector):
            with_det_uncertainty = True
            num_nuis = det.get_num_nuisances()
            nuis_initial = np.zeros(num_nuis)
            det.set_nuisance_values(nuis_initial)
        else:
            with_det_uncertainty = False
            if use_n_leading_detector_nps != 0:
                raise RuntimeError("You need to pass an 'UncertaintyAwareDetector' if you want to propagate detector uncertainties!")

            nuis_initial = []
            num_nuis = 0

        num_signal_parameters = len(signal_parameters_initial)
        assert num_signal_parameters == 7

        parameters_initial = np.concat([signal_parameters_initial, nuis_initial])

        # Keep certain NPs fixed, if requested
        first_np_fixed = use_n_leading_detector_nps if use_n_leading_detector_nps >= 0 else num_nuis
        for np_fixed in range(first_np_fixed, num_nuis):
            var_id = num_signal_parameters + np_fixed
            self.additional_fixed_parameters.append(var_id)
        self.additional_fixed_parameters = list(set(self.additional_fixed_parameters))

        if use_channels is None:
            use_channels = station.get_channel_ids()

        reference_index = np.argmax(use_channels == reference_channel)

        traces = []
        trace_start_times = []
        for channel in station.iter_channels(use_channels=use_channels):
            traces.append(channel.get_trace())
            trace_start_times.append(channel.get_trace_start_time())
        traces = np.array(traces)

        assert len(use_channels) == self.n_channels, "Number of channels in use_channels does not match n_channels in begin()"
        assert traces.shape[-1] == self.n_samples, "Number of samples in traces does not match n_samples in begin()"
        assert channel.get_sampling_rate() == self.sampling_rate, "Sampling rate of channel does not match sampling rate in begin()"

        # Define signal function with initial detector geometry
        signal_model = ShowerSimulator(
            station_id = station.get_id(),
            config_file = self.config_file,
            detector_simulation_filter_amp = self.detector_simulation_filter_amp,
            det = det.as_detector() if with_det_uncertainty else det,
            reference_channel = reference_channel,
            evt_time = station.get_station_time(),
            use_channels = use_channels,
            pre_pulse_time = 100 * units.ns # not used
        )

        if self.overwrite_speedup_options:
            signal_model.config['speedup']['delta_C_cut'] = 180 * units.deg
            signal_model.config['speedup']['min_efield_amplitude'] = 0
            signal_model.config['speedup']['distance_cut'] = False

        def signal_model_wrapper(parameters):

            if with_det_uncertainty:
                nuis_values = parameters[num_signal_parameters:]
                assert len(nuis_values) == num_nuis
                print("setting the following nuisance parameters")
                print(nuis_values)
                det.set_nuisance_values(nuis_values)
                signal_model.set_detector(det.as_detector())

            signal_station, signal_traces = signal_model.simulate_single_shower_forward_folding(
                energy = parameters[0],
                zenith = parameters[1],
                azimuth = parameters[2],
                vertex_r_rel = parameters[3],
                vertex_theta_rel = parameters[4],
                vertex_phi_rel = parameters[5],
                pulse_time = parameters[6],
                type = "HAD",
                trace_start_times = trace_start_times,
                charge_excess_profile_id = charge_excess_profile_id,
            )
            return signal_traces

        self.matched_filter.set_data(traces)

        if self.debug:
            # plot initial signal for debugging:
            signal_initial = signal_model_wrapper(parameters_initial)
            t_array = trace_start_times[0] + np.arange(0, self.n_samples) * self.delta_t
            fig_1, ax_1 = plt.subplots(self.n_channels, 1, figsize=(10, self.n_channels*2.5))
            for i_ch in range(self.n_channels):
                ax_1[i_ch].plot(t_array, traces[i_ch], label="Data")
                ax_1[i_ch].plot(t_array, signal_initial[i_ch], ls="--", label="Initial guess signal")
                ax_1[i_ch].set_ylabel("Voltage [V]")
                ax_1[i_ch].set_xlim(t_array[0], t_array[-1])
            ax_1[0].legend()
            ax_1[-1].set_xlabel("Time [s]")
            plt.tight_layout()
            plt.savefig("debug_neutrinoLikelihoodReconstructor.png")

            # Plot the spectra of the data and initial signal and likelihood calcualtor:
            fig_2, ax_2 = plt.subplots(self.n_channels, 1, figsize=(10, self.n_channels*2.5))
            for i_ch in range(self.n_channels):
                data_spectrum = np.abs(fft.time2freq(traces[i_ch], self.sampling_rate))
                signal_spectrum = np.abs(fft.time2freq(signal_initial[i_ch], self.sampling_rate))
                ax_2[i_ch].plot(self.frequencies, data_spectrum, label="Data")
                ax_2[i_ch].plot(self.frequencies, signal_spectrum, ls="--", label="Initial guess signal")
                ax_2[i_ch].plot(self.frequencies, self.likelihood_calculator.spectra[i_ch], color="k", ls=":", label="Assumed spectrum for likelihood")
                ax_2[i_ch].set_ylabel("Amplitude [V]")
                ax_2[i_ch].set_xlim(self.frequencies[0], self.frequencies[-1])
            ax_2[0].legend()
            ax_2[-1].set_xlabel("Frequency [Hz]")
            plt.tight_layout()
            plt.savefig("debug_neutrinoLikelihoodReconstructor_spectra.png")

        minus_two_llh_initial, minus_two_llh_fit, parameters_fit, uncertainties_fit = self._reconstruct_signal(traces, signal_model_wrapper, signal_parameters_initial, nuis_parameters_initial = nuis_initial, two_step_optimization=two_step_optimization, bounds=bounds, likelihood_scan=likelihood_scan)

        signal_fit = signal_model_wrapper(parameters_fit)

        if self.debug:
            for i_ch in range(self.n_channels):
                ax_1[i_ch].plot(t_array, signal_fit[i_ch], ls=":",label="Fitted signal")
                if i_ch == 0:
                    ax_1[i_ch].legend()
            fig_1.savefig("debug_neutrinoLikelihoodReconstructor.png")
            fig_1.show()

            for i_ch in range(self.n_channels):
                signal_spectrum = np.abs(fft.time2freq(signal_fit[i_ch], self.sampling_rate))
                ax_2[i_ch].plot(self.frequencies, signal_spectrum, ls=":", label="Fitted signal")
                if i_ch == 0:
                    ax_2[i_ch].legend()
            fig_2.savefig("debug_neutrinoLikelihoodReconstructor_spectra.png")
            fig_2.show()
            plt.close()

        # Convert fitted parameters to shower parameters:
        det_fitted = det.as_detector() if with_det_uncertainty else det

        rec_energy = parameters_fit[0]
        rec_zenith = parameters_fit[1]
        rec_azimuth = parameters_fit[2]
        rec_vertex_r_rel = parameters_fit[3]
        rec_vertex_theta_rel = parameters_fit[4]
        rec_vertex_phi_rel = parameters_fit[5]
        rec_vertex_xyz_rel = hp.spherical_to_cartesian(rec_vertex_theta_rel, rec_vertex_phi_rel) * rec_vertex_r_rel
        rec_vertex_xyz = rec_vertex_xyz_rel + det_fitted.get_relative_position(station.get_id(), 0)
        signal_model.propagator.set_start_and_end_point(rec_vertex_xyz, det_fitted.get_relative_position(station.get_id(), reference_channel))
        signal_model.propagator.find_solutions()
        if signal_model.propagator.get_number_of_solutions() > 0:
            travel_time = signal_model.propagator.get_travel_time(0)
        else:
            logger.warning("Ray-tracer failed to find a solution for the reconstructed vertex position. Setting travel time to 0.")
            travel_time = 0
        rec_vertex_time = parameters_fit[6] + trace_start_times[reference_index] - det_fitted.get_cable_delay(station.get_id(), reference_index) - travel_time

        # Convert fit uncertainties to shower parameter uncertainties:
        unc_xyz = hp.spherical_to_cartesian(rec_vertex_theta_rel, rec_vertex_phi_rel) * uncertainties_fit[3] # this ignores the uncertainties on rec_vertex_theta_rel and rec_vertex_phi_rel, but rec_vertex_r_rel has the dominant uncertainty
        time_unc_from_r_unc = uncertainties_fit[3] / (scp.constants.c / units.s / signal_model.ice.get_index_of_refraction(rec_vertex_xyz)) # 1-st order estimate
        unc_vertex_time = np.sqrt(uncertainties_fit[6]**2 + time_unc_from_r_unc**2)

        # Create reconstructed shower object and save it to the event:
        shower = NuRadioReco.framework.radio_shower.RadioShower(shower_id=0, station_ids=[station.get_id()])
        shower.set_parameter(shp.energy, rec_energy)
        shower.set_parameter_error(shp.energy, uncertainties_fit[0])
        shower.set_parameter(shp.zenith, rec_zenith)
        shower.set_parameter_error(shp.zenith, uncertainties_fit[1])
        shower.set_parameter(shp.azimuth, rec_azimuth)
        shower.set_parameter_error(shp.azimuth, uncertainties_fit[2])
        shower.set_parameter(shp.vertex, rec_vertex_xyz)
        shower.set_parameter_error(shp.vertex, unc_xyz)
        shower.set_parameter(shp.vertex_time, rec_vertex_time)
        shower.set_parameter_error(shp.vertex_time, unc_vertex_time)
        shower.set_parameter(shp.type, "HAD")
        shower.set_parameter(shp.charge_excess_profile_id, charge_excess_profile_id)
        evt.add_shower(shower)

        # Save results to station object:
        station.set_parameter(stnp.nu_zenith, rec_zenith)
        station.set_parameter(stnp.nu_azimuth, rec_azimuth)
        station.set_parameter(stnp.nu_energy, rec_energy)
        station.set_parameter(stnp.ccnc, "nc")

        # Calculate goodness of fit:
        n_parameters_fit = len(parameters_fit)
        n_parameters_fit -= len(np.atleast_1d(self.additional_fixed_parameters)) if self.additional_fixed_parameters is not None else 0
        p_value_fit = self.likelihood_calculator.calculate_goodness_of_fit(minus_two_llh_fit, n_parameters_fit)

        if full_output:
            return parameters_fit, uncertainties_fit, signal_fit, minus_two_llh_initial, minus_two_llh_fit, p_value_fit

    def _function_to_minimize_mf(self, data, signal):
        """
        Calculate the objective function for the first minimization.
        """
        if not self.use_chi2:
            self.matched_filter.set_template(signal)
            t_best, x_best = self.matched_filter.matched_filter_search(time_shift_array=self.delta_t_array_matched_filter)
            llh_mf = self.matched_filter.calculate_matched_filter_delta_log_likelihood()
            return -2 * llh_mf

        elif self.use_chi2:
            i_max, cross = self._cross_correlation(data, signal, shift_array=self.i_shift_cc)
            return -cross

    def _function_to_minimize_llh(self, data, signal):
        """
        Calculate the log-likelihood objective function of the 2nd minimization
        """
        if not self.use_chi2:
            minus_two_llh = self.likelihood_calculator.calculate_minus_two_delta_llh(data, signal)
            #print("Minus two delta LLH:", minus_two_llh)
            return minus_two_llh

        elif self.use_chi2:
            return self._chi2(data, signal)

    def _cross_correlation(self, data, signal, shift_array):
        """
        Calculate the cross-correlation between the data and the signal. The shift_array
        is the shift indicies to calculate the cross-correlation for.
        """

        cross_correlation_array = np.zeros(len(shift_array))
        for i, shift in enumerate(shift_array):
            cross_correlation_array[i] = np.sum(data[0,:] * np.roll(signal[0,:], shift)) + np.sum(data[1,:] * np.roll(signal[1,:], shift)) / np.sqrt(np.sum(data[0,:]**2) * np.sum(signal[0,:]**2) + np.sum(data[1,:]**2) * np.sum(signal[1,:]**2))

        cross = np.max(cross_correlation_array)
        i_max = shift_array[np.argmax(cross_correlation_array)]

        return i_max, cross

    def _chi2(self, data, signal):
        """
        Calculate the chi2 value between the data and the signal.
        """
        if isinstance(self.Vrms, np.ndarray) or isinstance(self.Vrms, list):
            sigma = self.Vrms[:,None]
        else:
            sigma = self.Vrms
        chi2 = np.sum((data - signal)**2 / sigma**2)
        return chi2


    def _reconstruct_signal(self, data, signal_function, signal_parameters_initial, nuis_parameters_initial = [], 
                            two_step_optimization=True, bounds=None, likelihood_scan=False):
        """
        Reconstruct the signal from the given data and the provided signal model using the initial guess of the signal parameters.

        Parameters
        ----------
        data : np.ndarray
            Data traces for the channels to be used in the reconstruction.
        signal_function : callable
            Function returning the modeled signal traces for a parameter array.
        signal_parameters_initial : np.ndarray
            Initial guess of the seven signal parameters
            ``[energy, zenith, azimuth, vertex_r_rel, vertex_theta_rel, vertex_phi_rel, pulse_time]``.
        nuis_parameters_initial : array-like, optional
            Initial values of the detector nuisance parameters (in sigma). Empty by default, meaning no
            detector nuisance parameters are included.
        two_step_optimization : bool, optional
            If True, run a matched-filter-based first fit followed by the likelihood fit. Default: True.
        bounds : np.ndarray, optional
            Parameter bounds. If None, default bounds are used.
        likelihood_scan : bool, optional
            If True, perform and plot non-profiled 1D parameter scans and a 2D zenith/azimuth scan
            around the fit result. Default: False.

        Returns
        -------
        minus_two_llh_initial : float
            Minus two delta log-likelihood of the initial signal parameters.
        minus_two_llh_fit : float
            Minus two delta log-likelihood of the fitted signal parameters.
        parameters_fit : np.ndarray
            Best-fit signal parameters followed by the detector nuisance parameters.
        uncertainties_fit : np.ndarray
            Estimated 1st-order uncertainties from the Fisher information matrix.
        """

        normalization = np.array([units.PeV, units.deg, units.deg, units.m, units.deg, units.deg, units.ns] \
                + [1.0] * len(nuis_parameters_initial))

        if bounds is None:
            bounds = np.array([(1 * units.PeV, 100 * units.EeV),
                                (0 * units.deg, 180 * units.deg),
                                (-360 * units.deg, 360 * units.deg),
                                (20 * units.m, 5 * units.km),
                                (0 * units.deg, 180 * units.deg),
                                (-360 * units.deg, 360 * units.deg),
                                (signal_parameters_initial[6] - self.signal_search_width * units.ns, 
                                 signal_parameters_initial[6] + self.signal_search_width)] + 
                                [(-5.0, 5.0)] * len(nuis_parameters_initial)
                              )

        parameters_initial = np.concat([signal_parameters_initial, nuis_parameters_initial])

        minus_two_llh_initial = self._function_to_minimize_llh(data, signal_function(parameters_initial))

        def _llh_nuis_constraint(params):
            nuis = params[len(signal_parameters_initial):]
            constraint = np.sum(np.square(nuis))
            print(f"constraint = {constraint}")
            return constraint

        # Matched filter optimization to get close to the global minimum and good initial parameters for the likelihood fit:
        if two_step_optimization:

            # Fix energy and time (and additional parameters if specified) since they are profiled over in the matched filter optimization:
            fixed_parameters = [True, False, False, False, False, False, True] + [True] * len(nuis_parameters_initial) 
            if self.additional_fixed_parameters is not None:
                for i_param in np.atleast_1d(self.additional_fixed_parameters):
                    fixed_parameters[i_param] = True

            minimizer_mf = minimization.Minimizer(
                signal_function = signal_function,
                objective_function = self._function_to_minimize_mf,
                parameters_initial = parameters_initial,
                parameters_bounds = bounds,
                normalization = normalization,
                fixed = fixed_parameters,
                aux_objective_function = _llh_nuis_constraint,
                debug = self.debug
            )
            m_mf = minimizer_mf.run_minimization(data=data, method="minuit")

            params_fit_mf = minimizer_mf.parameters
            signal_fit_mf = signal_function(params_fit_mf)

            # Get best matching time shift:
            self.matched_filter.set_template(signal_fit_mf)
            t_shift, x = self.matched_filter.matched_filter_search(time_shift_array=self.delta_t_array_matched_filter)
            t_guess = parameters_initial[6] + t_shift

            # Fit energy:
            signal_parameters_initial_amplitude = np.array([params_fit_mf[0], params_fit_mf[1], params_fit_mf[2], params_fit_mf[3], params_fit_mf[4], params_fit_mf[5], t_guess])
            parameters_initial_amplitude = np.concat([signal_parameters_initial_amplitude, nuis_parameters_initial])
            minimizer_amplitude = minimization.Minimizer(
                signal_function = signal_function,
                objective_function = self._function_to_minimize_llh,
                parameters_initial = parameters_initial_amplitude,
                parameters_bounds = bounds,
                normalization = normalization,
                fixed = [False, True, True, True, True, True, True] + [True] * len(nuis_parameters_initial),
                aux_objective_function = _llh_nuis_constraint,
                debug=self.debug
            )
            m_amplitude = minimizer_amplitude.run_minimization(data=data, method="minuit")
            energy_guess = minimizer_amplitude.parameters[0]

            # Set the initial parameters for the likelihood fit:
            signal_parameters_initial_llh = np.array([energy_guess, params_fit_mf[1], params_fit_mf[2], params_fit_mf[3], params_fit_mf[4], params_fit_mf[5], t_guess])

        elif not two_step_optimization:
            signal_parameters_initial_llh = np.copy(signal_parameters_initial)

        # All parameters are free in the likelihood fit, except specified parameters to fix:
        fixed_parameters = [False, False, False, False, False, False, False] + [False] * len(nuis_parameters_initial)
        if self.additional_fixed_parameters is not None:
            for i_param in np.atleast_1d(self.additional_fixed_parameters):
                fixed_parameters[i_param] = True

        parameters_initial_llh = np.concat([signal_parameters_initial_llh, nuis_parameters_initial])

        print(parameters_initial_llh)
        print(bounds)
        print(fixed_parameters)

        print(len(parameters_initial_llh))
        print(len(bounds))
        print(len(fixed_parameters))

        minimizer_llh = minimization.Minimizer(
            signal_function = signal_function,
            objective_function = self._function_to_minimize_llh,
            parameters_initial = parameters_initial_llh,
            parameters_bounds = bounds,
            normalization = normalization,
            fixed = fixed_parameters,
            aux_objective_function = _llh_nuis_constraint,
            debug = self.debug
        )
        m = minimizer_llh.run_minimization(data=data, method="minuit")

        params_fit = minimizer_llh.parameters
        minus_two_llh_fit = minimizer_llh.result

        # Estimate 1st-order uncertainties using the Fisher information matrix:
        dx = np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-6, 1e-6, 1e-4] + [1e-6] * len(nuis_parameters_initial))
        def signal_function_scaled(params_scaled):
            params = params_scaled * normalization
            return signal_function(params)
        fisher_information_matrix_fit = self.likelihood_calculator.calculate_fisher_information_matrix(signal_function_scaled, params_fit / normalization, dx)
        f_i_fit = np.linalg.pinv(fisher_information_matrix_fit)
        uncertainties_fit = np.sqrt(np.diag(f_i_fit)) * normalization

        # likelihood scan:
        if likelihood_scan:
            print("Likelihood scan:")
            signal_parameter_keys = ["energy", "zenith", "azimuth", "vertex_r_rel", "vertex_theta_rel", "vertex_phi_rel", "pulse_time"]
            nuis_parameter_keys = [f"nuis_{ind}" for ind in range(len(nuis_parameters_initial))]
            parameter_keys = signal_parameter_keys + nuis_parameter_keys
            assert len(parameter_keys) == len(params_fit)
            n_grid = 50
            for i_param in range(len(params_fit)):
                print("i_param:", i_param)
                x_min = np.min([params_fit[i_param], parameters_initial[i_param], parameters_initial_llh[i_param]])
                x_max = np.max([params_fit[i_param], parameters_initial[i_param], parameters_initial_llh[i_param]])
                delta_x = abs(params_fit[i_param] - parameters_initial[i_param])
                grid_x = np.linspace(x_min - 0.2 * delta_x, x_max + 0.2 * delta_x, n_grid)
                minus_two_llh_scan = minimizer_llh.parameter_scan_1D(
                    parameter_index = i_param,
                    parameter_values = grid_x,
                    parameters_start = params_fit,
                    data = data,
                    profile = False,
                    method = "minuit",
                    plot = False,
                )
                plt.figure(figsize=[4.2,3.2])
                plt.plot(grid_x, minus_two_llh_scan - minus_two_llh_fit, "b-", label="Parameter scan")
                plt.axhline(1, linestyle=":", color="C0", label=r"$1\sigma$")
                plt.axhline(4, linestyle=":", color="C1", label=r"$2\sigma$")
                plt.axhline(9, linestyle=":", color="C2", label=r"$3\sigma$")
                plt.axvline(x=parameters_initial[i_param], color="r", ls="--", label="Initial")
                plt.axvline(x=parameters_initial_llh[i_param], color="g", ls="-.", label="Initial LLH")
                plt.axvline(x=params_fit[i_param], color="y", linestyle="--", label="Best-fit")
                plt.legend()
                plt.xlabel(f"{parameter_keys[i_param]} [au]")
                plt.ylabel(r"$-2 \Delta LLH$")
                plt.title("Likelihood parameter scan (not profiled)")
                plt.tight_layout()
                plt.savefig(f"llh_scan_{i_param}.png")
                plt.close()

            # Scan 2D likelihood for zenith and azimuth around fitted values:
            print("2D scan:")
            n_grid = 11
            grid_x = np.linspace(params_fit[2] - 3*uncertainties_fit[2], params_fit[2] + 3*uncertainties_fit[2], n_grid)
            grid_y = np.linspace(params_fit[1] - 3*uncertainties_fit[1], params_fit[1] + 3*uncertainties_fit[1], n_grid)
            minus_two_llh_scan = minimizer_llh.parameter_scan_2D(
                parameter_index_x = 2,
                parameter_index_y = 1,
                parameter_values_x = grid_x,
                parameter_values_y = grid_y,
                parameters_start = params_fit,
                data = data,
                profile = False,
                method = "minuit",
                plot = False,
            )
            plt.figure(figsize=[4.2,3.2])
            plt.pcolormesh(grid_x / units.deg, grid_y / units.deg, minus_two_llh_scan.T - minus_two_llh_fit, cmap="Blues_r")
            plt.colorbar(label=r"$-2 \Delta LLH$")
            axis = plt.axis()
            plt.plot(parameters_initial[2] / units.deg, parameters_initial[1] / units.deg, "ro", label="Initial")
            plt.plot(params_fit_mf[2] / units.deg, params_fit_mf[1] / units.deg, "g+", label="MF fit")
            plt.plot(params_fit[2] / units.deg, params_fit[1] / units.deg, "y.", label="LLH fit")
            plt.axis(axis)
            plt.contour(grid_x / units.deg, grid_y / units.deg, minus_two_llh_scan.T - minus_two_llh_fit, levels=[1.15*2, 3.09*2, 5.91*2])
            plt.xlabel("Azimuth [deg]")
            plt.ylabel("Zenith [deg]")
            plt.title("Likelihood parameter scan (not profiled)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"llh_scan_2D_zenith_azimuth.png")
            plt.close()

        return minus_two_llh_initial, minus_two_llh_fit, params_fit, uncertainties_fit
