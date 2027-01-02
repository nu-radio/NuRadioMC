import pathlib
import numpy as np
import scipy.interpolate



class FinalStateRadiation:
    def __init__(
            self,
            directory
    ):
        self.__directory = directory
        self.__baseline_data = np.load(pathlib.Path(directory)/'data'/'baselines.npz')
        return
    
    def _energy_bracket(
            self,
            energy
        ):
        energy_GeV = energy * 1.e-9
        energies = self.__baseline_data['energies_GeV']
        if not energies[0] <= energy_GeV <= energies[-1]:
            raise ValueError('Energy outside tabulated range; extrapolation is disabled.')
        upper = np.searchsorted(energies, energy_GeV)
        if energies[upper] == energy_GeV:
            return float(energy_GeV), float(energy_GeV), 0.
        lo, hi = energies[upper-1:upper+1]
        return lo, hi, np.log(energy_GeV/lo)/np.log(hi/lo)


    def read_fsr_table(
            self,
            energy,
            flavor,
            interaction_type
        ):
        """Return integrated bin weights, NOT point densities. Arrays are [y1,z].

        Shapes are (458,400). To convert a bin weight to pb, multiply by sigma0_pb.
        The final z column contains baseline contribution + virtual/soft + unresolved real photon emission.
        """
        lo, hi, weight = self._energy_bracket(energy)
        if flavor > 0:
            neutrino_type = 'neu'
        else:
            neutrino_type = 'ant'
        if abs(flavor) == 12:
            flavor_string = 'e'
        elif abs(flavor) == 14:
            flavor_string = 'mu'
        elif abs(flavor) == 16:
            flavor_string = 'tau'
        else:
            raise NotImplementedError("Final State Radiation calculation received unknown flavor code {flavor}")
        if interaction_type == 'nc':
            interaction_string = 'NC_'
        else:
            interaction_string = ''
        def load(e):
            with np.load(pathlib.Path(self.__directory)/'data'/f'diffxsec_yexp_z_{neutrino_type}_{flavor_string}_{interaction_string}Enu_{e:.0E}.npz') as data:
                return {key: data[key].copy() for key in data.files}
        result = load(lo)
        if hi != lo:
            upper = load(hi)
            for key in ['without_fsr_over_sigma0', 'correction_over_sigma0', 'total_over_sigma0',
                        'photon_moment_over_sigma0']:
                result[key] = (1-weight)*result[key]+weight*upper[key]
            result['sigma0_input_units'] = np.exp((1-weight)*np.log(result['sigma0_input_units'])+
                                                weight*np.log(upper['sigma0_input_units']))
        result['Enu_GeV'] = float(energy * 1.e-9)
        result['sigma0_pb'] = float(result['sigma0_input_units'])
        result['interpolated_in_energy'] = hi != lo
        result['endpoint_z_bin'] = np.array([result['z_edges'][-2], 1.])
        return result

    def generate_y1_z(
            self,
            energy,
            flavor,
            interaction_type,
            n_events=1
    ):
        fsr_table = self.read_fsr_table(
            energy,
            flavor,
            interaction_type
        )
        y1_widths = fsr_table['y1_edges'][1:] - fsr_table['y1_edges'][:-1]
        z_widths = fsr_table['z_edges'][1:] - fsr_table['z_edges'][:-1]
        y1_centers_0 = fsr_table['y1_edges'][:-1] + .5 * y1_widths
        z_centers_0 = fsr_table['z_edges'][:-1] + .5 * z_widths
        probabilities_0 = fsr_table['total_over_sigma0']
        flattened_probabilities_0 = probabilities_0.flatten()
        rnd_indices = np.unravel_index(np.random.choice(
            flattened_probabilities_0.size,
            n_events, 
            p=flattened_probabilities_0
            ),
            probabilities_0.shape
        )
        y1_values = y1_centers_0[rnd_indices[0]]
        z_values = z_centers_0[rnd_indices[1]]
        z_values[rnd_indices[1]==len(z_centers_0)-1] = 1
        return y1_values, z_values

    def generate_interaction_energies(
            self, 
            energy, 
            flavor,
            interaction_type,
            n_events=1
    ):
        y1_values, z_values = self.generate_y1_z(
            energy,
            flavor, 
            interaction_type,
            n_events
        )
        energy_lepton = (1. - y1_values)
        energy_had = (1. - (1. - y1_values) / z_values)
        energy_gamma = 1. / z_values * (1. - z_values) * (1. - y1_values)
        return energy_had, energy_lepton, energy_gamma

    def generate_interactions(
            self,
            energies,
            flavors,
            interaction_types
    ):
            flavor_ids = [-12, -14, -16, 12, 14, 16]
            interaction_ids = ['cc', 'nc']
            shower_energies = np.zeros((3, energies.shape[0]))
            for log_energy in np.unique(np.round(np.log10(energies), decimals=2)):
                for interaction_id in interaction_ids:
                    for flavor in flavor_ids:
                        flavor_mask = (flavors == flavor) & (interaction_types==interaction_id) & (np.round(np.log10(energies), decimals=2) == log_energy)
                        if not np.any(flavor_mask):
                            continue
                        e_had, e_l, e_g = self.generate_interaction_energies(
                            np.power(10., log_energy),
                            flavor,
                            interaction_id,
                            len(flavors[flavor_mask])
                        )
                        shower_energies[0][flavor_mask] = e_had * energies[flavor_mask]
                        shower_energies[1][flavor_mask] = e_l * energies[flavor_mask]
                        shower_energies[2][flavor_mask] = e_g * energies[flavor_mask]
            return shower_energies

    def insert_em_showers(
            self,
            dataset,
            shower_energies,
            min_energy=1.e15
    ):
        for key in dataset:
            dataset[key] = list(dataset[key])
        n_inserted = 0
        for orig_idx in range(shower_energies.shape[1]):
            idx_to_copy = orig_idx + n_inserted
            idx_to_insert = idx_to_copy + 1
            if shower_energies[2, orig_idx] * dataset["energies"][idx_to_copy] >= min_energy:

                for key in dataset:
                    dataset[key].insert(idx_to_insert, dataset[key][idx_to_copy])
                dataset["shower_energies"][idx_to_insert] = shower_energies[2, orig_idx]
                dataset["shower_type"][idx_to_insert] = "em"
                n_inserted += 1
            idx_to_copy = orig_idx + n_inserted
            idx_to_insert = idx_to_copy + 1
            if dataset["interaction_type"][idx_to_copy] == "cc" and abs(dataset["flavors"][idx_to_copy])==12:
                if shower_energies[1, orig_idx] * dataset["energies"][idx_to_copy] >= min_energy:
                    for key in dataset:
                        dataset[key].insert(idx_to_insert, dataset[key][idx_to_copy])
                    dataset["shower_energies"][idx_to_insert] = shower_energies[1, orig_idx]
                    dataset["shower_type"][idx_to_insert] = "em"
                    n_inserted += 1
        return


