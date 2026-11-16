set -e
cd NuRadioMC/examples/05_pulser_calibration_measurement/SPICE_birefringence/02_SPice_simulation_ARA
python3 A01generate_pulser_events.py
python3 A02RunSimulation.py
rm input_spice.hdf5
rm output_reco.nur
rm output_MC.hdf5
