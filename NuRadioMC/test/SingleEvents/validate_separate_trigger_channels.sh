#!/bin/bash
set -e

DIR=NuRadioMC/test/SingleEvents
EXAMPLE=NuRadioMC/examples/01_Veff_simulation_B
DET="$EXAMPLE/surface_station_1GHz.json"
CONFIG="$EXAMPLE/config_no_noise.yaml"

INPUT="$EXAMPLE/1e19_n1e3.hdf5"
OUT="$EXAMPLE/1e19_output"
OUT_TRIG="$EXAMPLE/1e19_output_trigger_channels"

python3 "$EXAMPLE/T02RunSimulation.py" "$INPUT" "$DET" "$CONFIG" "$OUT.hdf5" "$OUT.nur"

python3 "$EXAMPLE/T02RunSimulation_trigger_channels.py" "$INPUT" "$DET" "$CONFIG" "$OUT_TRIG.hdf5" "$OUT_TRIG.nur"
# larger tolerance: for the non-trigger channels of the second simulation, the detector response is applied
# per efield and the traces are summed afterwards (instead of applying it to the summed efields), which changes
# the (envelope) maximum amplitudes by up to ~7.5e-4
python3 "$DIR/T04validate_allmost_equal.py" "$OUT.hdf5" "$OUT_TRIG.hdf5" --rtol 1e-3
python3 "$DIR/T05validate_nur_file.py" "$OUT.nur" "$OUT_TRIG.nur" 6

# cleanup
rm -v "$OUT.hdf5" "$OUT.nur" "$OUT_TRIG.hdf5" "$OUT_TRIG.nur"
