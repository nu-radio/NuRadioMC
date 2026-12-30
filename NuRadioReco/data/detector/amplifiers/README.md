# Amplifier responses

Amplifier responses shipped with NuRadioReco, in the format described in
`NuRadioReco/detector/amps/custom/README.md` (where users add their own amplifiers).

| `amp_type` | max. gain | -5 dB band | group delay (200-400 MHz) |
|------------|-----------|------------|---------------------------|
| `amp_60dB_110_450MHz` | 60.5 dB at 270 MHz | 109-452 MHz | 9 ns |

## amp_60dB_110_450MHz

A realistic amplifier for simulations that do not model a specific detector. It is one measured channel of the ARIANNA
300 series (`NuRadioReco/detector/ARIANNA/HardwareResponses/300-03-04.pkl`), the one closest to the mean of the eight
channels measured. The measurement was divided by one without the amplifier, which removes the response of the
measurement setup (`NuRadioReco/detector/ARIANNA/preprocessAmpResponses.py`).

The ARIANNA amplifier type `300` (`amp_300_gain.csv`, `amp_300_phase.csv`) is of the same series but not corrected in
this way: its group delay is about 7 ns longer.
