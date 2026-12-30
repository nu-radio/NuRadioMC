Custom amplifier responses can be implemented by including them as CSV files under this directory.
The amplifiers shipped with NuRadioReco are in `NuRadioReco/data/detector/amplifiers` (same format);
an amplifier name may exist in only one of the two folders.

They should be included as {amp_type}.csv, with the whitespace-separated columns frequency (in Hz), S21 (magnitude), S21 phase (in radians).
They may include one or several 'header' lines, but these should be prefaced with #. Example:

    # Custom amplifier response for Gen2 detector simulation
    # Frequency [Hz], S21 [mag], S21 [phase] [rad]
    1000000. 0.300000 0.400000
    2000000. 0.310000 0.350000
    (...)

Outside the frequency range of the file, magnitude and phase are 0.

The response for a given amplifier type is returned by `NuRadioReco.detector.detector_base.get_custom_amp_response`
and, for channels with this `amp_type`, by `get_amplifier_response` of the detector.
