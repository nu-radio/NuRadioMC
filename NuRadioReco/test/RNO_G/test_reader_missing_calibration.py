"""
Test that `readRNOGData` raises an error for calibrated waveforms of a run without a calibration file, with each backend
of mattak that is available (PyROOT is skipped without ROOT). With PyROOT, `run` returned no events and no error.

Usage: python test_reader_missing_calibration.py <combined.root of a run without a calibration file>
"""
import os
import sys

from NuRadioReco.modules.io.RNO_G.readRNOGDataMattak import readRNOGData


def check_missing_calibration(path, backend):
    reader = readRNOGData()
    try:
        reader.begin(path, read_calibrated_data=True, mattak_kwargs={"backend": backend})
        n_events = len(list(reader.run()))
    except ValueError as error:
        assert "read_calibrated_data=False" in str(error), error
        print(f"{backend}: {error}")
    else:
        raise AssertionError(f"{backend}: no error without a calibration file, but {n_events} events")

    # raw waveforms need no calibration file
    reader.begin(path, read_calibrated_data=False, apply_baseline_correction="none", mattak_kwargs={"backend": backend})
    assert next(reader.run()) is not None


if __name__ == "__main__":
    # mattak also searches for calibration files in these directories
    for variable in ["RNO_G_DATA", "RNO_G_ROOT_DATA", "RNO_G_CAL"]:
        os.environ.pop(variable, None)

    backends = ["uproot"]
    try:
        import ROOT  # noqa: F401
        backends.append("pyroot")
    except ImportError:
        print("ROOT is not installed: skip the PyROOT backend")

    for backend_name in backends:
        check_missing_calibration(sys.argv[1], backend_name)
