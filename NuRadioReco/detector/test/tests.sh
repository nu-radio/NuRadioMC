#!/bin/bash
set -e

python3 NuRadioReco/detector/test/test_rnog_detector_unc.py
python3 NuRadioReco/detector/test/test_rnog_detector_mod.py
python3 NuRadioReco/detector/test/test_rnog_detector.py
python3 NuRadioReco/detector/test/test_response.py
