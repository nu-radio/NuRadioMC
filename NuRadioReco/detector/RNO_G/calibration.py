"""
Script containing utilities used to combine 
position and gain calibration and produce
calibrated detector files for distribution in cvmfs environment
"""

import copy
import itertools
import json
import lzma
import os
import numpy as np
import pandas as pd

from rnog_detector_mod import build_time_delay_component



def build_gain_calibration_component(mag, phase, y_axis_units, frequencies, name):
    return {
            "colection" : "gain_calibration_freq_response",
            "name" : name,
            "frequencies" : list(frequencies),
            "mag" : list(mag),
            "phase": list(phase),
            "y-axis_units" : y_axis_units,
            }



def gain_calibration_weight(frequencies, slope, f0):
    """
    Function of the weight as applied to the amplitude calibration frequency response template

    parameters
    ----------
    frequencies : np.ndarray
        frequencies of the frequency response
    slope, f0 : float
        parameters describing the linear weight

    returns
    -------
    weight : np.ndarray
        weight per frequency
    """
    weight = 1.0 + slope * (frequencies - f0)
    return weight 


def load_response_template(template_name, template_dir):
    """
    helper function to load template response from file
    """
    template_filepath = os.path.join(template_dir, template_name + ".json")
    with open(template_filepath, "r") as file:
        template = json.load(file)
    return template
    

def construct_calibrated_response(gain, slope, f0, template_name, template_dir):
    """
    function to build the calibrated frequency response
    """
    response_template = load_response_template(template_name, template_dir)
    response = copy.copy(response_template)
    # template frequencies are saved using the sampling rate of the corresponding digitizer
    # i.e. 3.2 GHz for RADIANT v2
    frequencies = np.array(response_template["frequencies"])
    weight = gain_calibration_weight(frequencies, slope, f0)
    # we renomalize after applying the weight to make sure only the gain
    # contributes to the overal amplitude
    normalization = np.max(weight * response_template["gain"])
    response["gain"] = gain * np.array(response_template["gain"]) * weight / normalization
    return response


def load_gain_calibration(gain_cal_filepath, template_dir):
    """
    function to load the gain calibration
    """
    gain_cal = pd.read_csv(gain_cal_filepath).to_dict(orient="index")
    gain_cal_resp = {}
    for gain_cal_el in gain_cal.values():
        channel_id = gain_cal_el["channel_id"]
        gain_cal_resp[channel_id] = construct_calibrated_response(gain_cal_el["gain"],
                                                                  gain_cal_el["slope"],
                                                                  gain_cal_el["f0"],
                                                                  gain_cal_el["best_fit_template"],
                                                                  template_dir=template_dir) 
    return gain_cal_resp


def construct_calibrated_detector(pos_cal_filepath, gain_cal_filepath, template_dir):
    with open(pos_cal_filepath, "r") as file:
        pos_cal = json.load(file)
    calibrated_detector = copy.deepcopy(pos_cal)


    # Clear the previous S21 components
    for station in calibrated_detector["data"].values():
        for channel in station["channels"].values():
            signal_chain = channel["signal_chain"]

            time_delay_comp = None
            total_time_delay = 0.
            for comp in signal_chain["response_chain"]:
                if comp["collection"] == "time_delays":
                    time_delay_comp = comp
                if comp["collection"] not in ["time_delays", "gain_calibration"] and "time_delay" in comp.keys():
                    total_time_delay += comp["weight"] * comp["time_delay"]

            if time_delay_comp is None:
                time_delay_comp = build_time_delay_component(total_time_delay,
                                                             name="sum_of_old_S21_time_delays")
                signal_chain["response_chain"].append(time_delay_comp)
            else:
                time_delay_comp["time_delay"] += total_time_delay

            signal_chain["response_chain"] = [
                    comp for comp in signal_chain["response_chain"]
                    if comp["collection"] in ["time_delays", "gain_calibration"]
                    ]


    gain_cal_resp = load_gain_calibration(gain_cal_filepath, template_dir)

    for station in calibrated_detector["data"].values():
        for channel in station["channels"].values():
            channel_id = channel["id"]
            signal_chain = channel["signal_chain"]
            name="total_calibrated_frequency_response"
            cal_comp = build_gain_calibration_component(gain_cal_resp[channel_id]["gain"],
                                                        gain_cal_resp[channel_id]["phase"],
                                                        ["mag", "deg"],
                                                        gain_cal_resp[channel_id]["frequencies"],
                                                        name=name)
            signal_chain["response_chain"].append(cal_comp)

    

    return calibrated_detector



def test_relative_time_delays(detX, detY, time_delay_tolerance_ns=50e-3):
    station_ids = detX.get_station_ids()
    assert station_ids == detY.get_station_ids(), "detectors do not contain same stations"

    for station_id in station_ids:
        channel_ids = detX.get_channel_ids(station_id)
        for (chX, chY) in itertools.combinations(channel_ids, 2):
            rel_time_delay_X = detX.get_time_delay(station_id, chX) - \
                                 detX.get_time_delay(station_id, chY)
            rel_time_delay_Y = detY.get_time_delay(station_id, chX) - \
                                 detY.get_time_delay(station_id, chY)
            assert abs(rel_time_delay_X - rel_time_delay_Y) < time_delay_tolerance_ns, \
                    f"relative time delays are not consistent between detectors \
                    {rel_time_delay_X} vs {rel_time_delay_Y}"

    print("Passed rel time delay test")
    return 0


def run_tests(detX, detY, time_delay_tolerance_ns=50e-3):
    """
    parameter
    ---------
    time_delay_tolerance_ns : float
        taken from Philipp's checks in antenna-positioning
    """
    test_relative_time_delays(detX, detY, time_delay_tolerance_ns)

    return 0
    






if __name__ == "__main__":
    import datetime
    import matplotlib.pyplot as plt
    from NuRadioReco.detector.RNO_G.rnog_detector import Detector
    station_ids = [11]
    det_time = datetime.datetime(2023, 8, 1)


    # The calibration is produced using three types if files:
    # - The position calibration is delivered in a detector file
    # - The gain calibration results are delivered in a csv file,
    #   which includes the gain, weight and the name of the impulse response template used
    # - The impulse response templates
    det_dir = os.path.dirname(os.path.abspath(__file__))
    pos_calibration_test_filepath = os.path.join(det_dir,
                                                 "calib_nuradio_nom.json")
    gain_calibration_test_filepath = os.path.join(det_dir,
                                                  "gain_cal_season2023_st11.csv")
    template_dir = "/user/rcamphyn/absolute_amplitude_calibration/sim/library/templates/"


    with open(pos_calibration_test_filepath, "r") as file:
        pos_calibration = json.load(file)


    det_default = Detector(select_stations=station_ids)
    det_default.update(det_time)
    det_pos_cal = Detector(detector_file=pos_calibration_test_filepath, 
                           select_stations=station_ids)
    det_pos_cal.update(det_time)


    calibrated_detector_dict = construct_calibrated_detector(pos_calibration_test_filepath,
                                                             gain_calibration_test_filepath,
                                                             template_dir=template_dir)

    
    def _json_serial(obj):
        """JSON serializer for objects not serializable by default json code"""

        if isinstance(obj, (datetime.datetime, datetime.date)):
            return obj.isoformat()
        else:
            raise TypeError ("Type %s not serializable" % type(obj))
    json_kwargs = dict(indent=0, default=_json_serial)

    with lzma.open("calibrated_detector_test.json.xz", "w") as f:
        f.write(json.dumps(calibrated_detector_dict, **json_kwargs).encode('utf-8'))

    calibrated_detector = Detector(detector_file="calibrated_detector_test.json.xz",
                                   select_stations=station_ids)
    calibrated_detector.update(det_time)
    run_tests(det_pos_cal, calibrated_detector)

    print(calibrated_detector.get_signal_chain_response(11, 0))
