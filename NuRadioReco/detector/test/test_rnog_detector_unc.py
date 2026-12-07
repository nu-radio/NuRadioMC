import copy
import datetime
import json
import lzma
import os
import tempfile

import numpy as np

from NuRadioReco.detector.RNO_G import rnog_detector
from NuRadioReco.detector.RNO_G.rnog_detector_unc import NuisanceInterpolator, UncertaintyAwareDetector

DETECTOR_TIME = datetime.datetime(2023, 9, 1)
STATION_ID = 11
CHANNEL_IDS = (0, 1)

PERIOD_START = "2023-01-01T00:00:00"
PERIOD_END = "2023-12-31T00:00:00"

NOMINAL_POSITIONS = {
    0: [0.0, 0.0, -1.0],
    1: [1.0, 0.0, -2.0],
}
NOMINAL_DELAYS = {
    0: 10.0,
    1: 20.0,
}
NOMINAL_ICE_MODEL = {
    "type": "IceModelSimple",
    "args": {"n_ice": 1.78, "delta_n": 0.05, "z_0": 40.0},
}

# Coordinates at which the interpolated ice model is compared: 0 to -150 m in 1 m steps.
ICE_MODEL_TEST_COORDINATES = np.linspace([0.0, 0.0, 0.0], [0.0, 0.0, -150.0], 151)

# Changes of the station description for the +/-1 sigma eigenvariations.
# Variation i is applied with a positive sign for "up" and a negative sign for "dn".
# The ice-model parameters enter n(z) linearly (IceModelSimple:
# n(z) = n_ice - delta_n * exp((z - z_shift) / z_0)), so the index of refraction
# itself is interpolated linearly.
VARIATIONS = {
    0: {
        "position_deltas": {0: [0.5, 0.0, 0.0], 1: [-0.5, 0.0, 0.0]},
        "delay_deltas": {0: 2.0, 1: -2.0},
        "ice_model_deltas": {"n_ice": 0.01, "delta_n": 0.005},
    },
    1: {
        "position_deltas": {0: [0.0, 0.25, 0.0], 1: [0.0, -0.25, 0.0]},
        "delay_deltas": {0: -1.0, 1: 1.0},
        "ice_model_deltas": {"n_ice": -0.02, "delta_n": -0.01},
    },
}


def _make_station_data(positions, delays, ice_model):
    """
    Build a minimal RNO-G station description.

    Only the entries needed to query relative positions, time delays and the ice model are
    provided. The channel signal chain consists of a single ``time_delays`` component, which
    is also what the antenna-positioning calibration inserts.
    """
    channels = {}
    if set(positions) != set(delays):
        raise ValueError("positions and delays must have the same channels")
    for channel_id in sorted(positions):
        channels[channel_id] = {
            "id": channel_id,
            "channel_position": {"position": list(positions[channel_id])},
            "signal_chain": {
                "response_chain": [
                    {
                        "collection": "time_delays",
                        "name": "test_delay",
                        "time_delay": float(delays[channel_id]),
                        "time_delay_unit": "ns",
                        "weight": 1,
                    }
                ],
                "total_response": None,
            },
        }

    return {
        "channels": channels,
        "devices": {},
        "signal_digitizer_config": {},
        "trigger_digitizer_config": {},
        "ice_model": copy.deepcopy(ice_model),
    }


def _make_detector_dict(station_data):
    """ Wrap station data in the structure written by ``Detector.export``. """
    return {
        "version": 1,
        "data": {STATION_ID: station_data},
        "periods": {
            STATION_ID: {"modification_timestamps": [PERIOD_START, PERIOD_END]}
        },
        "default_values": {"noise_temperature": 300.0, "is_noiseless": False},
        "comment": "Synthetic RNO-G detector description for unit tests",
    }


def _find_component(channel, collection, name):
    """ Return the signal-chain component with the given collection and name. """
    for component in channel.get("signal_chain", {}).get("response_chain", []):
        if component.get("collection") == collection and component.get("name") == name:
            return component
    raise KeyError(f"No component {collection}:{name} in signal chain")


def _make_variation(nominal, variation_id, sign):
    """ Return a copy of the nominal detector with one eigenvariation applied. """
    variation = VARIATIONS[variation_id]
    varied = copy.deepcopy(nominal)
    channels = varied["data"][STATION_ID]["channels"]

    for channel_id, channel in channels.items():
        position = channel["channel_position"]["position"]
        for index, delta in enumerate(variation["position_deltas"][channel_id]):
            position[index] += sign * delta

        component = _find_component(channel, "time_delays", "test_delay")
        component["time_delay"] += sign * variation["delay_deltas"][channel_id]

    ice_model_args = varied["data"][STATION_ID]["ice_model"]["args"]
    for key, delta in variation["ice_model_deltas"].items():
        ice_model_args[key] += sign * delta

    return varied


def _write_detector(path, detector_dict):
    """ Write a detector description in the format read by ``Detector``. """
    with lzma.open(path, "wt") as detector_file:
        json.dump(detector_dict, detector_file)


def _write_synthetic_detector_folder(folder, prefix):
    """ Write a nominal detector and two eigenvariations into ``folder``. """
    nominal = _make_detector_dict(
        _make_station_data(NOMINAL_POSITIONS, NOMINAL_DELAYS, NOMINAL_ICE_MODEL))
    _write_detector(os.path.join(folder, f"{prefix}_nom.json.xz"), nominal)

    for variation_id in sorted(VARIATIONS):
        for sign, suffix in ((1, "up"), (-1, "dn")):
            _write_detector(
                os.path.join(folder, f"{prefix}_var_{variation_id}__1_{suffix}.json.xz"),
                _make_variation(nominal, variation_id, sign))

    return nominal


def _load_detector(path, detector_time=DETECTOR_TIME):
    detector = rnog_detector.Detector(detector_file=path)
    detector.update(detector_time)
    return detector


def _assert_nested_close(actual, expected, path="value"):
    """ Recursively compare nested dicts/lists of numbers and strings. """
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict, got {type(actual)}"
        assert set(actual) == set(expected), f"{path}: keys differ"
        for key in expected:
            _assert_nested_close(actual[key], expected[key], f"{path}[{key!r}]")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected a list, got {type(actual)}"
        assert len(actual) == len(expected), f"{path}: lengths differ"
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            _assert_nested_close(actual_value, expected_value, f"{path}[{index}]")
    elif isinstance(expected, str):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
    else:
        np.testing.assert_allclose(
            actual, expected, rtol=1e-12, atol=1e-12, err_msg=path)


def _assert_raises(exception, function, *args, **kwargs):
    """ Assert that ``function`` raises ``exception``. """
    try:
        function(*args, **kwargs)
    except exception:
        return
    raise AssertionError(
        f"Expected {exception.__name__} from {getattr(function, '__name__', function)}")


def _assert_detectors_close(actual, expected, getter, station_id=STATION_ID, channel_ids=CHANNEL_IDS):
    """ Compare two detectors for the given channels using one getter. """
    for channel_id in channel_ids:
        actual_value = getattr(actual, getter)(station_id, channel_id)
        expected_value = getattr(expected, getter)(station_id, channel_id)
        np.testing.assert_allclose(
            actual_value, expected_value, rtol=1e-12, atol=1e-12,
            err_msg=f"{getter} differs for channel {channel_id}")


def _assert_interpolated_close(detector, reference, variation, alpha, getter,
                               station_id=STATION_ID, channel_ids=CHANNEL_IDS):
    """ Assert ``detector == reference + alpha * (variation - reference)``. """
    for channel_id in channel_ids:
        reference_value = getattr(reference, getter)(station_id, channel_id)
        variation_value = getattr(variation, getter)(station_id, channel_id)
        detector_value = getattr(detector, getter)(station_id, channel_id)
        expected_value = reference_value + alpha * (variation_value - reference_value)
        np.testing.assert_allclose(
            detector_value, expected_value, rtol=1e-12, atol=1e-12,
            err_msg=f"{getter} is not linearly interpolated for channel {channel_id}")


def _index_of_refraction(detector, station_id=STATION_ID, coordinates=ICE_MODEL_TEST_COORDINATES):
    """ Return the ice model index of refraction at the given coordinates. """
    return detector.get_ice_model(station_id).get_index_of_refraction(coordinates)


def _assert_ice_models_close(actual, expected, station_id=STATION_ID,
                             coordinates=ICE_MODEL_TEST_COORDINATES):
    """ Compare the index of refraction of two detectors. """
    np.testing.assert_allclose(
        _index_of_refraction(actual, station_id, coordinates),
        _index_of_refraction(expected, station_id, coordinates),
        rtol=1e-12, atol=1e-12, err_msg="ice model differs")


def _interpolated_ice_model(reference, variation, alpha, station_id=STATION_ID,
                            coordinates=ICE_MODEL_TEST_COORDINATES):
    """ Return the linearly interpolated index of refraction. """
    reference_values = _index_of_refraction(reference, station_id, coordinates)
    variation_values = _index_of_refraction(variation, station_id, coordinates)
    return reference_values + alpha * (variation_values - reference_values)


def _assert_ice_model_interpolated_close(detector, reference, variation, alpha,
                                         station_id=STATION_ID,
                                         coordinates=ICE_MODEL_TEST_COORDINATES):
    """ Assert that the ice model is linearly interpolated between two detectors. """
    np.testing.assert_allclose(
        _index_of_refraction(detector, station_id, coordinates),
        _interpolated_ice_model(reference, variation, alpha, station_id, coordinates),
        rtol=1e-12, atol=1e-12, err_msg="ice model is not linearly interpolated")


def test_nuisance_interpolator():
    """ Test the file-independent interpolation of nested descriptions. """
    nominal = {
        "scalar": 1.0,
        "nested": {"values": [1.0, 2.0], "label": "unchanged"},
        "other": 3.0,
    }
    variations = {
        0: {
            "up": {
                "scalar": 1.5,
                "nested": {"values": [2.0, 2.0], "label": "unchanged"},
                "other": 3.0,
            },
            "dn": {
                "scalar": 0.5,
                "nested": {"values": [0.0, 2.0], "label": "unchanged"},
                "other": 3.0,
            },
        },
        1: {
            "up": {
                "scalar": 1.0,
                "nested": {"values": [1.0, 4.0], "label": "unchanged"},
                "other": 5.0,
            },
            "dn": {
                "scalar": 1.0,
                "nested": {"values": [1.0, 0.0], "label": "unchanged"},
                "other": 1.0,
            },
        },
    }

    interpolator = NuisanceInterpolator(nominal, variations)
    assert interpolator.var_ids == [0, 1]
    assert interpolator.num_vars == 2

    # Nuisance parameters at zero reproduce the nominal description.
    _assert_nested_close(interpolator.evaluate_at_nuisance([0.0, 0.0]), nominal)

    # +/-1 reproduces the corresponding eigenvariation.
    _assert_nested_close(interpolator.evaluate_at_nuisance([1.0, 0.0]), variations[0]["up"])
    _assert_nested_close(interpolator.evaluate_at_nuisance([-1.0, 0.0]), variations[0]["dn"])
    _assert_nested_close(interpolator.evaluate_at_nuisance([0.0, 1.0]), variations[1]["up"])
    _assert_nested_close(interpolator.evaluate_at_nuisance([0.0, -1.0]), variations[1]["dn"])

    # Fractional values are linearly interpolated.
    _assert_nested_close(
        interpolator.evaluate_at_nuisance([0.5, 0.0]),
        {
            "scalar": 1.25,
            "nested": {"values": [1.5, 2.0], "label": "unchanged"},
            "other": 3.0,
        })
    _assert_nested_close(
        interpolator.evaluate_at_nuisance([-0.5, 0.0]),
        {
            "scalar": 0.75,
            "nested": {"values": [0.5, 2.0], "label": "unchanged"},
            "other": 3.0,
        })
    _assert_nested_close(
        interpolator.evaluate_at_nuisance([0.5, 0.5]),
        {
            "scalar": 1.25,
            "nested": {"values": [1.5, 3.0], "label": "unchanged"},
            "other": 4.0,
        })

    # The interpolation does not modify the nominal description.
    _assert_nested_close(nominal, {
        "scalar": 1.0,
        "nested": {"values": [1.0, 2.0], "label": "unchanged"},
        "other": 3.0,
    })

    # Wrong number of nuisance parameters and incompatible structures raise.
    _assert_raises(RuntimeError, interpolator.evaluate_at_nuisance, [0.0])
    _assert_raises(RuntimeError, interpolator.evaluate_at_nuisance, [0.0, 0.0, 0.0])

    incompatible = NuisanceInterpolator(
        {"a": 1.0, "b": {"c": 2.0}},
        {0: {"up": {"a": 2.0}, "dn": {"a": 0.0}}},
    )
    _assert_raises(RuntimeError, incompatible.evaluate_at_nuisance, [1.0])


def test_detector_from_dict():
    """ Test that an in-memory detector description matches the one loaded from file. """
    with tempfile.TemporaryDirectory() as folder:
        prefix = "test_calib"
        nominal = _write_synthetic_detector_folder(folder, prefix)

        detector_from_file = _load_detector(
            os.path.join(folder, f"{prefix}_nom.json.xz"))

        detector_from_dict = rnog_detector.Detector.from_dict(copy.deepcopy(nominal))
        detector_from_dict.update(DETECTOR_TIME)

        _assert_detectors_close(detector_from_dict, detector_from_file, "get_time_delay")
        _assert_detectors_close(detector_from_dict, detector_from_file, "get_relative_position")
        _assert_ice_models_close(detector_from_dict, detector_from_file)

        # The time delay must also be correct when it is calculated from the response chain
        # rather than read from the cached total response.
        for channel_id in CHANNEL_IDS:
            np.testing.assert_allclose(
                detector_from_dict.get_time_delay(STATION_ID, channel_id, use_stored=False),
                detector_from_file.get_time_delay(STATION_ID, channel_id, use_stored=False),
                rtol=1e-12, atol=1e-12,
                err_msg=f"time delay without stored response differs for channel {channel_id}")

        # Also load the dict as it would be read back from JSON (string keys).
        with lzma.open(os.path.join(folder, f"{prefix}_nom.json.xz"), "rt") as detector_file:
            nominal_from_json = json.load(detector_file)
        detector_from_json = rnog_detector.Detector.from_dict(nominal_from_json)
        detector_from_json.update(DETECTOR_TIME)

        _assert_detectors_close(detector_from_json, detector_from_file, "get_time_delay")
        _assert_detectors_close(detector_from_json, detector_from_file, "get_relative_position")
        _assert_ice_models_close(detector_from_json, detector_from_file)

        for channel_id in CHANNEL_IDS:
            np.testing.assert_allclose(
                detector_from_json.get_time_delay(STATION_ID, channel_id, use_stored=False),
                detector_from_file.get_time_delay(STATION_ID, channel_id, use_stored=False),
                rtol=1e-12, atol=1e-12,
                err_msg=f"time delay without stored response differs for channel {channel_id}")


def test_uncertainty_aware_detector():
    """ Test interpolation of a detector store with two eigenvariations. """
    with tempfile.TemporaryDirectory() as folder:
        prefix = "test_calib"
        _write_synthetic_detector_folder(folder, prefix)

        detector = UncertaintyAwareDetector(folder, prefix=prefix)
        detector.update(DETECTOR_TIME)

        assert detector.get_num_nuisances() == 2
        assert detector.get_nuisance_names() == ["var_0", "var_1"]
        assert isinstance(detector.as_detector(), rnog_detector.Detector)

        nominal = _load_detector(os.path.join(folder, f"{prefix}_nom.json.xz"))
        var0_up = _load_detector(os.path.join(folder, f"{prefix}_var_0__1_up.json.xz"))
        var0_dn = _load_detector(os.path.join(folder, f"{prefix}_var_0__1_dn.json.xz"))
        var1_up = _load_detector(os.path.join(folder, f"{prefix}_var_1__1_up.json.xz"))
        var1_dn = _load_detector(os.path.join(folder, f"{prefix}_var_1__1_dn.json.xz"))

        # All nuisance parameters zero reproduce the nominal detector.
        detector.set_nuisance_values(np.zeros(2))
        _assert_detectors_close(detector, nominal, "get_time_delay")
        _assert_detectors_close(detector, nominal, "get_cable_delay")
        _assert_detectors_close(detector, nominal, "get_relative_position")
        _assert_ice_models_close(detector, nominal)

        # +/-1 reproduces the corresponding eigenvariation.
        detector.set_nuisance_values(np.array([1.0, 0.0]))
        _assert_detectors_close(detector, var0_up, "get_time_delay")
        _assert_detectors_close(detector, var0_up, "get_relative_position")
        _assert_ice_models_close(detector, var0_up)

        detector.set_nuisance_values(np.array([-1.0, 0.0]))
        _assert_detectors_close(detector, var0_dn, "get_time_delay")
        _assert_detectors_close(detector, var0_dn, "get_relative_position")
        _assert_ice_models_close(detector, var0_dn)

        detector.set_nuisance_values(np.array([0.0, 1.0]))
        _assert_detectors_close(detector, var1_up, "get_time_delay")
        _assert_detectors_close(detector, var1_up, "get_relative_position")
        _assert_ice_models_close(detector, var1_up)

        detector.set_nuisance_values(np.array([0.0, -1.0]))
        _assert_detectors_close(detector, var1_dn, "get_time_delay")
        _assert_detectors_close(detector, var1_dn, "get_relative_position")
        _assert_ice_models_close(detector, var1_dn)

        # Fractional values interpolate linearly between nominal and the corresponding variation.
        detector.set_nuisance_values(np.array([0.5, 0.0]))
        _assert_interpolated_close(detector, nominal, var0_up, 0.5, "get_time_delay")
        _assert_interpolated_close(detector, nominal, var0_up, 0.5, "get_relative_position")
        _assert_ice_model_interpolated_close(detector, nominal, var0_up, 0.5)

        detector.set_nuisance_values(np.array([-0.5, 0.0]))
        _assert_interpolated_close(detector, nominal, var0_dn, 0.5, "get_time_delay")
        _assert_interpolated_close(detector, nominal, var0_dn, 0.5, "get_relative_position")
        _assert_ice_model_interpolated_close(detector, nominal, var0_dn, 0.5)

        detector.set_nuisance_values(np.array([0.0, 0.5]))
        _assert_interpolated_close(detector, nominal, var1_up, 0.5, "get_time_delay")
        _assert_interpolated_close(detector, nominal, var1_up, 0.5, "get_relative_position")
        _assert_ice_model_interpolated_close(detector, nominal, var1_up, 0.5)

        # Different variations can be combined.
        detector.set_nuisance_values(np.array([0.5, -0.5]))
        for channel_id in CHANNEL_IDS:
            expected_time_delay = (
                nominal.get_time_delay(STATION_ID, channel_id)
                + 0.5 * (var0_up.get_time_delay(STATION_ID, channel_id)
                         - nominal.get_time_delay(STATION_ID, channel_id))
                + 0.5 * (var1_dn.get_time_delay(STATION_ID, channel_id)
                         - nominal.get_time_delay(STATION_ID, channel_id)))
            np.testing.assert_allclose(
                detector.get_time_delay(STATION_ID, channel_id), expected_time_delay,
                rtol=1e-12, atol=1e-12,
                err_msg=f"combined time delay differs for channel {channel_id}")

            expected_position = (
                nominal.get_relative_position(STATION_ID, channel_id)
                + 0.5 * (var0_up.get_relative_position(STATION_ID, channel_id)
                         - nominal.get_relative_position(STATION_ID, channel_id))
                + 0.5 * (var1_dn.get_relative_position(STATION_ID, channel_id)
                         - nominal.get_relative_position(STATION_ID, channel_id)))
            np.testing.assert_allclose(
                detector.get_relative_position(STATION_ID, channel_id), expected_position,
                rtol=1e-12, atol=1e-12,
                err_msg=f"combined position differs for channel {channel_id}")

        expected_ice_model = (
            _interpolated_ice_model(nominal, var0_up, 0.5)
            + _interpolated_ice_model(nominal, var1_dn, 0.5)
            - _index_of_refraction(nominal))
        np.testing.assert_allclose(
            _index_of_refraction(detector), expected_ice_model,
            rtol=1e-12, atol=1e-12, err_msg="combined ice model differs")

        # A wrong number of nuisance parameters is rejected.
        _assert_raises(RuntimeError, detector.set_nuisance_values, np.zeros(3))


if __name__ == "__main__":
    test_nuisance_interpolator()
    test_detector_from_dict()
    test_uncertainty_aware_detector()
