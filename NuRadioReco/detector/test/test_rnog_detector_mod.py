import copy
import datetime

import numpy as np

from NuRadioReco.detector.RNO_G.rnog_detector_mod import ModDetector, build_time_delay_component

DETECTOR_TIME = datetime.datetime(2023, 9, 1)
STATION_ID = 11
CHANNEL_ID = 0

PERIOD_START = "2023-01-01T00:00:00"
PERIOD_END = "2023-12-31T00:00:00"

NOMINAL_POSITION = [0.0, 0.0, -1.0]
NOMINAL_DELAY = 10.0


def _make_detector_dict():
    """ Build a minimal in-memory RNO-G detector description. """
    station_data = {
        "channels": {
            CHANNEL_ID: {
                "id": CHANNEL_ID,
                "channel_position": {"position": list(NOMINAL_POSITION)},
                "signal_chain": {
                    "response_chain": [
                        {
                            "collection": "time_delays",
                            "name": "test_delay",
                            "time_delay": NOMINAL_DELAY,
                            "time_delay_unit": "ns",
                            "weight": 1,
                        }
                    ],
                    "total_response": None,
                },
            }
        },
        "devices": {},
        "signal_digitizer_config": {},
        "trigger_digitizer_config": {},
    }

    return {
        "version": 1,
        "data": {STATION_ID: station_data},
        "periods": {
            STATION_ID: {"modification_timestamps": [PERIOD_START, PERIOD_END]}
        },
        "default_values": {"noise_temperature": 300.0, "is_noiseless": False},
        "comment": "Synthetic RNO-G detector description for unit tests",
    }


def _assert_raises(exception, function, *args, **kwargs):
    """ Assert that ``function`` raises ``exception``. """
    try:
        function(*args, **kwargs)
    except exception:
        return
    raise AssertionError(
        f"Expected {exception.__name__} from {getattr(function, '__name__', function)}")


def test_mod_detector_components():
    """ Test adding, replacing and removing signal-chain components without a database. """
    detector = ModDetector(detector_file=copy.deepcopy(_make_detector_dict()))
    detector.update(DETECTOR_TIME)
    baseline = detector.get_time_delay(STATION_ID, CHANNEL_ID)

    # The manual delay is replaced, not accumulated, when set repeatedly.
    detector.set_manual_time_delay(STATION_ID, CHANNEL_ID, 5.0)
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline + 5.0,
        rtol=1e-12, atol=1e-12)

    detector.set_manual_time_delay(STATION_ID, CHANNEL_ID, 7.0)
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline + 7.0,
        rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID, use_stored=False), baseline + 7.0,
        rtol=1e-12, atol=1e-12)

    component = detector.get_component_by_name(
        STATION_ID, CHANNEL_ID, "MOD_manual_time_delay")
    assert component is not None
    np.testing.assert_allclose(component["time_delay"], 7.0)
    assert component["weight"] == 1

    detector.remove_component_by_name(STATION_ID, CHANNEL_ID, "MOD_manual_time_delay")
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline, rtol=1e-12, atol=1e-12)

    # Removing a missing component leaves the detector unchanged.
    detector.remove_component_by_name(STATION_ID, CHANNEL_ID, "MOD_manual_time_delay")
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline, rtol=1e-12, atol=1e-12)

    # add_manual_time_delay, in contrast, adds another component each time.
    detector.add_manual_time_delay(STATION_ID, CHANNEL_ID, 3.0, name="additional_delay")
    detector.add_manual_time_delay(STATION_ID, CHANNEL_ID, 3.0, name="additional_delay")
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline + 6.0,
        rtol=1e-12, atol=1e-12)

    # A component built by hand can be set and replaced as well.
    detector.set_component(
        STATION_ID, CHANNEL_ID, build_time_delay_component(-4.0, name="hand_built_delay"))
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline + 2.0,
        rtol=1e-12, atol=1e-12)

    detector.remove_component_by_name(STATION_ID, CHANNEL_ID, "hand_built_delay")
    np.testing.assert_allclose(
        detector.get_time_delay(STATION_ID, CHANNEL_ID), baseline + 6.0,
        rtol=1e-12, atol=1e-12)

    # The component builder validates its input.
    _assert_raises(ValueError, build_time_delay_component, 1.0, 2)
    _assert_raises(ValueError, build_time_delay_component, np.nan)
    _assert_raises(ValueError, build_time_delay_component, np.inf)


if __name__ == "__main__":
    test_mod_detector_components()
