from NuRadioReco.detector.response import Response

from NuRadioReco.detector.RNO_G.rnog_detector import \
    Detector, _keys_not_in_dict, _check_detector_time, _component_entry_to_response

import copy
import logging
import numpy as np


def replace_value_in_dict(d, keys, value):
    """
    Replaces the value of a nested dict entry.

    Examples
    --------

    .. code-block::

        d = {1: {2: {3: 1, 4: 2}}}
        replace_value_in_dict(d, [1, 2, 4], 14)
        print(d) # {1: {2: {3: 1, 4: 14}}}

    """
    if isinstance(keys, str):
        keys = [keys]

    d_tmp = d
    while True:
        key = keys.pop(0)  # get the first key
        if not len(keys):
            d_tmp[key] = value
            break
        else:
            d_tmp = d_tmp[key]

def build_time_delay_component(time_delay, weight=1, name="MOD_manual_time_delay"):
    """
    Build a signal chain component which applies only a time delay.

    The component is described by an entry of the ``time_delays`` collection.

    Parameters
    ----------
    time_delay: float
        The (signed) time delay in ns.

    weight: float (default: 1)
        The weight of the component in the signal chain (either 1 or -1).

    name: str (default: "MOD_manual_time_delay")
        The name of the component.

    Returns
    -------
    component: dict
        The component description, to be passed to `ModDetector.add_component` or
        `ModDetector.set_component`.
    """
    if weight not in (-1, 1):
        raise ValueError(f"Only a weight of -1 or 1 is allowed (value is {weight}).")

    if not np.isfinite(time_delay):
        raise ValueError(f"Expect a finite time delay (value is {time_delay}).")

    return {
        'collection': 'time_delays',
        'name': name,
        'time_delay': float(time_delay),
        'time_delay_unit': 'ns',
        'weight': weight
    }

class ModDetector(Detector):
    def __init__(self, *args, **kwargs):
        super(ModDetector, self).__init__(*args, **kwargs)
        self.logger = logging.getLogger("NuRadioReco.RNOGDetector.Mod")


    def modify_channel_description(self, station_id, channel_id, keys, value):
        """
        This function allows you to replace/modifty the description of a channel.

        Parameters
        ----------
        station_id: int
            The station id
        channel_id: int
            The channel id
        keys: list of str
            The list of keys of the corresponding part of the description to be changed
        value: various types
            The value of the description to be changed
        """

        if not self.has_station(station_id):
            err = f"Station id {station_id} not commission at {self.get_detector_time()}"
            self.logger.error(err)
            raise ValueError(err)

        channel_dict = self._Detector__get_channel(station_id, channel_id, with_position=True, with_signal_chain=True)
        if _keys_not_in_dict(channel_dict, keys):  # to simplify the code here all keys have to exist already
            raise KeyError(
                f"Could not find {keys} for station.channel {station_id}.{channel_id}.")

        replace_value_in_dict(channel_dict, keys, value)


    @_check_detector_time
    def get_channel(self, station_id, channel_id):
        """
        Returns a dictionary of all channel parameters.

        The dictionary is returned as a "reference" (as every mutable object in python, without a copy call).
        That means, changing entries in this dictionary will change the detector description in memory.

        Parameters
        ----------
        station_id: int
            The station id
        channel_id: int
            The channel id

        Returns
        -------
        channel_info: dict
            Dictionary of channel parameters
        """
        self.get_signal_chain_response(station_id, channel_id)  # this adds `total_response` to dict
        # FS: Removed copy.deepcopy() to increase performance. This class anyway modifies the channel description
        channel_data = self._Detector__get_channel(station_id, channel_id, with_position=True, with_signal_chain=True)

        for key in self._Detector__default_values:

            # In this class overwritting is valid
            if isinstance(self._Detector__default_values[key], dict):
                channel_data[key] = self._Detector__default_values[key][channel_id]
            else:
                channel_data[key] = self._Detector__default_values[key]


        # Add ADC parameter to channel description. This is needed for ADC and trigger modules.
        for key, value in self._Detector__buffered_stations[station_id]["signal_digitizer_config"].items():
            channel_data[f"adc_{key}"] = value

        for key, value in self._Detector__buffered_stations[station_id]["trigger_digitizer_config"].items():
            channel_data[f"trigger_adc_{key}"] = value

        return channel_data


    def modify_station_description(self, station_id, keys, value):
        """
        This function allows you to replace/modifty the description of a channel.

        Parameters
        ----------
        station_id: int
            The station id
        keys: list of str
            The list of keys of the corresponding part of the description to be changed
        value: various types
            The value of the description to be changed
        """
        station_data = self.get_station(station_id)

        if _keys_not_in_dict(station_data, keys):  # to simplify the code here all keys have to exist already
            raise KeyError(
                f"Could not find {keys} for station {station_id}.")

        replace_value_in_dict(station_data, keys, value)

    def add_response(self, station_id, channel_id, response):
        """ Add an additional response to the `total_response`

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        response: response.Response
            A response object to be added to the `total_response`

        """
        orig_response = self.get_signal_chain_response(station_id, channel_id)
        signal_chain_dict = self.get_channel_signal_chain(station_id, channel_id)

        # modify the total response
        signal_chain_dict["total_response"] = orig_response * response

        # write the modified signal chain back to the buffered station
        self._Detector__buffered_stations[station_id]["channels"][channel_id]['signal_chain'] = signal_chain_dict

    def add_component(self, station_id, channel_id, component):
        """ Add an additional component to the `response_chain` and the corresponding response to the `total_response`

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        component: dict
            A dictionary with the properties of the component to be added.

        """

        # generate a response object from the component dict
        component_response = _component_entry_to_response(component, station_id, channel_id)

        orig_response = self.get_signal_chain_response(station_id, channel_id)
        signal_chain_dict = self.get_channel_signal_chain(station_id, channel_id)

        # modify the signal chain
        signal_chain_dict["total_response"] = orig_response * component_response
        signal_chain_dict["response_chain"].append(component)

        # write the modified signal chain back to the buffered station
        self._Detector__buffered_stations[station_id]["channels"][channel_id]['signal_chain'] = signal_chain_dict

    def remove_component(self, station_id, channel_id, component):
        """
        Remove a component from the response chain of a given channel.

        The component is looked up by value, i.e. ``component`` has to be the same
        dictionary that is stored in the response chain. If no matching component is
        found, the signal chain is left unchanged.

        The cached total response is discarded and recalculated by the next call to
        ``get_signal_chain_response``.

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        component: dict
            The component entry (as stored in the response chain) to be removed.
        """

        signal_chain_dict = self.get_channel_signal_chain(station_id, channel_id)

        # Remove the element from the signal chain, if it exists
        try:
            signal_chain_dict["response_chain"].remove(component)
        except ValueError:
            self.logger.error(f"Component to be removed does not exist in signal chain for station '{station_id}', channel '{channel_id}'. No changes made to signal chain.")
            return

        # Invalidate the cached total response
        signal_chain_dict.pop("total_response", None)

        # write the modified signal chain back to the buffered station
        self._Detector__buffered_stations[station_id]["channels"][channel_id]['signal_chain'] = signal_chain_dict

    def get_component_by_name(self, station_id, channel_id, component_name):
        """
        Return the component with the given name from the response chain of a given channel.

        Only the (non-trigger) response chain is searched.

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        component_name: str
            The ``name`` of the component to look for.

        Returns
        -------
        component: dict or None
            The matching component entry, or None if no component with this name exists.
        """
        signal_chain_dict = self.get_channel_signal_chain(station_id, channel_id)
        for ind, existing_component in enumerate(signal_chain_dict["response_chain"]):
            if component_name == existing_component["name"]:
                return existing_component
        return None

    def remove_component_by_name(self, station_id, channel_id, component_name):
        """
        Remove the component with the given name from the channel's response chain.

        Does nothing if no component with this name exists. See ``remove_component``.

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        component_name: str
            The ``name`` of the component to be removed.
        """
        component = self.get_component_by_name(station_id, channel_id, component_name)
        if component is not None:
            self.remove_component(station_id, channel_id, component)

    def set_component(self, station_id, channel_id, component):
        """
        Add a component to the channel's response chain, replacing an existing component
        with the same name.

        If no component with this name exists, this is equivalent to ``add_component``.

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        component: dict
            A dictionary with the properties of the component to be set. The ``name``
            entry determines which existing component is replaced.
        """

        # Check if there already is a component with the same name in the signal chain. If so, remove it.
        existing_component = self.get_component_by_name(station_id, channel_id, component["name"])

        if existing_component is not None:
            self.remove_component(station_id, channel_id, existing_component)

        # Add the new component back in
        self.add_component(station_id, channel_id, component)


    def add_manual_time_delay(self, station_id, channel_id, time_delay, weight=1, name="MOD_manual_time_delay"):
        """ Add an additional time delay to the signal chain and total response

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        time_delay: float
            The (signed) time delay to be added, in ns.

        weight: float (default: 1)
            The weight of the time delay in the total response (either 1 or -1)

        name: str (default: "MOD_manual_time_delay")
            The name of the component to be added
        """

        component = build_time_delay_component(time_delay, weight, name)

        # add the component to the response chain
        self.add_component(station_id, channel_id, component)

    def set_manual_time_delay(self, station_id, channel_id, time_delay, weight=1, name="MOD_manual_time_delay"):
        """ Set an additional time delay in the signal chain and total response

        Unlike `add_manual_time_delay`, an already existing component with the same name is
        replaced instead of being added a second time.

        Parameters
        ----------
        station_id: int
            The station id

        channel_id: int
            The channel id

        time_delay: float
            The manual time delay to be set, in ns. A negative value advances the signal.

        weight: float (default: 1)
            The weight of the time delay in the total response (either 1 or -1)

        name: str (default: "MOD_manual_time_delay")
            The name of the component to be set
        """

        component = build_time_delay_component(time_delay, weight, name)

        # add the component to the response chain
        self.set_component(station_id, channel_id, component)

    def set_channel_position(self, station_id, channel_id, value):
        """
        Set the relative position of a channel.

        Parameters
        ----------
        station_id: int
            The station id
        channel_id: int
            The channel id
        value: array/list of float
            The relative position of the channel
        """
        channel_info = self._Detector__get_channel(
            station_id, channel_id, with_position=True)
        channel_info["channel_position"]['position'] = list(value)

    def set_device_position(self, station_id, device_id, value):
        """
        Set the relative position of a device.

        Parameters
        ----------
        station_id: int
            The station id
        device_id: int
            The device id
        value: array/list of float
            The relative position of the channel
        """
        self.modify_station_description(station_id, ["devices", device_id, "device_position", "position"],
                                        list(value))

    def set_ice_model(self, station_id, model):
        """
        Attach an ice model to a station.

        The model is stored as the description returned by the ``get_description`` method of the
        ice model and is reconstructed on demand by `NuRadioReco.detector.RNO_G.rnog_detector.Detector.get_ice_model`.

        Parameters
        ----------
        station_id: int
            The station id
        model: `NuRadioMC.utilities.medium_base.IceModel`
            The ice model to be attached. Has to implement the ``get_description`` method.

        Notes
        -----
        Ice models exist only for calibrated detector descriptions (shipped as JSON files, produced with
        `NuRadioReco.detector.RNO_G.rnog_detector.Detector.export`); the database does not provide them.

        On a database-queried detector, attach the model after `update` and before `export`, since
        re-querying the description drops it.

        See Also
        --------
        NuRadioReco.detector.RNO_G.rnog_detector.Detector.get_ice_model
        """
        model_spec = model.get_description()
        self._Detector__buffered_stations[station_id]["ice_model"] = model_spec

if __name__ == "__main__":

    det = ModDetector(select_stations=11)

    import datetime
    det.update(datetime.datetime(2023, 1, 1, 0, 0, 0))
    resp = det.get_signal_chain_response(11, 0)
    print(resp.get_time_delay(), resp.calculate_time_delay())
    det.add_manual_time_delay(11, 0, 250)
    resp = det.get_signal_chain_response(11, 0)
    print(resp.get_time_delay(), resp.calculate_time_delay())
