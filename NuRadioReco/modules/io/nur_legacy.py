"""
Encoding and decoding of the framework objects in the pickle based ``.nur`` format (deprecated).

NuRadioReco writes parquet (`NuRadioReco.modules.io.eventWriter`). This module only keeps ``.nur`` files
readable (`NuRadioReco.modules.io.eventReaderNur`, ``nuradio-analyse convert``); it will be removed together
with them. Each object is stored as a pickled dict, nested objects as pickled bytes inside it.

The ``serialize_*`` functions return these bytes (``serialize_parameters``: the dict), the ``deserialize_*``
functions fill an existing (newly constructed) object in place. The ``serialize`` / ``deserialize`` methods of
the framework classes are deprecated wrappers around them.
"""

import itertools
import pickle
import warnings

import NuRadioReco.framework.channel
import NuRadioReco.framework.electric_field
import NuRadioReco.framework.hybrid_information
import NuRadioReco.framework.hybrid_shower
import NuRadioReco.framework.parameters
import NuRadioReco.framework.particle
import NuRadioReco.framework.radio_shower
import NuRadioReco.framework.sim_channel
import NuRadioReco.framework.sim_emitter
import NuRadioReco.framework.sim_station
import NuRadioReco.framework.station
import NuRadioReco.framework.trigger
from NuRadioReco.framework.parameters import eventParameters as evp
from NuRadioReco.utilities import io_utilities, version
from NuRadioReco.utilities.io_utilities import _dumps

import logging

logger = logging.getLogger('NuRadioReco.nur_legacy')


def warn_deprecated(method):
    """
    Emit the ``FutureWarning`` of a deprecated ``serialize`` / ``deserialize`` method of a framework class.

    Parameters
    ----------
    method : str
        Name of the method, e.g. ``"Event.serialize"``.
    """
    warnings.warn(
        f"`{method}` is deprecated: NuRadioReco writes parquet (eventWriter / eventReader). "
        "The .nur encoding moved to `NuRadioReco.modules.io.nur_legacy` and will be removed with the .nur format.",
        FutureWarning, stacklevel=3)


# ParameterStorage

def serialize_parameters(obj):
    """
    The parameters, covariances and parameter types of a
    `~NuRadioReco.framework.parameter_storage.ParameterStorage` as a dict (not pickled).
    """
    parameters = {str(key): obj._parameters[key] for key in obj._parameters}
    parameter_covariances = {
        (str(key[0]), str(key[1])): obj._parameter_covariances[key]
        for key in obj._parameter_covariances}

    return {
        "_parameters": parameters,
        "_parameter_covariances": parameter_covariances,
        "_parameter_types": [parameter_type.__name__ for parameter_type in obj._parameter_types]
    }


def deserialize_parameters(obj, data):
    """
    Set the parameters and covariances of a `~NuRadioReco.framework.parameter_storage.ParameterStorage`
    from the dict of `serialize_parameters`.
    """
    # for backward compatibility
    if 'parameters' in data:
        data['_parameters'] = data['parameters']

    if 'parameter_covariances' in data:
        data['_parameter_covariances'] = data['parameter_covariances']

    parameters = data["_parameters"]
    parameter_covariances = data.get("_parameter_covariances", {})
    if "_parameter_types" in data:
        parameter_types = [NuRadioReco.framework.parameters.__dict__[parameter_type]
                           for parameter_type in data["_parameter_types"]]
    else:
        parameter_types = obj._parameter_types

    for parameter_type in parameter_types:
        for key in parameter_type:
            if str(key) in parameters:
                obj._parameters[key] = parameters[str(key)]

        if len(parameter_covariances):
            for key in itertools.product(parameter_type, parameter_type):
                if (str(key[0]), str(key[1])) in parameter_covariances:
                    obj._parameter_covariances[key] = parameter_covariances[(str(key[0]), str(key[1]))]


# Traces

def serialize_trace(trace):
    """ Sampling rate, trace and start time of a `~NuRadioReco.framework.base_trace.BaseTrace` (None if no trace). """
    time_trace = trace.get_trace()
    # if there is no trace, the above will return np.array(None).
    if not time_trace.shape:
        return None
    data = {'sampling_rate': trace.get_sampling_rate(),
            'time_trace': time_trace,
            'trace_start_time': trace.get_trace_start_time()}
    return _dumps(data, protocol=4)


def deserialize_trace(trace, data_pkl):
    data = pickle.loads(data_pkl)
    trace.set_trace(data['time_trace'], data['sampling_rate'])
    if 'trace_start_time' in data.keys():
        trace.set_trace_start_time(data['trace_start_time'])


def serialize_channel(channel, save_trace):
    base_trace_pkl = None
    if save_trace:
        base_trace_pkl = serialize_trace(channel)

    data = serialize_parameters(channel)

    if channel.has_extra_trigger_channel():
        trigger_channel_pkl = serialize_channel(channel.get_trigger_channel(), save_trace)
    else:
        trigger_channel_pkl = None

    data.update({
        'id': channel.get_id(),
        'group_id': channel._group_id,
        'base_trace': base_trace_pkl,
        'trigger_channel_pkl': trigger_channel_pkl,
    })

    return _dumps(data, protocol=4)


def deserialize_channel(channel, data_pkl):
    data = pickle.loads(data_pkl)
    if data['base_trace'] is not None:
        deserialize_trace(channel, data['base_trace'])

    deserialize_parameters(channel, data)
    channel._id = data['id']
    channel._group_id = data.get('group_id')  # Attempts to load group_id, returns None if not found

    trigger_channel_pkl = data.get("trigger_channel_pkl", None)
    if trigger_channel_pkl is not None:
        trigger_channel = NuRadioReco.framework.channel.Channel(None)
        deserialize_channel(trigger_channel, trigger_channel_pkl)
        channel._trigger_channel = trigger_channel
    else:
        channel._trigger_channel = None


def serialize_sim_channel(sim_channel, save_trace):
    data = {
        'shower_id': sim_channel.get_shower_id(),
        'ray_tracing_id': sim_channel.get_ray_tracing_solution_id(),
        'channel': serialize_channel(sim_channel, save_trace)
    }

    return _dumps(data, protocol=4)


def deserialize_sim_channel(sim_channel, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_channel(sim_channel, data['channel'])

    sim_channel._shower_id = data['shower_id']
    sim_channel._ray_tracing_id = data['ray_tracing_id']


def serialize_electric_field(efield, save_trace):
    base_trace_pkl = None
    if save_trace:
        base_trace_pkl = serialize_trace(efield)

    data = serialize_parameters(efield)

    data.update({
        'channel_ids': efield._channel_ids,
        '_shower_id': efield._shower_id,
        '_ray_tracing_id': efield._ray_tracing_id,
        'position': efield._position,
        'base_trace': base_trace_pkl
    })

    return _dumps(data, protocol=4)


def deserialize_electric_field(efield, data_pkl):
    data = pickle.loads(data_pkl)
    if data['base_trace'] is not None:
        deserialize_trace(efield, data['base_trace'])

    deserialize_parameters(efield, data)

    if 'position' in data:  # for backward compatibility
        efield._position = data['position']

    efield._channel_ids = data['channel_ids']
    efield._shower_id = data.get('_shower_id', None)
    efield._ray_tracing_id = data.get('_ray_tracing_id', None)


# Triggers

def serialize_trigger(trigger):
    data = serialize_parameters(trigger)
    data['_name'] = trigger.get_name()
    data['_trigger_type'] = trigger.get_type()
    return _dumps(data, protocol=4)


def deserialize_trigger(trigger, data_pkl):
    trigger._set_state(pickle.loads(data_pkl))


def deserialize_triggers(triggers_pkl):
    """
    Create the triggers from their serialized form, see `serialize_trigger`.

    Parameters
    ----------
    triggers_pkl : list of bytes
        The serialized triggers.

    Returns
    -------
    triggers : dict
        Trigger name -> trigger object (of the class registered for its type; unknown types
        are read as `~NuRadioReco.framework.trigger.Trigger`).
    """
    Trigger = NuRadioReco.framework.trigger.Trigger
    triggers = {}
    for data_pkl in triggers_pkl:
        data = pickle.loads(data_pkl)
        trigger_type = data['_trigger_type']
        cls = NuRadioReco.framework.trigger._TRIGGER_CLASSES.get(trigger_type)
        if cls is None:
            logger.warning(f"Unknown trigger type '{trigger_type}': read as base class `Trigger`.")
            cls = Trigger
        trigger = cls.__new__(cls)
        Trigger.__init__(trigger, None, trigger_type=trigger_type)  # defaults for values missing in legacy files
        trigger._set_state(data)
        triggers[trigger.get_name()] = trigger

    return triggers


# Stations

def serialize_base_station(station, save_efield_traces):
    trigger_pkls = [serialize_trigger(trigger) for trigger in station.get_triggers().values()]
    efield_pkls = [serialize_electric_field(efield, save_trace=save_efield_traces)
                   for efield in station.get_electric_fields()]

    station_time_dict = io_utilities._astropy_to_dict(station.get_station_time())

    data = serialize_parameters(station)
    data.update({
        '_station_id': station.get_id(),
        '_station_time': station_time_dict,
        '_particle_type': station.get_particle_type(),
        'triggers': trigger_pkls,
        '_triggered': station._triggered,
        'electric_fields': efield_pkls
    })

    return _dumps(data, protocol=4)


def deserialize_base_station(station, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_parameters(station, data)

    if 'triggers' in data:
        station._triggers = deserialize_triggers(data['triggers'])
        station._triggered = data['_triggered']

    for electric_field in data['electric_fields']:
        efield = NuRadioReco.framework.electric_field.ElectricField([])
        deserialize_electric_field(efield, electric_field)
        station.add_electric_field(efield)

    # For backward compatibility, now ARIANNA parameters are stored in `_parameters`.
    if '_ARIANNA_parameters' in data:
        for key in data['_ARIANNA_parameters']:
            station.set_parameter(key, data['_ARIANNA_parameters'][key])

    station._station_id = data['_station_id']
    if data['_station_time'] is not None:
        station.set_station_time(io_utilities._time_object_to_astropy(data['_station_time']))

    station._particle_type = data['_particle_type']


def serialize_sim_station(sim_station, save_channel_traces, save_efield_traces):
    data = {'__magnetic_field_vector': sim_station.get_magnetic_field_vector(),
            '__simulation_weight': sim_station.get_simulation_weight(),
            'channels': [serialize_sim_channel(channel, save_trace=save_channel_traces)
                         for channel in sim_station.iter_channels()],
            'base_station': serialize_base_station(sim_station, save_efield_traces=save_efield_traces)}
    return _dumps(data, protocol=4)


def deserialize_sim_station(sim_station, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_base_station(sim_station, data['base_station'])
    sim_station.set_magnetic_field_vector(data['__magnetic_field_vector'])
    sim_station.set_simulation_weight(data['__simulation_weight'])
    if 'channels' in data.keys():
        for channel_pkl in data['channels']:
            channel = NuRadioReco.framework.sim_channel.SimChannel(0, 0, 0)
            deserialize_sim_channel(channel, channel_pkl)
            sim_station.add_channel(channel)


def serialize_station(station, mode):
    """
    Serialize a `~NuRadioReco.framework.station.Station`.

    Parameters
    ----------
    station : `~NuRadioReco.framework.station.Station`
    mode : dict
        Which traces to store: keys ``'Channels'``, ``'ElectricFields'``, ``'SimChannels'``,
        ``'SimElectricFields'`` with bool values (missing: False).
    """
    save_efield_traces = 'ElectricFields' in mode and mode['ElectricFields'] is True
    base_station_pkl = serialize_base_station(station, save_efield_traces=save_efield_traces)

    save_channel_trace = mode.get('Channels', False)
    channels_pkl = [serialize_channel(channel, save_channel_trace) for channel in station.iter_channels()]

    sim_station_pkl = None
    if station.has_sim_station():
        sim_station_pkl = serialize_sim_station(
            station.get_sim_station(),
            save_channel_traces=mode.get('SimChannels', False),
            save_efield_traces=mode.get('SimElectricFields', False))

    data = {'__reference_reconstruction': station.get_reference_reconstruction(),
            'channels': channels_pkl,
            'base_station': base_station_pkl,
            'sim_station': sim_station_pkl}

    return _dumps(data, protocol=4)


def deserialize_station(station, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_base_station(station, data['base_station'])

    if data['sim_station'] is None:
        station.set_sim_station(None)
    else:
        sim_station = NuRadioReco.framework.sim_station.SimStation(None)
        deserialize_sim_station(sim_station, data['sim_station'])
        station.set_sim_station(sim_station)

    for channel_pkl in data['channels']:
        channel = NuRadioReco.framework.channel.Channel(0)
        deserialize_channel(channel, channel_pkl)
        station.add_channel(channel)

    station.set_reference_reconstruction(data['__reference_reconstruction'])


# Showers, emitters, particles

def serialize_base_shower(shower):
    data = serialize_parameters(shower)
    data['_id'] = shower.get_id()
    return _dumps(data, protocol=4)


def deserialize_base_shower(shower, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_parameters(shower, data)
    shower._id = data.get('_id', None)


def serialize_radio_shower(shower):
    data = {
        'station_ids': shower.get_station_ids(),
        'base_shower': serialize_base_shower(shower)
    }
    return _dumps(data, protocol=4)


def deserialize_radio_shower(shower, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_base_shower(shower, data['base_shower'])
    shower._RadioShower__station_ids = data['station_ids']  # no setter: the ids are set in the constructor


def serialize_hybrid_shower(shower):
    """ The hybrid detector (if any) is stored with its class and its own ``serialize`` method. """
    hybrid_detector = shower.get_hybrid_detector()
    if hybrid_detector is not None:
        detector_info = {
            'data': hybrid_detector.serialize(),
            'class': hybrid_detector.__class__
        }
    else:
        detector_info = None
    data = {
        'base_shower': serialize_base_shower(shower),
        'name': shower.get_name(),
        'detector': detector_info
    }
    return _dumps(data, protocol=4)


def deserialize_hybrid_shower(shower, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_base_shower(shower, data['base_shower'])
    shower._HybridShower__name = data['name']  # no setter: the name is set in the constructor
    if data['detector'] is not None:
        det = data['detector']['class']()
        det.deserialize(data['detector']['data'])
        shower.set_hybrid_detector(det)


def serialize_hybrid_information(hybrid_information):
    data = {
        'shower_pickles': [serialize_hybrid_shower(shower) for shower in hybrid_information.get_hybrid_showers()]
    }
    return _dumps(data, protocol=4)


def deserialize_hybrid_information(hybrid_information, data_pkl):
    for shower_pkl in pickle.loads(data_pkl)['shower_pickles']:
        shower = NuRadioReco.framework.hybrid_shower.HybridShower('')
        deserialize_hybrid_shower(shower, shower_pkl)
        hybrid_information.add_hybrid_shower(shower)


def serialize_emitter(emitter):
    data = serialize_parameters(emitter)
    data.update({
        'station_ids': emitter.get_station_ids(),
        '_id': emitter.get_id()
    })

    return _dumps(data, protocol=4)


def deserialize_emitter(emitter, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_parameters(emitter, data)
    emitter._id = data.get('_id', None)
    emitter._Emitter__station_ids = data['station_ids']  # no setter: the ids are set in the constructor


def serialize_particle(particle):
    data = serialize_parameters(particle)
    data['_id'] = particle.get_id()
    return _dumps(data, protocol=4)


def deserialize_particle(particle, data_pkl):
    data = pickle.loads(data_pkl)
    deserialize_parameters(particle, data)
    particle._id = data.get('_id', None)


# Event

def serialize_event(evt, mode):
    """
    Serialize an `~NuRadioReco.framework.event.Event` (as the ``.nur`` writer did).

    Sets ``eventParameters.hash_NuRadioMC`` on the event.

    Parameters
    ----------
    evt : `~NuRadioReco.framework.event.Event`
    mode : dict
        Which traces to store, see `serialize_station`.

    Returns
    -------
    bytes
        The serialized event.
    """
    evt.set_parameter(evp.hash_NuRadioMC, version.get_NuRadioMC_commit_hash())

    stations_pkl = [serialize_station(station, mode) for station in evt.get_stations()]

    showers_pkl = [serialize_radio_shower(shower) for shower in evt.get_showers()]
    sim_showers_pkl = [serialize_radio_shower(shower) for shower in evt.get_sim_showers()]
    sim_emitters_pkl = [serialize_emitter(emitter) for emitter in evt.get_sim_emitters()]
    particles_pkl = [serialize_particle(particle) for particle in evt.get_particles()]

    hybrid_info = serialize_hybrid_information(evt.get_hybrid_information())

    modules_out_event = []
    for value in evt.get_module_registry():  # remove module instances (this will just blow up the file size)
        modules_out_event.append([value[0], None, value[2]])
        invalid_keys = [key for key, val in value[2].items() if isinstance(val, BaseException)]
        if len(invalid_keys):
            logger.warning(f"The following arguments to module {value[0]} could not be "
                           f"serialized and will not be stored: {invalid_keys}")

    modules_out_station = {}
    for station_id in evt._Event__modules_station:  # no getter for the station ids with registered modules
        modules_out_station[station_id] = []
        for value in evt.get_module_registry(station_id):
            modules_out_station[station_id].append([value[0], value[1], None, value[3]])
            invalid_keys = [key for key, val in value[3].items() if isinstance(val, BaseException)]
            if len(invalid_keys):
                logger.warning(f"The following arguments to module {value[0]} could not be "
                               f"serialized and will not be stored: {invalid_keys}")

    data = serialize_parameters(evt)

    event_time = evt.get_event_time() if evt.has_event_time() else None  # get_event_time raises if not set
    event_time_dict = io_utilities._astropy_to_dict(event_time)
    data.update({
        '__run_number': evt.get_run_number(),
        '_id': evt.get_id(),
        '__event_time': event_time_dict,
        'stations': stations_pkl,
        'showers': showers_pkl,
        'sim_showers': sim_showers_pkl,
        'sim_emitters': sim_emitters_pkl,
        'particles': particles_pkl,
        'hybrid_info': hybrid_info,
        '__modules_event': modules_out_event,
        '__modules_station': modules_out_station
    })

    return _dumps(data, protocol=4)


def deserialize_event(evt, data_pkl):
    """
    Fill an `~NuRadioReco.framework.event.Event` from its serialized form (an event of a ``.nur`` file).

    Parameters
    ----------
    evt : `~NuRadioReco.framework.event.Event`
        A new event, e.g. ``Event(0, 0)``.
    data_pkl : bytes
        The serialized event.
    """
    data = pickle.loads(data_pkl)

    for station_pkl in data['stations']:
        station = NuRadioReco.framework.station.Station(0)
        deserialize_station(station, station_pkl)
        evt.set_station(station)
    if 'showers' in data.keys():
        for shower_pkl in data['showers']:
            shower = NuRadioReco.framework.radio_shower.RadioShower(None)
            deserialize_radio_shower(shower, shower_pkl)
            evt.add_shower(shower)
    if 'sim_showers' in data.keys():
        for shower_pkl in data['sim_showers']:
            shower = NuRadioReco.framework.radio_shower.RadioShower(None)
            deserialize_radio_shower(shower, shower_pkl)
            evt.add_sim_shower(shower)
    if 'sim_emitters' in data.keys():
        for emitter_pkl in data['sim_emitters']:
            emitter = NuRadioReco.framework.sim_emitter.SimEmitter(None)
            deserialize_emitter(emitter, emitter_pkl)
            evt.add_sim_emitter(emitter)
    if 'particles' in data.keys():
        for particle_pkl in data['particles']:
            particle = NuRadioReco.framework.particle.Particle(None)
            deserialize_particle(particle, particle_pkl)
            evt.add_particle(particle)

    hybrid_information = NuRadioReco.framework.hybrid_information.HybridInformation()
    if 'hybrid_info' in data.keys():
        deserialize_hybrid_information(hybrid_information, data['hybrid_info'])
    evt._Event__hybrid_information = hybrid_information  # no setter

    deserialize_parameters(evt, data)

    evt.set_run_number(data['__run_number'])
    evt.set_id(data['_id'])
    evt.set_event_time(io_utilities._time_object_to_astropy(data['__event_time']))

    # For backward compatibility, now generator_info are stored in `_parameters`.
    if 'generator_info' in data:
        for key in data['generator_info']:
            evt.set_parameter(key, data['generator_info'][key])

    if "__modules_event" in data:
        evt._set_module_registry(data['__modules_event'])
    if "__modules_station" in data:
        for station_id, modules in data['__modules_station'].items():
            evt._set_module_registry(modules, station_id=station_id)
