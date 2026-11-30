import NuRadioReco.framework.parameters as parameters
import NuRadioReco.framework.parameter_storage

import logging
logger = logging.getLogger('NuRadioReco.Emitter')


class Emitter(NuRadioReco.framework.parameter_storage.ParameterStorage):

    def __init__(self, emitter_id=0, station_ids=None):
        super().__init__(parameters.emitterParameters)
        self._id = emitter_id
        self.__station_ids = station_ids

    def get_id(self):
        return self._id

    def get_station_ids(self):
        return self.__station_ids

    def has_station_ids(self, ids):
        for station_id in ids:
            if station_id not in self.__station_ids:
                return False

        return True

    def serialize(self):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.serialize_emitter`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("Emitter.serialize")
        return nur_legacy.serialize_emitter(self)

    def deserialize(self, data_pkl):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.deserialize_emitter`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("Emitter.deserialize")
        nur_legacy.deserialize_emitter(self, data_pkl)
