import NuRadioReco.framework.base_shower


class RadioShower(NuRadioReco.framework.base_shower.BaseShower):

    def __init__(self, shower_id=0, station_ids=None):
        self.__station_ids = station_ids
        super().__init__(shower_id=shower_id)

    def get_station_ids(self):
        return self.__station_ids

    def has_station_ids(self, ids):
        for station_id in ids:
            if station_id not in self.__station_ids:
                return False
        return True

    def serialize(self):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.serialize_radio_shower`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("RadioShower.serialize")
        return nur_legacy.serialize_radio_shower(self)

    def deserialize(self, data_pkl):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.deserialize_radio_shower`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("RadioShower.deserialize")
        nur_legacy.deserialize_radio_shower(self, data_pkl)
