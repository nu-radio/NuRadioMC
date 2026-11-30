import NuRadioReco.framework.base_shower


class HybridShower(NuRadioReco.framework.base_shower.BaseShower):
    def __init__(self, name):
        self.__name = name
        self.__hybrid_detector = None
        super().__init__()

    def get_name(self):
        return self.__name

    def set_hybrid_detector(self, hybrid_detector):
        self.__hybrid_detector = hybrid_detector

    def get_hybrid_detector(self):
        return self.__hybrid_detector

    def serialize(self):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.serialize_hybrid_shower`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("HybridShower.serialize")
        return nur_legacy.serialize_hybrid_shower(self)

    def deserialize(self, data_pkl):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.deserialize_hybrid_shower`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("HybridShower.deserialize")
        nur_legacy.deserialize_hybrid_shower(self, data_pkl)
