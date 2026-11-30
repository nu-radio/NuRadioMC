import NuRadioReco.framework.hybrid_shower


class HybridInformation():
    def __init__(self):
        self.__hybrid_showers = []
        self.__hybrid_shower_names = []

    def add_hybrid_shower(self, hybrid_shower):
        if hybrid_shower.get_name() in self.__hybrid_shower_names:
            raise ValueError('A hybrid shower with the name {} already exists'.format(hybrid_shower.get_name()))
        self.__hybrid_showers.append(hybrid_shower)
        self.__hybrid_shower_names.append(hybrid_shower.get_name())

    def get_hybrid_showers(self):
        for shower in self.__hybrid_showers:
            yield shower

    def get_hybrid_shower(self, name):
        if name not in self.__hybrid_shower_names:
            raise ValueError('Could not find hybrid shower with name {}'.format(name))
        return self.__hybrid_showers[self.__hybrid_shower_names.index(name)]

    def serialize(self):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.serialize_hybrid_information`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("HybridInformation.serialize")
        return nur_legacy.serialize_hybrid_information(self)

    def deserialize(self, data_pkl):
        """ Deprecated: see `NuRadioReco.modules.io.nur_legacy.deserialize_hybrid_information`. """
        from NuRadioReco.modules.io import nur_legacy
        nur_legacy.warn_deprecated("HybridInformation.deserialize")
        nur_legacy.deserialize_hybrid_information(self, data_pkl)
