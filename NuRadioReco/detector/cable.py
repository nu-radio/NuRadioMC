"""
Parametrised attenuation of coaxial cables.
"""
from radiotools import helper as hp
from NuRadioReco.utilities import units
import logging

logger = logging.getLogger('NuRadioReco.detector.cable')


def _attn_db_per_100ft_LMR_400(frequencies):
    # https://www.timesmicrowave.com/DataSheets/CableProducts/LMR-400.pdf
    return 0.122290 * (frequencies / units.MHz) ** 0.5 + 0.000260 * frequencies / units.MHz


def _attn_db_per_100ft_LMR_240(frequencies):
    # https://www.timesmicrowave.com/DataSheets/CableProducts/LMR-240.pdf
    return 0.242080 * (frequencies / units.MHz) ** 0.5 + 0.000330 * frequencies / units.MHz


_attenuation_db_per_100ft = {
    "LMR_400": _attn_db_per_100ft_LMR_400,
    "LMR_240": _attn_db_per_100ft_LMR_240,
}


def get_available_cables():
    """ Returns the cable types for which a parametrisation is implemented """
    return list(_attenuation_db_per_100ft)


def get_cable_response(frequencies, cable_type, cable_length):
    """
    Returns the amplitude response of a cable (attenuation only, no phase)

    Uses the attenuation per length from the manufacturer's datasheet plus 0.01 dB connector loss.

    Parameters
    ----------
    frequencies: array of floats
        the frequencies for which the response is returned
    cable_type: str
        the cable type, one of `get_available_cables`
    cable_length: float
        the cable length

    Returns
    -------
    array of floats
        the (linear) amplitude response
    """
    if cable_type not in _attenuation_db_per_100ft:
        logger.error("cable type {} not defined".format(cable_type))
        raise NotImplementedError("cable type {} not defined".format(cable_type))

    logger.debug("{} {} {}".format(cable_type, cable_length, type(cable_length)))
    attn = _attenuation_db_per_100ft[cable_type](frequencies) / (100 * units.feet) * cable_length
    attn += 0.01  # dB connector loss
    return 1. / hp.dB_to_linear(attn) ** 0.5
