"""
This module contains utility functions for geometry calculations.

In particular to calculate time delays between positions for a given arrival
direction and to simulate reflection and refraction at boundaries between different media.
"""

from NuRadioReco.utilities import units
from NuRadioReco.utilities.constants import n_air_sea_level
from numpy.lib import scimath as SM
from scipy import constants
from scipy.spatial.transform import Rotation
import numpy as np
import logging
import warnings
logger = logging.getLogger('NuRadioReco.geometryUtilities')
SPEED_OF_LIGHT = constants.c * units.m / units.s

def get_time_delay_from_direction(zenith, azimuth, positions, n=n_air_sea_level):
    """
    Calculate the time delay between given positions for an arrival direction

    Parameters
    ----------

    zenith: float [rad]
        Zenith angle in convention up = 0
    azimuth: float [rad]
        Azimuth angle in convention East = 0, counter-clock-wise
    positions: array[N x 3]
        Positions on ground
    n: float (default: `NuRadioReco.utilities.constants.n_air_sea_level`)
        Index of refraction of propagation medium. By default, air at sea level is assumed

    Returns
    -------
    times: np.array of floats
        Time delays
    """
    shower_axis = np.array([np.sin(zenith) * np.cos(azimuth), np.sin(zenith) * np.sin(azimuth), np.cos(zenith)])

    times = -(1 / (constants.c / n)) * np.dot(positions, shower_axis) * units.s

    return times


def rot_z(angle):
    """Angle helper function"""
    m = np.array(
        [
            [np.cos(angle), -1 * np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ]
    )
    return m


def rot_x(angle):
    """Angle helper function"""
    m = np.array(
        [
            [1, 0, 0],
            [0, np.cos(angle), -1 * np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)]
        ]
    )
    return m


def rot_y(angle):
    """Angle helper function"""
    m = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-1 * np.sin(angle), 0, np.cos(angle)]
        ]
    )
    return m


def get_efield_in_spherical_coords(efield, theta, phi):
    """
    Get 3D electric field from cartesian coordinates in spherical coordinates,
    using the arrival directions theta and phi

    Parameters
    ----------
    efield: np.array
        Electric field in cartesian coordinates
    theta: float
        Zenith angle of the arriving signal
    phi: float
        Azimuth angle of the arriving signal

    Returns
    -------
    np.array
        Electric field in spherical coordinates
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)
    e1 = np.array([st * cp, st * sp, ct])
    e2 = np.array([ct * cp, ct * sp, -st])
    e3 = np.array([-sp, cp, 0])

    transformation_matrix = np.matrix([e1, e2, e3])

    efield_2 = np.squeeze(np.asarray(np.dot(transformation_matrix, efield)))
    return efield_2


def _get_fresnel_indices(n_2, n_1):
    """
    Returns the refractive indices of the Fresnel functions, with the deprecated defaults n_2 = 1.3 and n_1 = 1
    (and a DeprecationWarning pointing to the caller) for those not given.
    """
    if n_2 is None or n_1 is None:
        warnings.warn(
            "The defaults n_2=1.3 and n_1=1 of the geometryUtilities Fresnel functions are deprecated; "
            "pass both refractive indices explicitly.", DeprecationWarning, stacklevel=3)
    return 1.3 if n_2 is None else n_2, 1. if n_1 is None else n_1


def get_fresnel_angle(zenith_incoming, n_2=None, n_1=None):
    """ Apply Snell's law for given zenith angle, when a signal travels from n1 to n2

    Parameters
    ----------
    zenith_incoming: float
        Zenith angle of the incoming signal
    n_2: float
        Refractive index of the medium the signal is transmitted into.
        Required (the default 1.3 is deprecated)
    n_1: float
        Refractive index of the medium the signal is coming from.
        Required (the default 1 is deprecated)

    Returns
    -------
    float
        Fresnel angle
    """
    n_2, n_1 = _get_fresnel_indices(n_2, n_1)
    t = n_1 / n_2 * np.sin(zenith_incoming)
    if t > 1:
        logger.debug('Fresnel refraction results in unphysical values, refraction from {n1} to {n2} with incoming angle {zenith:.1f}, returning None'.format(
            n1=n_1, n2=n_2, zenith=np.rad2deg(zenith_incoming)))
        return None
    else:
        if zenith_incoming > 0.5 * np.pi:
            return np.pi - np.arcsin(t)

        return np.arcsin(t)


def get_fresnel_t_p(zenith_incoming, n_2=None, n_1=None):
    """  returns the coefficient t which is the ratio of the transmitted wave's
    electric field amplitude to that of the incident wave for parallel polarization (p-wave)
    this polarization corresponds to the eTheta polarization

    parallel and perpendicular refers to the signal's polarization with respect
    to the 'plane of incident' which is defined as: "the plane of incidence
    is the plane which contains the surface normal and the propagation vector
    of the incoming radiation."

    Parameters
    ----------
    zenith_incoming: float
        Zenith angle of the incoming signal
    n_2: float
        Refractive index of the medium the signal is transmitted into.
        Required (the default 1.3 is deprecated)
    n_1: float
        Refractive index of the medium the signal is coming from.
        Required (the default 1 is deprecated)

    Returns
    -------
    float
        Fresnel coefficient t for theta (parallel) polarization
    """
    n_2, n_1 = _get_fresnel_indices(n_2, n_1)
    zenith_outgoing = get_fresnel_angle(zenith_incoming, n_2, n_1)
    if zenith_outgoing is None:    #check for total internal reflection
        return 0

    t = 2 * n_1 * np.cos(zenith_incoming) / (n_1 * np.cos(zenith_outgoing) + n_2 * np.cos(zenith_incoming))
    return t


def get_fresnel_t_s(zenith_incoming, n_2=None, n_1=None):
    """  returns the coefficient t which is the ratio of the transmitted wave's
    electric field amplitude to that of the incident wave for perpendicular polarization (s-wave)
    this polarization corresponds to the ePhi polarization

    parallel and perpendicular refers to the signal's polarization with respect
    to the 'plane of incident' which is defined as: "the plane of incidence
    is the plane which contains the surface normal and the propagation vector
    of the incoming radiation."

    Parameters
    ----------
    zenith_incoming: float
        Zenith angle of the incoming signal
    n_2: float
        Refractive index of the medium the signal is transmitted into.
        Required (the default 1.3 is deprecated)
    n_1: float
        Refractive index of the medium the signal is coming from.
        Required (the default 1 is deprecated)

    Returns
    -------
    float
        Fresnel coefficient t for phi (perpendicular) polarization
    """
    n_2, n_1 = _get_fresnel_indices(n_2, n_1)
    zenith_outgoing = get_fresnel_angle(zenith_incoming, n_2, n_1)
    if zenith_outgoing is None:    #check for total internal reflection
        return 0

    t = 2 * n_1 * np.cos(zenith_incoming) / (n_1 * np.cos(zenith_incoming) + n_2 * np.cos(zenith_outgoing))
    return t


def get_fresnel_r_p(zenith_incoming, n_2=None, n_1=None):
    """  returns the coefficient r which is the ratio of the reflected wave's
    electric field amplitude to that of the incident wave for parallel polarization (p-wave)
    this polarization corresponds to the eTheta polarization

    parallel and perpendicular refers to the signal's polarization with respect
    to the 'plane of incident' which is defined as: "the plane of incidence
    is the plane which contains the surface normal and the propagation vector
    of the incoming radiation."

    Parameters
    ----------
    zenith_incoming: float
        Zenith angle of the incoming signal
    n_2: float
        Refractive index of the medium the signal is reflected from.
        Required (the default 1.3 is deprecated)
    n_1: float
        Refractive index of the medium the signal is coming from.
        Required (the default 1 is deprecated)

    Returns
    -------
    float
        Fresnel coefficient r for theta (parallel) polarization
    """
    n_2, n_1 = _get_fresnel_indices(n_2, n_1)
    n = n_2 / n_1
    return np.conjugate((n**2 * np.cos(zenith_incoming) - SM.sqrt(n**2 - np.sin(zenith_incoming)**2)) / \
                        (n**2 * np.cos(zenith_incoming) + SM.sqrt(n**2 - np.sin(zenith_incoming)**2)))


def get_fresnel_r_s(zenith_incoming, n_2=None, n_1=None):
    """  returns the coefficient r which is the ratio of the reflected wave's
    electric field amplitude to that of the incident wave for perpendicular polarization (s-wave)
    this polarization corresponds to the ePhi polarization

    parallel and perpendicular refers to the signal's polarization with respect
    to the 'plane of incident' which is defined as: "the plane of incidence
    is the plane which contains the surface normal and the propagation vector
    of the incoming radiation."

    Parameters
    ----------
    zenith_incoming: float
        Zenith angle of the incoming signal
    n_2: float
        Refractive index of the medium the signal is reflected from.
        Required (the default 1.3 is deprecated)
    n_1: float
        Refractive index of the medium the signal is coming from.
        Required (the default 1 is deprecated)

    Returns
    -------
    float
        Fresnel coefficient r for phi (perpendicular) polarization
    """
    n_2, n_1 = _get_fresnel_indices(n_2, n_1)
    n = n_2 / n_1
    return np.conjugate((np.cos(zenith_incoming) - SM.sqrt(n**2 - np.sin(zenith_incoming)**2)) / \
                        (np.cos(zenith_incoming) + SM.sqrt(n**2 - np.sin(zenith_incoming)**2)))


def fresnel_factors_and_signal_zenith(detector, station, channel_id, zenith, ice_model=None):
    """
    Handles potential refraction into the firn if necessary.
    Returns the zenith angle at the antenna and the fresnel coefficients t for theta (parallel)
    and phi (perpendicular) polarization.

    This function considers the following three cases:

    * A refraction into the firm is simulated if the signal is coming from above,
      the antenna is below the surface (= has a negative z-coordinate), and
      `station.is_cosmic_ray()` is True.
    * A refraction from firm to air is simulated when the signal is coming from below and
      the antenna is above the surface.
    * No refraction is simulated if non of the aferomentioned conditions apply.

    .. warning::

        For deeper channels this function might be inacccurate. Consider using raytracing.
        This function uses the flag `station.is_cosmic_ray()` instead of checking whether the
        electric field is at the position of the antenna.

    Parallel and perpendicular refers to the signal's polarization with respect
    to the 'plane of incident' which is defined as: "the plane of incidence
    is the plane which contains the surface normal and the propagation vector
    of the incoming radiation".

    Parameters
    ----------
    detector: NuRadioReco.detector.Detector
        Detector object
    station: NuRadioReco.detector.Station
        Station object
    channel_id: int
        Channel ID of the desired channel
    zenith: float
        Zenith angle of the incoming signal
    ice_model: str or `NuRadioMC.utilities.medium_base.IceModel`, optional
        Ice model for the refractive index at the surface. Default: from the detector or the site
        (see `NuRadioMC.utilities.medium.get_station_refractive_index`)

    Returns
    -------
    zenith_antenna: float
        Zenith angle at the antenna (potentially including refraction)
    t_theta: float
        Fresnel transmission coefficient for theta polarization
    t_phi: float
        Fresnel transmission coefficient for phi polarization
    """
    # no reflection/refraction at the ice-air boundary
    zenith_antenna = zenith
    t_theta = 1.
    t_phi = 1.

    def get_n(z):
        from NuRadioMC.utilities import medium  # not at module level: keeps this module light (see NuRadioReco.utilities)
        return medium.get_station_refractive_index(detector, station.get_id(), z, ice_model)

    def get_n_ice_surface():
        return get_n(-0.01 * units.m)

    def get_n_air():
        return get_n(0.01 * units.m)

    position = detector.get_relative_position(station.get_id(), channel_id)
    # first check case if signal comes from above
    if zenith <= 0.5 * np.pi and station.is_cosmic_ray() and position[2] <= 0:
        if position[2] < -3 * units.m:
            logger.warning(
                "This function might return inaccurate results for deep in-ice antennas. "
                "Consider using raytracing instead.")

        # is antenna below surface?
        n_ice = get_n_ice_surface()
        n_air = get_n_air()
        zenith_antenna = get_fresnel_angle(zenith, n_ice, n_air)
        t_theta = get_fresnel_t_p(zenith, n_ice, n_air)
        t_phi = get_fresnel_t_s(zenith, n_ice, n_air)
        logger.debug((
            "Channel {}: electric field is refracted into the firn. "
            "theta {:.0f} -> {:.0f}. Transmission coefficient p (eTheta) "
            "{:.2f} s (ePhi) {:.2f}".format(channel_id, zenith / units.deg,
            zenith_antenna / units.deg, t_theta, t_phi)))

    elif position[2] > 0 and zenith > 0.5 * np.pi:
        # now the signal is coming from below, do we have an antenna above the surface?
        zenith_antenna = get_fresnel_angle(zenith, n_2=get_n_air(), n_1=get_n_ice_surface())

    if zenith_antenna is None:
        logger.warning(
            "Fresnel reflection at air-firn boundary leads to unphysical results, "
            "no reconstruction possible")
        return None, None, None

    return zenith_antenna, t_theta, t_phi


def analytic_plane_wave_fit(dt, pos, n_index=n_air_sea_level):
    """Analytic plane wave fit

    Given three time delays ``dt`` and three positions
    ``pos``, returns the analytic solution(s) to the
    plane wave fit.

    .. Note::
      An analytic solution exists only for three time delays / positions;
      if more than three are given, only the first three are used.

    Parameters
    ----------
    dt : (3)-shaped np.array of floats
        The (relative) times of the signal arrival
    pos : (3, 3)-shaped np.array
        The 3D positions of the three observers.
        The first axis corresponds to the three observers,
        the second axis to their x, y and z coordinates.
    n_index : float, default `NuRadioReco.utilities.constants.n_air_sea_level`
        The index of refraction

    Returns
    -------
    (theta, phi) : tuple of floats
        Zenith and azimuth of the analytic solution

    Notes
    -----
    Note that the solution returned is not unique; mirroring the direction
    in the plane formed by the three observer positions also gives
    a valid solution. If this plane is the x-y plane (all observers have the same
    z coordinate), the solution coming from above (zenith < pi/2) is returned.
    """
    if len(dt) > 3:
        logger.warning("System overdetermined, using only first three time delays & observers")

    import radiotools.helper as hp  # lazy: radiotools is not needed to import this module

    dpos = pos - pos[0:1]
    rot = None

    # If the observers don't all have the same z coord,
    # we perform a rotation such that they do
    if not all(np.abs(dpos[:,2]) <= 1e-8):
        rot_angle, phi_dpos = hp.cartesian_to_spherical(*np.cross(dpos[1], dpos[2]))
        rot = Rotation.from_rotvec(
            np.sign(rot_angle - np.pi/2) * rot_angle
            * hp.spherical_to_cartesian(np.pi/2, phi_dpos + np.pi/2))
        pos_xy = rot.apply(dpos)[1:3, 0:2]
    else:
        pos_xy = dpos[1:3, 0:2]

    ds = SPEED_OF_LIGHT * np.array(dt) / n_index
    ds = ds[1:3] - ds[0]

    sol_vector = -np.linalg.inv(pos_xy) @ ds # - sign because we want the source direction
    sin_theta = np.linalg.norm(sol_vector)

    if sin_theta > 1:
        logger.warning("No valid solution!")
        return np.nan, np.nan

    if rot is None:
        return np.arcsin(sin_theta), np.arctan2(sol_vector[1], sol_vector[0])
    else: # we have rotated our coordinate system, so we should rotate back
        theta_rot, phi_rot = np.arcsin(sin_theta), np.arctan2(sol_vector[1], sol_vector[0])
        v_rot = hp.spherical_to_cartesian(theta_rot, phi_rot)
        zenith, azimuth = hp.cartesian_to_spherical(*rot.apply(v_rot, inverse=True))
        return zenith, azimuth
