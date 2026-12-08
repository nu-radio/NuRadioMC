#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from NuRadioReco.utilities import units, io_utilities
from scipy import interpolate as intp
from scipy import integrate
from radiotools import coordinatesystems as cstrafo
from NuRadioReco.utilities.metaclasses import Singleton
import os
import logging
try:
    from numba import jit, prange, config as numba_config
    numba_available = not numba_config.DISABLE_JIT  # NUMBA_DISABLE_JIT turns jit into a no-op
except ImportError:
    numba_available = False
    prange = range

if not hasattr(np, 'trapezoid'):
    # needed for compatibility with old numpy versions
    np.trapezoid = np.trapz

logger = logging.getLogger("NuRadioMC.SignalGen.ARZ")

######################
######################
# This code is based on "J. Alvarez-Muniz, P. Hansen, A. Romero-Wolf, E. Zas in preparation" which is an extension of
# Alvarez-Muñiz, J., Romero-Wolf, A., & Zas, E. (2011). Practical and accurate calculations of Askaryan radiation. Physical Review D - Particles, Fields, Gravitation and Cosmology, 84(10). https://doi.org/10.1103/PhysRevD.84.103003
# to hadronic showers. Thanks a lot to Jaime Alvarez-Muñiz for providing us with this unpublished work!
#####################
#####################

# define constants
# x0 = 36.08 * units.g / units.cm**2  # radiation length g cm^-2
rho = 0.924 * units.g / units.cm ** 3  # density g cm^-3
xmu = 12.566370e-7 * units.newton / units.ampere ** 2
c = 2.99792458e8 * units.m / units.s
# e = 1.602177e-19 * units.coulomb


def _prepare_vector_potential(N, dt, theta, profile_depth, profile_ce, n_index, distance,
                              interp_factor, shift_for_xmax):
    """
    Time grid, charge-excess profile and observer position for `get_vector_potential`.

    Shared by `get_vector_potential` and `get_vector_potential_numba`. See `get_vector_potential`
    for the parameters.

    Returns
    -------
    ttt: array of floats
        the time grid (N + 1 samples)
    profile_dense, profile_ce_interp: arrays of floats
        depth and charge excess of the (optionally interpolated, see ``interp_factor``) profile
    length: array of floats
        ``profile_dense`` converted to positions along the shower axis
    X: array of floats (3)
        observer position in the ARZ reference frame
    xntot: float
        total charged track length
    """
    ttt = np.arange(0, (N + 1) * dt, dt)
    ttt = ttt + 0.5 * dt - ttt.mean()
    if (len(ttt) != N + 1):
        ttt = ttt[:-1]

    profile_dense = profile_depth
    profile_ce_interp = profile_ce
    if (interp_factor != 1):
        n_pts_profile_dense = int(interp_factor * len(profile_depth))
        profile_dense = np.linspace(min(profile_depth), max(profile_depth), n_pts_profile_dense)
        profile_ce_interp = np.interp(profile_dense, profile_depth, profile_ce)
    length = profile_dense / rho
    dxmax = length[np.argmax(profile_ce_interp)]

    # calculate antenna position in ARZ reference frame
    # coordinate system is with respect to an origin which is located
    # at the position where the primary particle is injected in the medium. The reference frame
    # is z = along shower axis, and x,y are two arbitray directions perpendicular to z
    # and perpendicular among themselves of course.
    # For instance to place an observer at a distance R and angle theta w.r.t. shower axis in the x,z plane
    # it can be simply done by putting in the input file the numerical values:
    X = np.array([distance * np.sin(theta), 0., distance * np.cos(theta)])
    if (shift_for_xmax):
        X = np.array([distance * np.sin(theta), 0., distance * np.cos(theta) + dxmax])

    # calculate total charged track length
    xntot = np.sum(profile_ce_interp) * (length[1] - length[0])
    return ttt, profile_dense, profile_ce_interp, length, X, xntot


def _refine_profile(tt, profile_dense, profile_ce_interp, interp_factor2):
    """
    Upsample the charge-excess profile where the observer time is within +- 1 ns of the Cherenkov time.

    Shared by `get_vector_potential` and `get_vector_potential_numba`: a better precision of the
    numerical integration is only needed around the peak of the form factor.

    Parameters
    ----------
    tt: array of floats
        time relative to the observer time for each point of the profile
    profile_dense, profile_ce_interp: arrays of floats
        depth and charge excess of the profile
    interp_factor2: int
        interpolation factor

    Returns
    -------
    profile_dense2, profile_ce_interp2: arrays of floats
        the refined profile (or the input profile if it is not refined)
    refined: bool
        whether the profile was refined
    """
    if interp_factor2 == 1:
        return profile_dense, profile_ce_interp, False

    # we only need to interpolate between +- 1ns to achieve a better precision in the numerical integration
    # the following code finds the indices sourrounding the bins fulfilling these condition
    # please not that we often have two distinct intervals having -1 < tt < 1
    tmask = (tt < 1 * units.ns) & (tt > -1 * units.ns)
    gaps = (tmask[1:] ^ tmask[:-1])  # xor
    indices = np.arange(len(gaps))[gaps]  # the indices in between tt is within -+ 1ns
    if (len(indices) == 0):  # only interpolate if we have time within +- 1 ns of the observer time
        return profile_dense, profile_ce_interp, False

    # now we add the corner cases of having the tt array start or end with an entry fulfilling the condition
    if (len(indices) % 2 != 0):
        if ((tt[0] < 1 * units.ns) and (tt[0] > -1 * units.ns) and indices[0] != 0):
            indices = np.concatenate((np.zeros(1, dtype=indices.dtype), indices))
        else:
            if (indices[-1] != (len(tt) - 1)):
                indices = np.concatenate((indices, np.full(1, len(tt) - 1, dtype=indices.dtype)))
    # this rejects the cases where only the first or the last entry fulfills the -1 < tt < 1 condition
    if (len(indices) % 2 != 0):
        return profile_dense, profile_ce_interp, False

    dp = profile_dense[1] - profile_dense[0]
    if (len(indices) == 2):  # we have only one interval
        i_start = indices[0]
        i_stop = indices[1]
        profile_dense2 = np.arange(profile_dense[i_start], profile_dense[i_stop], dp / interp_factor2)
        profile_ce_interp2 = np.interp(profile_dense2, profile_dense[i_start:i_stop], profile_ce_interp[i_start:i_stop])
        profile_dense2 = np.concatenate((profile_dense[:i_start], profile_dense2, profile_dense[i_stop:]))
        profile_ce_interp2 = np.concatenate(
            (profile_ce_interp[:i_start], profile_ce_interp2, profile_ce_interp[i_stop:]))
    elif (len(indices) == 4):
        # we have two intervals, hence, we need to upsample two distinct intervals and put the full array back together.
        i_start = indices[0]
        i_stop = indices[1]
        profile_dense2 = np.arange(profile_dense[i_start], profile_dense[i_stop], dp / interp_factor2)
        profile_ce_interp2 = np.interp(profile_dense2, profile_dense[i_start:i_stop], profile_ce_interp[i_start:i_stop])

        i_start3 = indices[2]
        i_stop3 = indices[3]
        profile_dense3 = np.arange(profile_dense[i_start3], profile_dense[i_stop3], dp / interp_factor2)
        profile_ce_interp3 = np.interp(
            profile_dense3, profile_dense[i_start3:i_stop3], profile_ce_interp[i_start3:i_stop3])

        profile_dense2 = np.concatenate((
            profile_dense[:i_start], profile_dense2,
            profile_dense[i_stop:i_start3], profile_dense3,
            profile_dense[i_stop3:]))
        profile_ce_interp2 = np.concatenate((
            profile_ce_interp[:i_start],
            profile_ce_interp2,
            profile_ce_interp[i_stop:i_start3],
            profile_ce_interp3,
            profile_ce_interp[i_stop3:]))
    else:
        raise NotImplementedError("length of indices is not 2 nor 4")  # this should never happen

    return profile_dense2, profile_ce_interp2, True


def get_vector_potential(
    shower_energy, theta, N, dt, profile_depth, profile_ce,
    Af, freq_pos, freq_neg, exp_pos, exp_neg, t0_pos, t0_neg,
    shower_type="HAD", n_index=1.78, distance=1 * units.m,
    interp_factor=1., interp_factor2=100., shift_for_xmax=False,
    em_factor=1.):
    """
    fast interpolation of time-domain calculation of vector potential of the
    Askaryan pulse from a charge-excess profile

    Note that the returned array has N+1 samples so that the derivative (the efield) will have N samples.

    The numerical integration was replaces by a sum using the trapezoid rule using vectorized numpy operations

    Parameters
    ----------
    shower_energy: float
        the energy of the shower
    theta: float
        viewing angle, i.e., the angle between shower axis and launch angle of the signal (the ray path)
    N: int
        number of samples in the time domain
    dt: float
        size of one time bin in units of time
    profile_depth: array of floats
        shower depth values of the charge excess profile
    profile_ce: array of floats
        charge-excess values of the charge excess profile
    shower_type: string (default "HAD")
        type of shower, either "HAD" (hadronic) or "EM" (electromagnetic)
    n_index: float (default 1.78)
        index of refraction where the shower development takes place
    distance: float (default 1km)
        observation distance, the signal amplitude will be scaled according to 1/R
    interp_factor: int (default 1)
        interpolation factor of charge-excess profile. Results in a more precise numerical integration which might be beneficial
        for small vertex distances but also slows down the calculation proportional to the interpolation factor.
        if None, the interpolation factor will be calculated from the distance
    interp_factor2: int (default 100)
        interpolation just around the peak of the form factor
    shift_for_xmax: bool (default False)
        if True the observer position is placed relative to the position of the shower maximum, if False it is placed
        with respect to (0,0,0) which is the start of the charge-excess profile. The shower maximum is determined
        as the position of the maximum of the charge excess profile
    Af: float
        ARZ model parameter
    freq_pos: float
        ARZ model parameter
    freq_neg: float
        ARZ model parameter
    exp_pos: float
        ARZ model parameter
    exp_neg: float
        ARZ model parameter
    t0_pos: float
        ARZ model parameter
    t0_neg: float
        ARZ model parameter
    em_factor: float
        Energy fraction of the electromagnetic component of the shower. Used only for hadronic showers.
    """
    if shower_type != "HAD":
        em_factor = 1.
    ttt, profile_dense, profile_ce_interp, length, X, xntot = _prepare_vector_potential(
        N, dt, theta, profile_depth, profile_ce, n_index, distance, interp_factor, shift_for_xmax)
    N = len(ttt)

    xn = n_index
    cher = np.arccos(1. / n_index)
    beta = 1.

    def get_dist_shower(X, z):
        """
        Distance from position in shower depth z' to each antenna.
        Denominator in Eq. (22) PRD paper

        Parameters
        ----------
        X: 3dim np. array
            position of antenna in ARZ reference frame
        z: shower depth
        """
        return (X[0] ** 2 + X[1] ** 2 + (X[2] - z) ** 2) ** 0.5

    factor = -xmu / (4. * np.pi)
    fc = 4. * np.pi / (xmu * np.sin(cher))

    vp = np.zeros((N, 3))
    for it, t in enumerate(ttt):
        tobs = t + (get_dist_shower(X, 0) / c * xn)
        z = length

        R = get_dist_shower(X, z)
        arg = z - (beta * c * tobs - xn * R)

        # Note that Acher peaks at tt=0 which corresponds to the observer time.
        # The shift from tobs to tt=0 is done when defining argument
        tt = (-arg / (c * beta))  # Parameterisation of A_Cherenkov with t in ns
        mask = (tt < 20. * units.ns) & (tt > - 20. * units.ns)
        if(np.sum(mask) == 0):  #
            vp[it] = 0
            continue

        profile_dense2, profile_ce_interp2, refined = _refine_profile(
            tt, profile_dense, profile_ce_interp, interp_factor2)
        if refined:
            # recalculate parameters for interpolated values
            z = profile_dense2 / rho
            R = get_dist_shower(X, z)
            arg = z - (beta * c * tobs - xn * R)
            tt = (-arg / (c * beta))
            mask = (tt < 20. * units.ns) & (tt > - 20. * units.ns)

        F_p = np.zeros_like(tt)
        # Cut fit above +/-5 ns

        u_x = X[0] / R
        u_y = X[1] / R
        u_z = (X[2] - z) / R
        beta_z = 1.
        vperp_x = u_x * u_z * beta_z
        vperp_y = u_y * u_z * beta_z
        vperp_z = -(u_x * u_x + u_y * u_y) * beta_z
        v = np.zeros((3, len(vperp_x)))
        v[0] = vperp_x
        v[1] = vperp_y
        v[2] = vperp_z
        """
        Function F_p Eq.(15) PRD paper.
        """
        # Factor accompanying the F_p in Eq.(15) in PRD paper
        beta = 1.
        if(np.sum(mask)):
            # Choose Acher between purely electromagnetic, purely hadronic or mixed shower
            # Eq.(16) PRD paper.
            E_TeV = shower_energy / units.TeV
            Acher = np.zeros_like(tt)
            if(shower_type == "HAD") or (shower_type == "EM"):
                mask2 = (tt > 0) & mask
                if(np.sum(mask2)):
                    Acher[mask2] = Af * E_TeV * (np.exp(-np.abs(tt[mask2]) / t0_pos) +
                                                 (1. + freq_pos * np.abs(tt[mask2])) ** exp_pos)
                mask2 = (tt <= 0) & mask
                if(np.sum(mask2)):
                    Acher[mask2] = Af * E_TeV * (np.exp(-np.abs(tt[mask2]) / t0_neg) +
                                                 (1. + freq_neg * np.abs(tt[mask2])) ** exp_neg)
            elif(shower_type == "TAU"):
                raise NotImplementedError("Tau showers are not yet implemented")
            else:
                raise NotImplementedError("showers of type {} are not implemented. Use 'HAD', 'EM'".format(shower_type))
            # Obtain "shape" of Lambda-function from vp at Cherenkov angle
            # xntot = LQ_tot in PRD paper
            F_p[mask] = Acher[mask] * fc / xntot * em_factor
        F_p[~mask] = 0

        vp[it] = np.trapezoid(-v * profile_ce_interp2 * F_p / R, z)

    vp *= factor

    return vp


def _integrate_vector_potential(X, z, profile_ce, tobs, xn, amplitude, t0_pos, freq_pos, exp_pos,
                                t0_neg, freq_neg, exp_neg, norm):
    """
    Integrand of `get_vector_potential` for one observer time, integrated with the trapezoid rule.

    Calculates ``np.trapezoid(-v * profile_ce * F_p / R, z)`` of `get_vector_potential` in a single
    loop over the shower depth without temporary arrays (meant to be compiled with numba).

    Parameters
    ----------
    X: array of floats (3)
        observer position in the ARZ reference frame
    z: array of floats
        positions along the shower axis
    profile_ce: array of floats
        charge excess at ``z``
    tobs: float
        observer time
    xn: float
        index of refraction
    amplitude: float
        ``Af`` times the shower energy in TeV
    t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg: float
        ARZ model parameters
    norm: float
        normalisation of the form factor ``F_p``

    Returns
    -------
    vp: array of floats (3)
        the (not yet normalised) vector potential at ``tobs``
    """
    vp = np.zeros(3)
    f_prev = np.zeros(3)
    f_cur = np.zeros(3)
    for i in range(len(z)):
        R = (X[0] ** 2 + X[1] ** 2 + (X[2] - z[i]) ** 2) ** 0.5
        tt = -(z[i] - (c * tobs - xn * R)) / c
        F_p = 0.
        if tt < 20. * units.ns and tt > -20. * units.ns:
            att = np.abs(tt)
            if tt > 0:
                F_p = amplitude * (np.exp(-att / t0_pos) + (1. + freq_pos * att) ** exp_pos) * norm
            else:
                F_p = amplitude * (np.exp(-att / t0_neg) + (1. + freq_neg * att) ** exp_neg) * norm

        u_x = X[0] / R
        u_y = X[1] / R
        u_z = (X[2] - z[i]) / R
        weight = -profile_ce[i] * F_p / R
        f_cur[0] = u_x * u_z * weight
        f_cur[1] = u_y * u_z * weight
        f_cur[2] = -(u_x * u_x + u_y * u_y) * weight
        if i > 0:
            dz = z[i] - z[i - 1]
            for k in range(3):
                vp[k] += 0.5 * dz * (f_prev[k] + f_cur[k])
        for k in range(3):
            f_prev[k] = f_cur[k]
    return vp


def _vector_potential_times(first, step, ttt, t_offset, tt_base_min, tt_base_max, length, R, X, xn,
                            profile_dense, profile_ce_interp, interp_factor2, amplitude,
                            t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg, norm, vp):
    """
    Vector potential (not yet multiplied by the prefactor) for the observer times ``first``, ``first + step``, ...
    of ``ttt``, written into the rows of ``vp``. The loop over the observer times of `_get_vector_potential_loops`;
    see there for the parameters.
    """
    beta = 1.
    n_z = len(length)
    tt = np.empty(n_z)
    for it in range(first, len(ttt), step):
        tobs = ttt[it] + t_offset
        if tobs + tt_base_min > 21. * units.ns or tobs + tt_base_max < -21. * units.ns:
            continue

        any_in_window = False
        for i in range(n_z):
            tt[i] = -(length[i] - (beta * c * tobs - xn * R[i])) / (c * beta)
            if tt[i] < 20. * units.ns and tt[i] > -20. * units.ns:
                any_in_window = True
        if not any_in_window:
            continue

        profile_dense2, profile_ce_interp2, refined = _refine_profile_numba(
            tt, profile_dense, profile_ce_interp, interp_factor2)
        z = length
        if refined:
            z = profile_dense2 / rho

        vp[it] = _integrate_vector_potential_numba(
            X, z, profile_ce_interp2, tobs, xn, amplitude,
            t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg, norm)


def _vector_potential_times_threads(n_threads, ttt, t_offset, tt_base_min, tt_base_max, length, R, X, xn,
                                    profile_dense, profile_ce_interp, interp_factor2, amplitude,
                                    t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg, norm, vp):
    """
    `_vector_potential_times` on ``n_threads`` threads (meant to be compiled with numba's ``parallel=True``).

    Thread k computes the observer times k, k + n_threads, ...: the expensive times around the Cherenkov
    time are adjacent, so a split into contiguous blocks would leave most of the work to one thread.
    """
    for k in prange(n_threads):
        _vector_potential_times_numba(
            k, n_threads, ttt, t_offset, tt_base_min, tt_base_max, length, R, X, xn,
            profile_dense, profile_ce_interp, interp_factor2, amplitude,
            t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg, norm, vp)


def _get_vector_potential_loops(
        shower_energy, theta, N, dt, profile_depth, profile_ce,
        Af, freq_pos, freq_neg, exp_pos, exp_neg, t0_pos, t0_neg,
        shower_type="HAD", n_index=1.78, distance=1 * units.m,
        interp_factor=1., interp_factor2=100., shift_for_xmax=False,
        em_factor=1., n_threads=1):
    """
    Same as `get_vector_potential`, but written with explicit loops for numba (`get_vector_potential_numba`).

    Uses the same time grid, profile refinement (``_prepare_vector_potential``, ``_refine_profile``) and
    trapezoid integration as `get_vector_potential`; the results agree up to floating point rounding.
    It avoids temporary arrays and skips observer times for which no part of the shower can contribute
    (the vector potential is zero there). It is only fast if compiled with numba, use `get_vector_potential`
    without numba. See `get_vector_potential` for the parameters, except:

    Parameters
    ----------
    n_threads: int (default 1)
        number of threads over which the observer times are distributed (numba's ``prange``). Each time is
        computed independently with the same operations, so the result does not depend on the number of threads.
    """
    if shower_type != "HAD":
        em_factor = 1.
    if shower_type == "TAU":
        raise NotImplementedError("Tau showers are not yet implemented")
    if shower_type != "HAD" and shower_type != "EM":
        # same message as in get_vector_potential and ARZ.get_time_trace (str.format is not supported by numba)
        raise NotImplementedError("showers of type " + shower_type + " are not implemented. Use 'HAD', 'EM'")

    ttt, profile_dense, profile_ce_interp, length, X, xntot = _prepare_vector_potential_numba(
        N, dt, theta, profile_depth, profile_ce, n_index, distance, interp_factor, shift_for_xmax)
    N = len(ttt)
    xn = n_index
    factor = -xmu / (4. * np.pi)
    fc = 4. * np.pi / (xmu * np.sin(np.arccos(1. / n_index)))
    amplitude = Af * shower_energy / units.TeV
    norm = fc / xntot * em_factor

    # The distance to the observer does not depend on time. tt (see get_vector_potential) only differs by
    # the observer time tobs, i.e., tt = tobs + tt_base. Observer times for which tt is outside of
    # +- 20 ns (plus a margin of 1 ns against rounding) for the full shower are skipped: the vector
    # potential is zero there.
    n_z = len(length)
    R = np.empty(n_z)
    for i in range(n_z):
        R[i] = (X[0] ** 2 + X[1] ** 2 + (X[2] - length[i]) ** 2) ** 0.5
    tt_base_min = np.min(-(length + xn * R) / c)
    tt_base_max = np.max(-(length + xn * R) / c)
    t_offset = (X[0] ** 2 + X[1] ** 2 + X[2] ** 2) ** 0.5 / c * xn

    vp = np.zeros((N, 3))
    args = (ttt, t_offset, tt_base_min, tt_base_max, length, R, X, xn, profile_dense, profile_ce_interp,
            interp_factor2, amplitude, t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg, norm, vp)
    if n_threads > 1:
        _vector_potential_times_threads_numba(n_threads, *args)
    else:
        _vector_potential_times_numba(0, 1, *args)

    vp *= factor

    return vp


def _get_number_of_threads():
    """
    Number of threads for the numba implementation of the vector potential: environment variable
    ``NURADIOMC_ARZ_THREADS``, default 1 (clusters usually run one simulation per core).
    """
    value = os.environ.get("NURADIOMC_ARZ_THREADS", "1")
    try:
        n_threads = int(value)
    except ValueError:
        raise ValueError(f"NURADIOMC_ARZ_THREADS has to be a positive integer, got '{value}'")
    if n_threads < 1:
        raise ValueError(f"NURADIOMC_ARZ_THREADS has to be a positive integer, got '{value}'")
    return n_threads


if numba_available:
    # error_model='numpy': a division by zero gives inf/nan as in numpy (and the vectorised implementation)
    # instead of raising a ZeroDivisionError, e.g. for an observer exactly on the shower axis
    _prepare_vector_potential_numba = jit(_prepare_vector_potential, nopython=True, cache=True, error_model='numpy')
    _refine_profile_numba = jit(_refine_profile, nopython=True, cache=True, error_model='numpy')
    _integrate_vector_potential_numba = jit(_integrate_vector_potential, nopython=True, cache=True, error_model='numpy')
    _vector_potential_times_numba = jit(_vector_potential_times, nopython=True, cache=True, error_model='numpy')
    # parallel=True only for the loop over the threads: numba's parallel transformations (e.g. of array
    # expressions and reductions) would change the order of operations, and with it the rounding
    _vector_potential_times_threads_numba = jit(
        _vector_potential_times_threads, nopython=True, cache=True, error_model='numpy', parallel=True)
    get_vector_potential_numba = jit(_get_vector_potential_loops, nopython=True, cache=True, error_model='numpy')
else:
    # Without numba, get_vector_potential is used (get_vector_potential_numba is not defined). These aliases only
    # allow running _get_vector_potential_loops as python (slow), e.g. to measure its test coverage, which
    # coverage.py cannot do for compiled code (NuRadioMC/test/SignalGen/T02compare_ARZ_numba_python.py).
    _prepare_vector_potential_numba = _prepare_vector_potential
    _refine_profile_numba = _refine_profile
    _integrate_vector_potential_numba = _integrate_vector_potential
    _vector_potential_times_numba = _vector_potential_times
    _vector_potential_times_threads_numba = _vector_potential_times_threads


def thetaprime_to_theta(thetaprime, xmax, R_prime):
    """
    converts a viewing angle relative to the shower maximum to a viewing angle relative to the start of the shower.

    Parameters
    ----------
    thetaprime: float
        Angle formed between the shower axis and the shower maximum-observer line
    xmax: float
        The shower maximum depth in amount of matter traversed
    R_prime: float
        The distance between shower maximum and observer
    """
    L = xmax / rho
    b = R_prime * np.sin(thetaprime)
    a = R_prime * np.cos(thetaprime) + L
    return np.arctan2(b, a)


def theta_to_thetaprime(theta, xmax, R):
    """
    converts a viewing angle relative to the start of the shower to a viewing angle relative to the shower maximum

    Parameters
    ----------
    theta: float
        The angle between the shower axis and the vertex-observer line
    xmax: float
        The shower maximum depth in amount of matter traversed
    R: float
        The distance between shower vertex and observer
    """
    L = xmax / rho
    b = R * np.sin(theta)
    a = R * np.cos(theta) - L
    return np.arctan2(b, a)


class ARZ(metaclass=Singleton):

    def __init__(self, seed=1234, interp_factor=1, interp_factor2=100, library=None,
                 arz_version='ARZ2020', use_numba=True):
        self._random_generator = np.random.RandomState(seed)
        self._interp_factor = interp_factor
        self._interp_factor2 = interp_factor2
        self._random_numbers = {}
        self._version = (1, 2)

        if library is None:
            library = os.path.join(os.path.dirname(__file__), "shower_library/library_v{:d}.{:d}.pkl".format(*self._version))
            self.__check_and_get_library()

        if not os.path.exists(library):
            logger.error("user specified shower library {} not found.".format(library))
            raise FileNotFoundError("user specified shower library {} not found.".format(library))

        self.__set_model_parameters(arz_version)

        self._library = io_utilities.read_pickle(library)
        self._use_numba = use_numba
        if use_numba & (not numba_available):
            logger.warning('Numba implementation was requested, but Numba is unavailable (not installed or NUMBA_DISABLE_JIT is set). '
                           'Using Python implementation instead.')
            self._use_numba = False

        logger.status(
            f"\n\tSetting seed to {seed}"
            f"\n\tLoading shower library from: {library}"
            f"\n\tUsing {['Python', 'Numba'][self._use_numba]} implementation to calculate ARZ vector potentials"
            )

    def __check_and_get_library(self):
        """
        checks if shower library exists and is up to date by comparing the sha1sum. If the library does not exist
        or changes on the server, a new library will be downloaded.
        """
        path = os.path.join(os.path.dirname(__file__), "shower_library/library_v{:d}.{:d}.pkl".format(*self._version))

        download_file = False
        if(not os.path.exists(path)):
            logger.warning("shower library version {} does not exist on the local file system yet. It will be downloaded to {}".format(self._version, path))
            download_file = True

        if(os.path.exists(path)):
            BUF_SIZE = 65536 * 2 ** 4  # lets read stuff in 64kb chunks!
            import hashlib
            import json
            sha1 = hashlib.sha1()
            with open(path, 'rb') as f:
                while True:
                    data = f.read(BUF_SIZE)
                    if not data:
                        break
                    sha1.update(data)

            shower_directory = os.path.join(os.path.dirname(__file__), "shower_library/")
            with open(os.path.join(shower_directory, 'shower_lib_hash.json'), 'r') as fin:
                lib_hashs = json.load(fin)
                if("{:d}.{:d}".format(*self._version) in lib_hashs.keys()):
                    if(sha1.hexdigest() != lib_hashs["{:d}.{:d}".format(*self._version)]):
                        logger.warning("shower library {} has changed on the server. downloading newest version...".format(self._version))
                        os.remove(path)
                        download_file = True
                else:
                    logger.warning("no hash sum of {} available, skipping up-to-date check".format(os.path.basename(path)))

        if not download_file:
            return True
        else:
            from NuRadioReco.utilities.dataservers import download_from_dataserver

            remote_path = 'shower_library/library_v{:d}.{:d}.pkl'.format(*self._version)
            download_from_dataserver(remote_path, path)

    def __set_model_parameters(self, arz_version='ARZ2020'):
        """
        Sets the parameters for the form factor
        """
        if (arz_version == 'ARZ2019'):
            # Refit of ZHAireS results => factor 0.88 in Af_e
            self._Af_e = -4.5e-14 * 0.88 * units.V * units.s
            self._t0_e_pos = 0.057 * units.ns
            self._freq_e_pos = 2.87 / units.ns
            self._exp_e_pos = -3.00
            self._t0_e_neg = 0.030 * units.ns
            self._freq_e_neg = 3.05 / units.ns
            self._exp_e_neg = -3.50

            self._Af_p = -3.2e-14 * units.V * units.s
            self._t0_p_pos = 0.065 * units.ns
            self._freq_p_pos = 3.00 / units.ns
            self._exp_p_pos = -2.65
            self._t0_p_neg = 0.043 * units.ns
            self._freq_p_neg = 2.92 / units.ns
            self._exp_p_neg = -3.21
            self._include_em_factor = False
        elif (arz_version == 'ARZ2020'):
            self._Af_e = -4.445e-14 * units.V * units.s
            self._t0_e_pos = 0.0348 * units.ns
            self._freq_e_pos = 2.298 / units.ns
            self._exp_e_pos = -3.588
            self._t0_e_neg = 0.0203 * units.ns
            self._freq_e_neg = 2.616 / units.ns
            self._exp_e_neg = -4.043

            self._Af_p = -4.071e-14 * units.V * units.s
            self._t0_p_pos = 0.0391 * units.ns
            self._freq_p_pos = 2.338 / units.ns
            self._exp_p_pos = -3.320
            self._t0_p_neg = 0.0234 * units.ns
            self._freq_p_neg = 2.686 / units.ns
            self._exp_p_neg = -3.687
            self._include_em_factor = True
        else:
            raise ValueError('ARZ version does not exist. Please choose ARZ2019 or ARZ2020.')

    def em_fraction(self, energy):
        """
        Returns the energy fraction carried by the electromagnetic component of
        a hadronic shower
        """

        if not self._include_em_factor:
            return 1

        epsilon = np.log10(energy / units.eV)
        f_epsilon = -21.98905 - 2.32492 * epsilon
        f_epsilon += 0.019650 * epsilon ** 2 + 13.76152 * np.sqrt(epsilon)

        return f_epsilon

    def set_seed(self, seed):
        """
        allow to set a new random seed
        """
        self._random_generator.seed(seed)

    def set_interpolation_factor(self, interp_factor):
        """
        set interpolation factor of charge-excess profiles
        """
        self._interp_factor = interp_factor

    def set_interpolation_factor2(self, interp_factor):
        """
        set interpolation factor around peak of form factor
        """
        self._interp_factor2 = interp_factor

    def get_shower_profile(self, shower_energy, shower_type, iN):
        """
        Gets a charge-excess profile

        Parameters
        ----------
        shower_energy: float
            the energy of the shower
        shower_type: string (default "HAD")
            type of shower, either "HAD" (hadronic) or "EM" (electromagnetic)
        iN: int
            specify shower number

        Returns
        -------
        depth, excess: two arrays of floats
            slant depths and charge profile amplitudes
        """

        energies = np.array([*self._library[shower_type]])
        iE = np.argmin(np.abs(energies - shower_energy))

        rescaling_factor = shower_energy / energies[iE]

        profiles = self._library[shower_type][energies[iE]]
        profile_depth = profiles['depth']
        profile_ce = profiles['charge_excess'][iN] * rescaling_factor

        return profile_depth, profile_ce


    def get_time_trace(self, shower_energy, theta, N, dt, shower_type, n_index, R, shift_for_xmax=False,
                       same_shower=False, iN=None, output_mode='trace', maximum_angle=20 * units.deg,
                       profile_depth=None, profile_ce=None):
        """
        calculates the electric-field Askaryan pulse from a charge-excess profile

        Parameters
        ----------
        shower_energy: float
            the energy of the shower
        theta: float
            viewing angle, i.e., the angle between shower axis and launch angle of the signal (the ray path)
        N: int
            number of samples in the time domain
        dt: float
            size of one time bin in units of time
        shower_type: string (default "HAD")
            type of shower, either "HAD" (hadronic) or "EM" (electromagnetic)
        n_index: float (default 1.78)
            index of refraction where the shower development takes place
        R: float (default 1km)
            observation distance, the signal amplitude will be scaled according to 1/R
        interp_factor: int (default 10)
            interpolation factor of charge-excess profile. Results in a more precise numerical integration which might be beneficial
            for small vertex distances but also slows down the calculation proportional to the interpolation factor.
        shift_for_xmax: bool (default False)
            if True the observer position is placed relative to the position of the shower maximum, if False it is placed
            with respect to (0,0,0) which is the start of the charge-excess profile. The shower maximum is determined
            as the position of the maximum of the charge excess profile
        same_shower: bool (default False)
            if False, for each request a new random shower realization is choosen.
            if True, the shower from the last request of the same shower type is used. This is needed to get the Askaryan
            signal for both ray tracing solutions from the same shower.
        iN: int or None (default None)
            specify shower number
        output_mode: string

            * 'trace' (default): return only the electric field trace
            * 'Xmax': return trace and position of xmax in units of length
            * 'full' return trace, depth and charge_excess profile

        maximum_angle: float
            Maximum angular difference allowed between the observer angle and the Cherenkov angle.
            If the difference is greater, the function returns an empty trace.

        profile_depth: (optional) array of floats
            shower depth values of the charge excess profile
            if provided, profile_ce must also be provided
            if provided, the function will not use the library to get the profile but use the provided profile
        profile_ce: (optional) array of floats
            charge-excess values of the charge excess profile

        Returns
        -------
        efield_trace: array of floats
            array of electric-field time trace in 'on-sky' coordinate system eR, eTheta, ePhi
        """
        if shower_type not in self._library.keys():
            raise KeyError("shower type {} not present in library. Available shower types are {}".format(shower_type, *self._library.keys()))

        # determine closes available energy in shower library
        if profile_depth is None:
            energies = np.array([*self._library[shower_type]])
            iE = np.argmin(np.abs(energies - shower_energy))
            rescaling_factor = shower_energy / energies[iE]
            logger.info(("shower energy of {:.3g}eV requested, closest available energy is {:.3g}eV. "
                        "The amplitude of the charge-excess profile will be rescaled accordingly by a factor of {:.2f}").format(
                        shower_energy / units.eV, energies[iE] / units.eV, rescaling_factor))

            profiles = self._library[shower_type][energies[iE]]
            N_profiles = len(profiles['charge_excess'])

            if(iN is None or np.isnan(iN)):
                if(same_shower):
                    if(shower_type in self._random_numbers):
                        iN = self._random_numbers[shower_type]
                        logger.info("using previously used shower {}/{}".format(iN, N_profiles))
                    else:
                        logger.warning("no previous random number for shower type {} exists. Generating a new random number.".format(shower_type))
                        iN = self._random_generator.randint(N_profiles)
                        self._random_numbers[shower_type] = iN
                        logger.info("picking profile {}/{} randomly".format(iN, N_profiles))
                else:
                    iN = self._random_generator.randint(N_profiles)
                    self._random_numbers[shower_type] = iN
                    logger.info("picking profile {}/{} randomly".format(iN, N_profiles))
            else:
                iN = int(iN)  # saveguard against iN being a float
                logger.info("using shower {}/{} as specified by user".format(iN, N_profiles))
                self._random_numbers[shower_type] = iN
            profile_depth = profiles['depth']
            profile_ce = profiles['charge_excess'][iN] * rescaling_factor
        else: # if profile_depth is provided, we don't need to use the library
            if profile_ce is None:
                raise ValueError("if profile_depth is provided, profile_ce must also be provided")
            logger.info("using provided charge-excess profile, shower_energy and iN will be ignored.")

        xmax = profile_depth[np.argmax(profile_ce)]

        # Due to the oscillatory nature of the ARZ integral, some numerical instabilities arise
        #  for angles near the axis and near 90 degrees. This creates some waveforms with large
        # spikes due to numerical errors, while the real electric field should be much smaller
        # than near the Cherenkov cone due to the loss of coherence. Since incoherent events
        # should not trigger, we return an empty trace for angular differences > 20 degrees.
        cherenkov_angle = np.arccos(1 / n_index)

        # we always need to generate a random shower realization. The second ray tracing solution might be closer
        # to the Cherenkov angle, but NuRadioMC will reuse the shower realization of the first ray tracing solution.
        if np.abs(theta - cherenkov_angle) > maximum_angle:
            logger.info(f"viewing angle {theta/units.deg:.1f}deg is more than {maximum_angle/units.deg:.1f}deg away from the Cherenkov cone. Returning zero trace.")
            trace_onsky = np.zeros((3, N))
        else:
            # get the appropriate model parameters
            if shower_type == "HAD":
                model_parameters = dict(
                    Af = self._Af_p,
                    t0_pos = self._t0_p_pos,
                    freq_pos = self._freq_p_pos,
                    exp_pos = self._exp_p_pos,
                    t0_neg = self._t0_p_neg,
                    freq_neg = self._freq_p_neg,
                    exp_neg = self._exp_p_neg
                )
                em_factor = self.em_fraction(shower_energy)
            elif shower_type == "EM":
                model_parameters = dict(
                    Af = self._Af_e,
                    t0_pos = self._t0_e_pos,
                    freq_pos = self._freq_e_pos,
                    exp_pos = self._exp_e_pos,
                    t0_neg = self._t0_e_neg,
                    freq_neg = self._freq_e_neg,
                    exp_neg = self._exp_e_neg
                )
                em_factor = 1.
            elif(shower_type == "TAU"):
                logger.error("Tau showers are not yet implemented")
                raise NotImplementedError("Tau showers are not yet implemented")
            else:
                msg = "showers of type {} are not implemented. Use 'HAD', 'EM'".format(shower_type)
                logger.error(msg)
                raise NotImplementedError(msg)
            if self._use_numba:
                vp = get_vector_potential_numba(
                    shower_energy, theta, N, dt, profile_depth, profile_ce,
                    shower_type=shower_type, n_index=n_index, distance=R,
                    interp_factor=self._interp_factor, interp_factor2=self._interp_factor2,
                    shift_for_xmax=shift_for_xmax, **model_parameters, em_factor=em_factor,
                    n_threads=_get_number_of_threads()
                )
            else:
                vp = get_vector_potential(
                    shower_energy, theta, N, dt, profile_depth, profile_ce,
                    shower_type=shower_type, n_index=n_index, distance=R,
                    interp_factor=self._interp_factor, interp_factor2=self._interp_factor2,
                    shift_for_xmax=shift_for_xmax, **model_parameters, em_factor=em_factor
                )
            trace = -np.diff(vp, axis=0) / dt

            # use viewing angle relative to shower maximum for rotation into spherical coordinate system (that reduced eR component)
            if shift_for_xmax:  # if we shifted the observerposition already to be relative to Xmax, we don't need to do that here.
                thetaprime = theta
            else:
                thetaprime = theta_to_thetaprime(theta, xmax, R)
            cs = cstrafo.cstrafo(zenith=thetaprime, azimuth=0)
            trace_onsky = cs.transform_from_ground_to_onsky(trace.T)

        if(output_mode == 'full'):
            return trace_onsky, profile_depth, profile_ce
        elif(output_mode == 'Xmax'):
            xmax = profile_depth[np.argmax(profile_ce)]
            Lmax = xmax / rho
            return trace_onsky, Lmax
        return trace_onsky

    def get_last_shower_profile_id(self):
        """
        returns dict
            the index of the randomly selected shower profile per shower type
            key is the shower type (string)
            value is the index (int)
        """
        return self._random_numbers

    def get_vector_potential_fast(self, shower_energy, theta, N, dt, profile_depth, profile_ce,
                                  shower_type="HAD", n_index=1.78, distance=1 * units.m,
                                  interp_factor=1., interp_factor2=100., shift_for_xmax=False):
        """
        --- This function is deprecated and has been replaced by the module level ARZ.get_vector_potential() ---

        fast interpolation of time-domain calculation of vector potential of the
        Askaryan pulse from a charge-excess profile

        Note that the returned array has N+1 samples so that the derivative (the efield) will have N samples.

        The numerical integration was replaces by a sum using the trapeoiz rule using vectorized numpy operations

        Parameters
        ----------
        shower_energy: float
            the energy of the shower
        theta: float
            viewing angle, i.e., the angle between shower axis and launch angle of the signal (the ray path)
        N: int
            number of samples in the time domain
        dt: float
            size of one time bin in units of time
        profile_depth: array of floats
            shower depth values of the charge excess profile
        profile_ce: array of floats
            charge-excess values of the charge excess profile
        shower_type: string (default "HAD")
            type of shower, either "HAD" (hadronic) or "EM" (electromagnetic)
        n_index: float (default 1.78)
            index of refraction where the shower development takes place
        distance: float (default 1km)
            observation distance, the signal amplitude will be scaled according to 1/R
        interp_factor: int (default 1)
            interpolation factor of charge-excess profile. Results in a more precise numerical integration which might be beneficial
            for small vertex distances but also slows down the calculation proportional to the interpolation factor.
            if None, the interpolation factor will be calculated from the distance
        interp_factor2: int (default 100)
            interpolation just around the peak of the form factor
        shift_for_xmax: bool (default False)
            if True the observer position is placed relative to the position of the shower maximum, if False it is placed
            with respect to (0,0,0) which is the start of the charge-excess profile. The shower maximum is determined
            as the position of the maximum of the charge excess profile
        """
        logger.warning("This function has been deprecated - please use the module level ARZ.get_vector_potential_numba or ARZ.get_vector_potential instead")
        ttt = np.arange(0, (N + 1) * dt, dt)
        ttt = ttt + 0.5 * dt - ttt.mean()
        if(len(ttt) != N + 1):
            ttt = ttt[:-1]
        N = len(ttt)

        xn = n_index
        cher = np.arccos(1. / n_index)
        beta = 1.

        profile_dense = profile_depth
        profile_ce_interp = profile_ce
        if(interp_factor != 1):
            profile_dense = np.linspace(min(profile_depth), max(profile_depth), interp_factor * len(profile_depth))
            profile_ce_interp = np.interp(profile_dense, profile_depth, profile_ce)
        length = profile_dense / rho
        dxmax = length[np.argmax(profile_ce_interp)]
    #     theta2 = np.arctan(R * np.sin(theta)/(R * np.cos(theta) - dxmax))
    #     logger.warning("theta changes from {:.2f} to {:.2f}".format(theta/units.deg, theta2/units.deg))

        # calculate antenna position in ARZ reference frame
        # coordinate system is with respect to an origin which is located
        # at the position where the primary particle is injected in the medium. The reference frame
        # is z = along shower axis, and x,y are two arbitray directions perpendicular to z
        # and perpendicular among themselves of course.
        # For instance to place an observer at a distance R and angle theta w.r.t. shower axis in the x,z plane
        # it can be simply done by putting in the input file the numerical values:
        X = np.array([distance * np.sin(theta), 0., distance * np.cos(theta)])
        if(shift_for_xmax):
            logger.info("shower maximum at z = {:.1f}m, shifting observer position accordingly.".format(dxmax / units.m))
            X = np.array([distance * np.sin(theta), 0., distance * np.cos(theta) + dxmax])
        logger.info("setting observer position to {}".format(X))

        def get_dist_shower(X, z):
            """
            Distance from position in shower depth z' to each antenna.
            Denominator in Eq. (22) PRD paper

            Parameters
            ----------
            X: 3dim np. array
                position of antenna in ARZ reference frame
            z: shower depth
            """
            return (X[0] ** 2 + X[1] ** 2 + (X[2] - z) ** 2) ** 0.5

        # calculate total charged track length
        xntot = np.sum(profile_ce_interp) * (length[1] - length[0])
        factor = -xmu / (4. * np.pi)
        fc = 4. * np.pi / (xmu * np.sin(cher))

        vp = np.zeros((N, 3))
        for it, t in enumerate(ttt):
            tobs = t + (get_dist_shower(X, 0) / c * xn)
            z = length

            R = get_dist_shower(X, z)
            arg = z - (beta * c * tobs - xn * R)

            # Note that Acher peaks at tt=0 which corresponds to the observer time.
            # The shift from tobs to tt=0 is done when defining argument
            tt = (-arg / (c * beta))  # Parameterisation of A_Cherenkov with t in ns

            mask = abs(tt) < 20. * units.ns
            if(np.sum(mask) == 0):  #
                vp[it] = 0
                continue

            profile_dense2 = profile_dense
            profile_ce_interp2 = profile_ce_interp
            abc = False
            if(interp_factor2 != 1):
                # we only need to interpolate between +- 1ns to achieve a better precision in the numerical integration
                # the following code finds the indices sourrounding the bins fulfilling these condition
                # please not that we often have two distinct intervals having -1 < tt < 1
                tmask = (tt < 1 * units.ns) & (tt > -1 * units.ns)
                gaps = (tmask[1:] ^ tmask[:-1])  # xor
                indices = np.arange(len(gaps))[gaps]  # the indices in between tt is within -+ 1ns
                if(len(indices) != 0):  # only interpolate if we have time within +- 1 ns of the observer time
                    # now we add the corner cases of having the tt array start or end with an entry fulfilling the condition
                    if(len(indices) % 2 != 0):
                        if((tt[0] < 1 * units.ns) and (tt[0] > -1 * units.ns) and indices[0] != 0):
                            indices = np.append(0, indices)
                        else:
                            if(indices[-1] != (len(tt) - 1)):
                                indices = np.append(indices, len(tt) - 1)
                    if(len(indices) % 2 == 0):  # this rejects the cases where only the first or the last entry fulfills the -1 < tt < 1 condition
                        dt = tt[1] - tt[0]

                        dp = profile_dense2[1] - profile_dense2[0]
                        if(len(indices) == 2):  # we have only one interval
                            i_start = indices[0]
                            i_stop = indices[1]
                            profile_dense2 = np.arange(profile_dense[i_start], profile_dense[i_stop], dp / interp_factor2)
                            profile_ce_interp2 = np.interp(profile_dense2, profile_dense[i_start:i_stop], profile_ce_interp[i_start:i_stop])
                            profile_dense2 = np.append(np.append(profile_dense[:i_start], profile_dense2), profile_dense[i_stop:])
                            profile_ce_interp2 = np.append(np.append(profile_ce_interp[:i_start], profile_ce_interp2), profile_ce_interp[i_stop:])
                        elif(len(indices) == 4):  # we have two intervals, hence, we need to upsample two distinct intervals and put the full array back together.
                            i_start = indices[0]
                            i_stop = indices[1]
                            profile_dense2 = np.arange(profile_dense[i_start], profile_dense[i_stop], dp / interp_factor2)
                            profile_ce_interp2 = np.interp(profile_dense2, profile_dense[i_start:i_stop], profile_ce_interp[i_start:i_stop])

                            i_start3 = indices[2]
                            i_stop3 = indices[3]
                            profile_dense3 = np.arange(profile_dense[i_start3], profile_dense[i_stop3], dp / interp_factor2)
                            profile_ce_interp3 = np.interp(profile_dense3, profile_dense[i_start3:i_stop3], profile_ce_interp[i_start3:i_stop3])

                            profile_dense2 = np.append(np.append(np.append(np.append(
                                                            profile_dense[:i_start], profile_dense2),
                                                               profile_dense[i_stop:i_start3]),
                                                                  profile_dense3),
                                                                       profile_dense[i_stop3:])
                            profile_ce_interp2 = np.append(np.append(np.append(np.append(
                                                    profile_ce_interp[:i_start],
                                                    profile_ce_interp2),
                                                    profile_ce_interp[i_stop:i_start3]),
                                                    profile_ce_interp3),
                                                    profile_ce_interp[i_stop3:])

                        else:
                            raise NotImplementedError("length of indices is not 2 nor 4")  # this should never happen
                        if 0:
                            abc = True
                            i_stop = len(profile_dense) - 1
                            from matplotlib import pyplot as plt
                            fig, ax = plt.subplots(1, 1)
                            ax.plot(tt, color='0.5')
                            ax.plot(np.arange(len(tmask))[tmask], tt[tmask], 'o')
                            ax.plot(indices, np.ones_like(indices), 'd')
            #                 ax.plot(np.arange(len(tmask))[gaps], tt[gaps], 'd')
                            plt.show()

                        # recalculate parameters for interpolated values
                        z = profile_dense2 / rho
                        R = get_dist_shower(X, z)
                        arg = z - (beta * c * tobs - xn * R)
                        tt = (-arg / (c * beta))
                        mask = abs(tt) < 20. * units.ns
                        tmask = (tt < 1 * units.ns) & (tt > -1 * units.ns)

            F_p = np.zeros_like(tt)
            # Cut fit above +/-5 ns

            u_x = X[0] / R
            u_y = X[1] / R
            u_z = (X[2] - z) / R
            beta_z = 1.
            vperp_x = u_x * u_z * beta_z
            vperp_y = u_y * u_z * beta_z
            vperp_z = -(u_x * u_x + u_y * u_y) * beta_z
            v = np.array([vperp_x, vperp_y, vperp_z])
            """
            Function F_p Eq.(15) PRD paper.
            """
            # Factor accompanying the F_p in Eq.(15) in PRD paper
            beta = 1.
            if(np.sum(mask)):
                # Choose Acher between purely electromagnetic, purely hadronic or mixed shower
                # Eq.(16) PRD paper.
                E_TeV = shower_energy / units.TeV
                Acher = np.zeros_like(tt)
                if(shower_type == "HAD"):
                    mask2 = tt > 0 & mask
                    if(np.sum(mask2)):
                        Acher[mask2] = self._Af_p * E_TeV * (np.exp(-np.abs(tt[mask2]) / self._t0_p_pos) +
                                              (1. + self._freq_p_pos * np.abs(tt[mask2])) ** self._exp_p_pos)  # hadronic
                    mask2 = tt <= 0 & mask
                    if(np.sum(mask2)):
                        Acher[mask2] = self._Af_p * E_TeV * (np.exp(-np.abs(tt[mask2]) / self._t0_p_neg) +
                                              (1. + self._freq_p_neg * np.abs(tt[mask2])) ** self._exp_p_neg)  # hadronic
                    Acher *= self.em_fraction(shower_energy)
                elif(shower_type == "EM"):
                    mask2 = tt > 0 & mask
                    if(np.sum(mask2)):
                        Acher[mask2] = self._Af_e * E_TeV * (np.exp(-np.abs(tt[mask2]) / self._t0_e_pos) +
                                              (1. + self._freq_e_pos * np.abs(tt[mask2])) ** self._exp_e_pos)  # electromagnetic
                    mask2 = tt <= 0 & mask
                    if(np.sum(mask2)):
                        Acher[mask2] = self._Af_e * E_TeV * (np.exp(-np.abs(tt[mask2]) / self._t0_e_neg) +
                                              (1. + self._freq_e_neg * np.abs(tt[mask2])) ** self._exp_e_neg)  # electromagnetic
                elif(shower_type == "TAU"):
                    logger.error("Tau showers are not yet implemented")
                    raise NotImplementedError("Tau showers are not yet implemented")
                else:
                    msg = "showers of type {} are not implemented. Use 'HAD', 'EM' or 'TAU'".format(shower_type)
                    logger.error(msg)
                    raise NotImplementedError(msg)
                # Obtain "shape" of Lambda-function from vp at Cherenkov angle
                # xntot = LQ_tot in PRD paper
                F_p[mask] = Acher[mask] * fc / xntot
    #         F_p[~mask] = 1.e-30 * fc / xntot
            F_p[~mask] = 0

            vp[it] = np.trapezoid(-v * profile_ce_interp2 * F_p / R, z)
            if  0:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 1)
                inte = -v * profile_ce_interp2 * F_p / R
                ax.plot(tt, inte[0], '-')
                ax.plot(tt, inte[1], '-')
                ax.plot(tt, inte[2], '-')
                ax.plot(tt[tmask], inte[0][tmask], 'o')
                ax.plot(tt[tmask], inte[1][tmask], 'o')
                ax.plot(tt[tmask], inte[2][tmask], 'o')
                ax.set_title("{}".format(vp[it]))
                plt.show()

        vp *= factor
        if 0:
            import matplotlib.pyplot as plt
            fig, (ax, ax2) = plt.subplots(1, 2)
            ax.plot(vp)
            print(vp.shape)
            t0 = -np.gradient(vp.T[0]) / dt
            t1 = -np.gradient(vp.T[1]) / dt
            t2 = -np.gradient(vp.T[2]) / dt
            trace2 = -np.diff(vp, axis=0) / dt
    #         print(trace.shape)
            ax2.plot(t0)
            ax2.plot(t1)
            ax2.plot(t2)

            ax2.plot(trace2.T[0], '--')
            ax2.plot(trace2.T[1], '--')
            ax2.plot(trace2.T[2], '--')
            plt.show()
        return vp

    def get_vector_potential(self, energy, theta, N, dt, y=1, ccnc='cc', flavor=12, n_index=1.78, R=1 * units.m,
                             profile_depth=None, profile_ce=None):
        """
        python transcription of original FORTRAN code (slow, DO NOT USE)
        """

        tt = np.arange(0, (N + 1) * dt, dt)
        tt = tt + 0.5 * dt - tt.mean()

        N = len(tt)

        xn = n_index
        cher = np.arccos(1. / n_index)
        beta = 1.

        # calculate antenna position in ARZ reference frame
        # coordinate system is with respect to an origin which is located
        # at the position where the primary particle is injected in the medium. The reference frame
        # is z = along shower axis, and x,y are two arbitray directions perpendicular to z
        # and perpendicular among themselves of course.
        # For instance to place an observer at a distance R and angle theta w.r.t. shower axis in the x,z plane
        # it can be simply done by putting in the input file the numerical values:
        X = np.array([R * np.sin(theta), 0., R * np.cos(theta)])

        def get_dist_shower(X, z):
            """
            Distance from position in shower depth z' to each antenna.
            Denominator in Eq. (22) PRD paper

            Parameters
            ----------
            X: 3dim np. array
                position of antenna in ARZ reference frame
            z: shower depth
            """
            return (X[0] ** 2 + X[1] ** 2 + (X[2] - z) ** 2) ** 0.5

        length = profile_depth / rho
        xnep = intp.interp1d(length, profile_ce, bounds_error=False, fill_value=0)

        # calculate total charged track length
        xntot = np.sum(profile_ce) * (length[1] - length[0])
        # print("{:.5g}".format(xntot))
        # res = integrate.quad(xnep, length.min(), length.max())
        # print("{:.5g} {:.5g}".format(*res))

        factor = -xmu / (4. * np.pi)

        def xintegrand(z, index, tobs):
            R = get_dist_shower(X, z)
            arg = z - (beta * c * tobs - xn * R)
            u_x = X[0] / R
            u_y = X[1] / R
            u_z = (X[2] - z) / R
            beta_z = 1.
            vperp_x = u_x * u_z * beta_z
            vperp_y = u_y * u_z * beta_z
            vperp_z = -(u_x * u_x + u_y * u_y) * beta_z
            v = np.array([vperp_x, vperp_y, vperp_z])[index]

            return -v * xnep(z) * F_p(arg) / R

        def F_p(arg):
            """
            Function F_p Eq.(15) PRD paper.
            """
            # Factor accompanying the F_p in Eq.(15) in PRD paper
            fc = 4. * np.pi / (xmu * np.sin(cher))
            beta = 1.

            # Note that Acher peaks at tt=0 which corresponds to the observer time.
            # The shift from tobs to tt=0 is done when defining argument
            tt = (-arg / (c * beta))  # Parameterisation of A_Cherenkov with t in ns
            # Cut fit above +/-5 ns
            if (abs(tt) > 5. * units.ns):
                return 1.e-30 * fc / xntot

            # Choose Acher between purely electromagnetic, purely hadronic or mixed shower
            # Eq.(16) PRD paper.
            E_TeV = energy / units.TeV
            em_fraction = self.em_fraction(energy)
            if (tt > 0):
                A_e = self._Af_e * E_TeV * (np.exp(-np.abs(tt) / self._t0_e_pos) +
                                      (1. + self._freq_e_pos * np.abs(tt)) ** self._exp_e_pos)  # electromagnetic
                A_p = self._Af_p * E_TeV * em_fraction * (np.exp(-np.abs(tt) / self._t0_p_pos) +
                                      (1. + self._freq_p_pos * np.abs(tt)) ** self._exp_p_pos)  # hadronic
            else:
                A_e = self._Af_e * E_TeV * (np.exp(-np.abs(tt) / self._t0_e_neg) +
                                      (1. + self._freq_e_neg * np.abs(tt)) ** self._exp_e_neg)  # electromagnetic
                A_p = self._Af_p * E_TeV * em_fraction * (np.exp(-np.abs(tt) / self._t0_p_pos) +
                                      (1. + self._freq_p_neg * np.abs(tt)) ** self._exp_p_neg)  # hadronic

            if(ccnc == 'nc'):
                Acher = y * A_p
            else:
                if(np.abs(flavor) == 12):
                    Acher = (1. - y) * A_e + y * A_p
                else:
                    Acher = 0

            # Obtain "shape" of Lambda-function from vp at Cherenkov angle
            # xntot = LQ_tot in PRD paper
            return Acher * fc / xntot

        vp = np.zeros((N, 3))
        for it, t in enumerate(tt):
            tobs = t + (get_dist_shower(X, 0) / c * xn)
            xmin = length.min()
            xmax = length.max()
            if(X[0] != 0):
                vp[it][0] = integrate.quad(xintegrand, xmin, xmax, args=(0, tobs))[0]
            if(X[1] != 0):
                vp[it][1] = integrate.quad(xintegrand, xmin, xmax, args=(1, tobs))[0]
            if(X[2] != 0):
                vp[it][2] = integrate.quad(xintegrand, xmin, xmax, args=(2, tobs))[0]
        vp *= factor
        return vp


class ARZ_tabulated(object):
    __instance = None

    def __new__(cls, seed=1234, library=None):
        if ARZ_tabulated.__instance is None:
            ARZ_tabulated.__instance = object.__new__(cls, seed, library)
        return ARZ_tabulated.__instance

    def __init__(self, seed=1234, library=None):
        logger.warning("setting seed to {}".format(seed))
        self._random_generator = np.random.RandomState(seed)
        self._random_numbers = {}
        self._version = (1, 1)
        # # load shower library into memory
        if(library is None):
            library = os.path.join(os.path.dirname(__file__), "shower_library/ARZ_library_v{:d}.{:d}.pkl".format(*self._version))
        else:
            if(not os.path.exists(library)):
                logger.error("user specified pulse library {} not found.".format(library))
                raise FileNotFoundError("user specified pulse library {} not found.".format(library))
        self.__check_and_get_library()

        logger.warning("loading pulse library into memory")
        self._library = io_utilities.read_pickle(library)

    def __check_and_get_library(self):
        """
        checks if pulse library exists and is up to date by comparing the sha1sum. If the library does not exist
        or changes on the server, a new library will be downloaded.
        """
        path = os.path.join(os.path.dirname(__file__), "shower_library/ARZ_library_v{:d}.{:d}.pkl".format(*self._version))

        download_file = False
        if(not os.path.exists(path)):
            logger.warning("ARZ library version {} does not exist on the local file system yet. It will be downloaded to {}".format(self._version, path))
            download_file = True

        if(os.path.exists(path)):
            BUF_SIZE = 65536 * 2 ** 4  # lets read stuff in 64kb chunks!
            import hashlib
            import json
            sha1 = hashlib.sha1()
            with open(path, 'rb') as f:
                while True:
                    data = f.read(BUF_SIZE)
                    if not data:
                        break
                    sha1.update(data)

            shower_directory = os.path.join(os.path.dirname(__file__), "shower_library/")
            with open(os.path.join(shower_directory, 'shower_lib_hash.json'), 'r') as fin:
                lib_hashs = json.load(fin)
                if("ARZ_{:d}.{:d}".format(*self._version) in lib_hashs.keys()):
                    if(sha1.hexdigest() != lib_hashs["{:d}.{:d}".format(*self._version)]):
                        logger.warning("pulse library {} has changed on the server. downloading newest version...".format(self._version))
                        download_file = True
                else:
                    logger.warning("no hash sum of {} available, skipping up-to-date check".format(os.path.basename(path)))
        if not download_file:
            return True
        else:
            import requests
            URL = 'http://arianna.ps.uci.edu/~arianna/data/ce_shower_library/ARZ_library_v{:d}.{:d}.pkl'.format(*self._version)

            logger.info("downloading pulse library {} from {}. This can take a while...".format(self._version, URL))
            r = requests.get(URL)
            if (r.status_code != requests.codes.ok):
                logger.error("error in download of antenna model")
                raise IOError("error in download of antenna model")
            with open(path, "wb") as code:
                code.write(r.content)
            logger.info("...download finished.")

    def set_seed(self, seed):
        """
        allow to set a new random seed
        """
        self._random_generator.seed(seed)

    def get_time_trace(self, shower_energy, theta, N, dt, shower_type, n_index, R,
                       same_shower=False, iN=None, output_mode='trace', theta_reference='X0'):
        """
        calculates the electric-field Askaryan pulse from a charge-excess profile

        Parameters
        ----------
        shower_energy: float
            the energy of the shower
        theta: float
            viewing angle, i.e., the angle between shower axis and launch angle of the signal (the ray path)
        N: int
            number of samples in the time domain
        dt: float
            size of one time bin in units of time
        shower_type: string (default "HAD")
            type of shower, either "HAD" (hadronic) or "EM" (electromagnetic)
        n_index: float (default 1.78)
            index of refraction where the shower development takes place
        R: float (default 1km)
            observation distance, the signal amplitude will be scaled according to 1/R
        same_shower: bool (default False)
            if False, for each request a new random shower realization is choosen.
            if True, the shower from the last request of the same shower type is used. This is needed to get the Askaryan
            signal for both ray tracing solutions from the same shower.
        iN: int or None (default None)
            specify shower number
        output_mode: string

            * 'trace' (default): return only the electric field trace
            * 'Xmax': return trace and position of xmax in units of length

        theta_reference: string (default: X0)

            * 'X0': viewing angle relativ to start of the shower
            * 'Xmax': viewing angle is relativ to Xmax, internally it will be converted to be relative to X0

        Returns
        -------
        efield_trace: array of floats
            array of electric-field time trace in 'on-sky' coordinate system eR, eTheta, ePhi
        """
        if not shower_type in self._library.keys():
            raise KeyError("shower type {} not present in library. Available shower types are {}".format(shower_type, *self._library.keys()))

        # determine closes available energy in shower library
        energies = np.array(list(self._library[shower_type].keys()))
        iE = np.argmin(np.abs(energies - shower_energy))
        rescaling_factor = shower_energy / energies[iE]
        logger.info("shower energy of {:.3g}eV requested, closest available energy is {:.3g}eV. The pulse amplitude will be rescaled accordingly by a factor of {:.2f}".format(shower_energy / units.eV, energies[iE] / units.eV, rescaling_factor))
        profiles = self._library[shower_type][energies[iE]]
        N_profiles = len(profiles.keys())

        if(iN is None):
            if(same_shower):
                if(shower_type in self._random_numbers):
                    iN = self._random_numbers[shower_type]
                    logger.info("using previously used shower {}/{}".format(iN, N_profiles))
                else:
                    logger.warning("no previous random number for shower type {} exists. Generating a new random number.".format(shower_type))
                    iN = self._random_generator.randint(N_profiles)
                    self._random_numbers[shower_type] = iN
                    logger.info("picking profile {}/{} randomly".format(iN, N_profiles))
            else:
                iN = self._random_generator.randint(N_profiles)
                self._random_numbers[shower_type] = iN
                logger.info("picking profile {}/{} randomly".format(iN, N_profiles))
        else:
            logger.info("using shower {}/{} as specified by user".format(iN, N_profiles))
            self._random_numbers[shower_type] = iN

        thetas = profiles[iN].keys()
        iT = np.argmin(np.abs(thetas - theta))
        logger.info("selecting theta = {:.2f} ({:.2f} requested)".format(thetas[iT] / units.deg, theta))
        trace = profiles[iT]['trace']
        t0 = profiles[iT]['t0']
        Lmax = profiles[iT]['Lmax']
        trace2 = np.zeros(N)
        tcenter = N // 2 * dt
        tstart = t0 + tcenter
        i0 = int(np.round(tstart / dt))
        trace2[i0:(i0 + len(trace))] = trace

        trace2 *= self._library['meta']['R'] / R * rescaling_factor

        if(output_mode == 'Xmax'):
            return trace2, Lmax
        return trace2
