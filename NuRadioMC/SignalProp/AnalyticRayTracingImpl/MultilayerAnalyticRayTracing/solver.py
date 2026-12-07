import logging
import numpy as np
from scipy import optimize
from operator import itemgetter

from NuRadioMC.SignalProp.AnalyticRayTracingImpl.MultilayerAnalyticRayTracing.corefunctions import layers_to_arrays, compute_offsets, get_delta_y, get_n_1D, get_c0_from_theta, get_skim_angle, determine_solution_type, get_turning_point

logger = logging.getLogger("NuRadioMC.multi_layer_ray_tracing_2D")


def get_c0_from_log_scalar(logc0, n_ice):
    """
    Convert the logarithmic optimization parameter to a ray parameter.

    Parameters
    ----------
    logc0 : float
        Optimization parameter used during root finding.

    n_ice : float
        Refractive index of deep ice.

    Returns
    -------
    float
        Ray parameter c0.

    Notes
    -----
    The transformation

        c0 = exp(logc0) + 1 / n_ice

    ensures that c0 remains larger than the minimum allowed value
    during optimization.
    """
    return float(np.exp(logc0) + 1. / n_ice)

def get_c0_from_log(logc0, n_ice):

    if isinstance(logc0, np.ndarray):
        logc0 = logc0[0]

    return float(get_c0_from_log_scalar(logc0, n_ice))


# relative tolerance of the condition p = 1 / c0 <= n(z) at the end points
P_REL_TOL = 1e-9


def _get_logc0_start_with_air(z1, z2, layers, n_deep):
    """
    Lower end of the brentq search in log(c0) for rays that cross the air layer.

    A ray reaches a depth z only where n(z) >= p = 1 / c0. In air, n falls with height, so the
    highest end point of the path limits the ray parameter: c0 >= 1 / n(max(z1, z2)). The search
    starts at that value (the ray leaves the upper end point horizontally; the closed forms hold
    there), as the horizontal reach grows steeply for p -> n. Rays with p > 1 exist there, as n > 1
    near the surface.

    Parameters
    ----------
    z1, z2 : float
        Depths of the end points.

    layers : tuple of ndarray
        Layer parameter arrays.

    n_deep : float
        Refractive index of deep ice.

    Returns
    -------
    float
        Start value of the optimization parameter logc0.
    """
    c0_min = 1.0 / get_n_1D(max(z1, z2), layers)
    return np.log(max(c0_min - 1. / n_deep, 1e-12))


def _remove_unphysical_solutions(results, z1, z2, layers):
    """
    Drop solutions with a ray parameter p = 1 / C0 above n at one of the end points.

    No real ray passes a depth where n(z) < p. The root finding can still converge to such c0
    (e.g. rays from emitters in air that "turn" in the air layer below the emitter).
    """
    n_min = min(get_n_1D(z1, layers), get_n_1D(z2, layers))
    return [result for result in results if 1.0 / result['C0'] <= n_min * (1.0 + P_REL_TOL)]


def _remove_rays_turning_in_air(results, x1, x2, y1, z1, y2, z2, layers, downgoing, with_air):
    """
    Drop solutions whose ray turns in the air above the upper end point (an emitter in air).

    In air n falls with height, so rays bend down: an emitter in air beyond the horizontal reach of the
    direct ray can be reached by a ray that rises, turns where n = p and comes back down. The root search
    finds these rays (`get_delta_y`), but travel time, path length and the other ray properties are only
    computed for direct paths, so they are not supported (nor is the curvature of the atmosphere, which
    matters at these distances). Dropped solutions are logged as a warning with the original end points x1, x2
    (y1, z1, y2, z2 are the search coordinates, with z1 and z2 swapped for downgoing paths).
    """
    kept = []
    for result in results:
        y_turn, z_turn = get_turning_point(result['C0'], y1, z1, layers, result['C1'], downgoing, with_air)
        if z2 > 0 and np.isfinite(z_turn) and z_turn > z2 and y_turn < y2:
            logger.warning(
                "multilayer ray tracer | x1=%s x2=%s: dropped a ray that turns in the air (beyond the horizontal "
                "reach of the direct ray); these rays are not supported, no solution is returned for them", x1, x2)
        else:
            kept.append(result)
    return kept


def _keep_one_air_solution(results):
    """
    For paths through air, keep only the solution with the largest C0 (smallest ray parameter p = 1 / C0).

    A path through air has one direct ray; several roots are the same ray found from different start
    values (e.g. a vertical ray, p ~ 0, whose C0 values differ by orders of magnitude).
    """
    if not results:
        return results
    return [max(results, key=itemgetter('C0'))]


def _brentq_xtol(with_air):
    """
    Absolute tolerance in log(c0) of the brentq searches. For paths through air the horizontal reach grows
    steeply as p approaches n at the upper end point (a change of 1e-12 in p moves the ray by meters), so
    these searches converge to machine precision.
    """
    return 1e-15 if with_air else 2e-12


def obj_delta_y_sqr(logc0, y1, z1, y2, z2, layers, n_deep,
                    downgoing, with_air):
    """
    Objective function used for root-finding during ray solution search.

    Parameters
    ----------
    logc0 : float
        Logarithmic optimization parameter.

    y1, z1 : float
        Starting coordinates.

    y2, z2 : float
        Target coordinates.

    layers : tuple of ndarray
        Layer parameter arrays.

    n_deep : float
        Refractive index in deep ice.

    downgoing : bool
        Flag indicating reversed geometry.

    with_air : bool
        Flag indicating propagation through air.

    Returns
    -------
    float
        Squared horizontal mismatch between ray endpoint
        and target position.
    """
    c0 = get_c0_from_log(logc0, n_deep)
    dy = get_delta_y(c0, y1, z1, y2, z2, layers, (-1., -1.),downgoing,with_air)

    if not np.isfinite(dy):
        return 1e30

    return dy*dy

def obj_delta_y(logc0, y1, z1, y2, z2, layers, n_deep,
                downgoing, with_air):
    """
    Objective function returning the horizontal mismatch of a ray.

    This function is used by root-finding algorithms to determine
    ray parameters that connect two points.

    Parameters
    ----------
    logc0 : float
        Logarithmic optimization parameter.

    y1, z1 : float
        Starting coordinates.

    y2, z2 : float
        Target coordinates.

    layers : tuple of ndarray
        Layer parameter arrays.

    n_deep : float
        Refractive index of deep ice.

    downgoing : bool
        Flag indicating reversed geometry.

    with_air : bool
        Flag indicating propagation through air.

    Returns
    -------
    float
        Horizontal difference between predicted ray position
        and the target point.
    """
    c0 = get_c0_from_log(logc0, n_deep)
    dy = get_delta_y(c0, y1, z1, y2, z2, layers, (-1., -1.),downgoing,with_air)

    if not np.isfinite(dy):
            return 1e30

    return dy


def find_solutions(x1, x2, layers, tol=1e-12):
    """
    Find all valid ray tracing solutions between two points. Stable solutions over layer boundary with non-smooth n(z).

    The function searches for ray parameters c0 that connect the start
    and end positions using numerical root finding.

    This function is still used, after optimizing the solution finding for better solving in the situations where emitter and receiver are on the same depth (z1=z2) always resulted in less stable solving for air-to-ice rays.
    In order to provide a stable solver for all points we use a combination of this function find_solutions and the next function find_solutions_bulk, dependent on the geometry of the situation.

    Parameters
    ----------
    x1 : tuple
        Start coordinates (y, z).

    x2 : tuple
        End coordinates (y, z).

    layers : list of dict or tuple of ndarray
        Layer definitions.

    tol : float, optional
        Root-finding tolerance.

    Returns
    -------
    list of dict
        List of ray solutions. Each solution contains

        ``type`` : int
            Solution type identifier.

        ``c0`` : float
            Ray parameter.

        ``D`` : float
            Logarithmic parameter used during optimization.

        ``x1`` : tuple
            Starting coordinate.

    Notes
    -----
    Possible solution types include

    * direct rays
    * refracted rays
    * surface-reflected rays
    * rays originating from above the ice surface

    Additional internal flags allow handling of

    * downward-going geometries
    * propagation involving air layers.

    Examples
    --------
    >>> find_solutions((0,-50), (1,0), LAYERS)
    [{'type': 1, 'C0': 0.5, 'D': 0.1, 'x1': (0,-50)}]
    """


    if isinstance(layers, list):
        layers = layers_to_arrays(layers)


    results = []
    logc0s = []  # logc0 of the solutions found so far
    # The brentq searches for further roots start logc0_offset away from the first root. Roots closer than
    # logc0_tol are the same solution: it must exceed logc0_offset (a first root found again is at least that far off)
    # and stay below the gap between genuine solution pairs (>= ~3e-3 in T10unit_test_C0_greenland3exp).
    logc0_offset = 1e-5
    logc0_tol = 1e-3
    z_min, z_max, n_ice, delta_n, z0 = layers

    y1, z1 = float(x1[0]), float(x1[1])
    y2, z2 = float(x2[0]), float(x2[1])

    # We only need to find upwards going solutions because of the horizontal invariance of n(z)
    # To find the path from a x1 to a deeper x2 we just have to swap the z values and search from
    # x1' = (y1,z2) to x2' = (y2,z1) instead which makes this all a bit simpler

    with_air = False
    if (z1 > 0.0) or (z2 > 0.0):
        with_air = True

    downgoing = False
    if z1 > z2:
        z1, z2 = z2, z1
        downgoing = True

    n_deep = n_ice[-1]

    theta_straight = np.arctan2((z2-z1),(y2-y1))

    if theta_straight < np.pi/4 and not with_air:
        theta_straight = np.pi/4

    _, theta_skim = get_skim_angle(
        y1, z1,
        z2,
        layers
            )

    if not np.isfinite(theta_skim):
        theta_skim = np.arctan2(z1,y1)


    c0skim = get_c0_from_theta(
        z1,
        np.abs(theta_skim),
        layers
    )

    c0straight = get_c0_from_theta(
        z1,
        np.abs(theta_straight),
        layers
    )

    n_z = get_n_1D(z1,layers)
    logc0straight = np.log(max(c0straight - 1./n_deep, 1e-12))
    logc0skim_nz = np.log(max(1/n_z - 1./n_deep, 1e-12))
    logc0skim = np.log(max(c0skim- 1./n_deep, 1e-12))

    result = optimize.root(obj_delta_y_sqr, x0=logc0straight, args=(y1,z1,y2,z2,layers, n_deep,downgoing,with_air), tol=tol)
    if(result.fun < 1e-7):
        if not np.any(np.isclose(result.x[0], logc0s, rtol=0, atol=logc0_tol)):
            c_0 = get_c0_from_log(result.x[0],n_deep)
            c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
            logc0s.append(result.x[0])
            solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)

            results.append({'type': solution_type,
                            'C0': c_0,
                            'C1': c_1,
                            'reflection': 0,
                            'reflection_case': 0,
                            'D' : result.x[0],
                            'x1': x1,
                            'flag' : 1})
    else:

        result = optimize.root(obj_delta_y_sqr, x0=logc0skim, args=(y1,z1,y2,z2,layers, n_deep,downgoing,with_air), tol=tol)
        if(result.fun < 1e-7):
            if not np.any(np.isclose(result.x[0], logc0s, rtol=0, atol=logc0_tol)):
                c_0 = get_c0_from_log(result.x[0],n_deep)
                c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
                logc0s.append(result.x[0])
                solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)

                results.append({'type': solution_type,
                                'C0': c_0,
                                'C1': c_1,
                                'reflection': 0,
                                'reflection_case': 0,
                                'D' : result.x[0],
                                'x1': x1,
                                'flag' : 1})


    # check if another solution with higher logc0 exists
    if result.x[0] is None:
        result_x = logc0skim_nz
    else:
        result_x = result.x[0]

    logc0_start = result_x + logc0_offset

    if with_air:
        logc0_start = _get_logc0_start_with_air(z1, z2, layers, n_deep)

    logc0_stop = 100.0

    delta_test = obj_delta_y(
        -10.,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    delta_start = obj_delta_y(
        logc0_start,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    delta_stop = obj_delta_y(
        logc0_stop,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )


    if(np.sign(delta_start) != np.sign(delta_stop)):

        result2 = optimize.brentq(obj_delta_y, logc0_start, logc0_stop, args=(y1, z1, y2, z2, layers, n_deep, downgoing, with_air), xtol=_brentq_xtol(with_air))

        if not np.any(np.isclose(result2, logc0s, rtol=0, atol=logc0_tol)):
            c_0 = get_c0_from_log(result2,n_deep)
            c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
            logc0s.append(result2)
            solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)

            results.append({'type': solution_type,
                            'C0': c_0,
                            'C1': c_1,
                            'reflection': 0,
                            'reflection_case': 0,
                            'D' : result2,
                            'x1': x1,
                            'flag' : 3})


    theta_min =  1e-5
    c0theta_min = get_c0_from_theta(
        z1,
        theta_min,
        layers
        )
    if c0theta_min <= 1/n_deep:
        c0theta_min = 1/n_deep + 1e-12  # small buffer to avoid log(0)

    logc0_start = max(np.log(c0theta_min - 1. / n_deep),-100)

    logc0_stop = result_x - logc0_offset
    delta_start = obj_delta_y(
        logc0_start,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    delta_stop = obj_delta_y(
            logc0_stop,
            y1, z1, y2, z2,
            layers,
            n_deep,downgoing,with_air
            )

    if(np.sign(delta_start) != np.sign(delta_stop)):
        result3 = optimize.brentq(obj_delta_y, logc0_start, logc0_stop, args=(y1, z1, y2, z2, layers, n_deep, downgoing, with_air), xtol=_brentq_xtol(with_air))


        if not np.any(np.isclose(result3, logc0s, rtol=0, atol=logc0_tol)):
            c_0 = get_c0_from_log(result3, n_deep)
            c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
            logc0s.append(result3)
            solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)


            results.append({'type': solution_type,
                            'C0': c_0,
                            'C1': c_1,
                            'reflection': 0,
                            'reflection_case': 0,
                            'D' : result3,
                            'x1': x1,
                            'flag' : 4})

    

    results = _remove_unphysical_solutions(results, z1, z2, layers)

    if with_air:
        results = _remove_rays_turning_in_air(results, x1, x2, y1, z1, y2, z2, layers, downgoing, with_air)
        return _keep_one_air_solution(results)

    return sorted(results, key=itemgetter('type', 'C0'))

def find_solutions_bulk(x1, x2, layers, tol=1e-12):
    """
    Find all valid ray tracing solutions between two points. Optimized for points below ice with z1 close to z2.

    The function searches for ray parameters c0 that connect the start
    and end positions using numerical root finding.

    Parameters
    ----------
    x1 : tuple
        Start coordinates (y, z).

    x2 : tuple
        End coordinates (y, z).

    layers : list of dict or tuple of ndarray
        Layer definitions.

    tol : float, optional
        Root-finding tolerance.

    Returns
    -------
    list of dict
        List of ray solutions. Each solution contains

        ``type`` : int
            Solution type identifier.

        ``c0`` : float
            Ray parameter.

        ``D`` : float
            Logarithmic parameter used during optimization.

        ``x1`` : tuple
            Starting coordinate.

    Notes
    -----
    Possible solution types include

    * direct rays
    * refracted rays
    * surface-reflected rays
    * rays originating from above the ice surface

    Additional internal flags allow handling of

    * downward-going geometries
    * propagation involving air layers.

    Examples
    --------
    >>> find_solutions((0,-50), (1,0), LAYERS)
    [{'type': 1, 'C0': 0.5, 'D': 0.1, 'x1': (0,-50)}]
    """


    if isinstance(layers, list):
        layers = layers_to_arrays(layers)


    results = []
    logc0s = []  # logc0 of the solutions found so far
    # The brentq searches for further roots start logc0_offset away from the first root. Roots closer than
    # logc0_tol are the same solution: it must exceed logc0_offset (a first root found again is at least that far off)
    # and stay below the gap between genuine solution pairs (>= ~3e-3 in T10unit_test_C0_greenland3exp).
    logc0_offset = 1e-5
    logc0_tol = 1e-3
    z_min, z_max, n_ice, delta_n, z0 = layers

    y1, z1 = float(x1[0]), float(x1[1])
    y2, z2 = float(x2[0]), float(x2[1])

    # We only need to find upwards going solutions because of the horizontal invariance of n(z)
    # To find the path from a x1 to a deeper x2 we just have to swap the z values and search from
    # x1' = (y1,z2) to x2' = (y2,z1) instead which makes this all a bit simpler

    with_air = False
    if (z1 > 0.0) or (z2 > 0.0):
        with_air = True

    downgoing = False
    if z1 > z2:
        z1, z2 = z2, z1
        downgoing = True

    n_deep = n_ice[-1]

    theta_straight = abs(np.arctan2((z2-z1),(y2-y1)))

    if with_air and downgoing:
        theta_straight = np.pi/2 - 0.1

    if theta_straight < np.pi/4:
        theta_straight = np.pi/4


    _, theta_skim = get_skim_angle(
        y1, z1,
        z2,
        layers
            )

    if not np.isfinite(theta_skim):
        theta_skim = abs(np.arctan2(z1,y1))


    c0skim = get_c0_from_theta(
        z1,
        np.abs(theta_skim),
        layers
    )

    c0straight = get_c0_from_theta(
        z1,
        np.abs(theta_straight),
        layers
    )

    c0_sixty = get_c0_from_theta(
        z1,
        np.pi/3,
        layers
    )


    n_z = get_n_1D(z1,layers)


    logc0straight = np.log(abs(c0straight - 1./n_deep))
    logc0skim_nz = np.log(max(abs(1/n_z - 1./n_deep),1e-14))
    logc0skim = np.log(abs(c0skim- 1./n_deep))
    logc0_60 = np.log(abs(c0_sixty - 1./n_deep))

    initial_guesses = [
        logc0straight,
        logc0skim,
        logc0skim_nz,
        logc0_60

    ]

    result = None


    for x0 in initial_guesses:

        if not np.isfinite(x0):
            continue

        try:
            result = optimize.root(obj_delta_y_sqr, x0=x0, args=(y1,z1,y2,z2,layers, n_deep,downgoing,with_air), tol=tol)

            c_0 = get_c0_from_log(result.x[0],n_deep)
            if(result.fun < 1e-7):
                if not np.any(np.isclose(result.x[0], logc0s, rtol=0, atol=logc0_tol)):

                    c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
                    logc0s.append(result.x[0])
                    solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)

                    results.append({'type': solution_type,
                                    'C0': c_0,
                                    'C1': c_1,
                                    'reflection': 0,
                                    'reflection_case': 0,
                                    'D' : result.x[0],
                                    'x1': x1,
                                    'flag' : 50})

        except Exception:
            continue

    # check if another solution with higher logc0 exists
    if result.x[0] is None:
        result_x = logc0skim_nz
    else:
        result_x = result.x[0]

    logc0_start = result_x + logc0_offset

    if with_air:
        logc0_start = _get_logc0_start_with_air(z1, z2, layers, n_deep)

    logc0_stop = 100.0

    delta_start = obj_delta_y(
        logc0_start,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    delta_stop = obj_delta_y(
        logc0_stop,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    if(np.sign(delta_start) != np.sign(delta_stop)):

        result2 = optimize.brentq(obj_delta_y, logc0_start, logc0_stop, args=(y1, z1, y2, z2, layers, n_deep, downgoing, with_air), xtol=_brentq_xtol(with_air))

        if not np.any(np.isclose(result2, logc0s, rtol=0, atol=logc0_tol)):
            c_0 = get_c0_from_log(result2,n_deep)
            c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
            logc0s.append(result2)
            solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)

            results.append({'type': solution_type,
                            'C0': c_0,
                            'C1': c_1,
                            'reflection': 0,
                            'reflection_case': 0,
                            'D' : result2,
                            'x1': x1,
                            'flag' : 3})


    theta_min =  1e-5
    c0theta_min = get_c0_from_theta(
        z1,
        theta_min,
        layers
        )
    if c0theta_min <= 1/n_deep:
        c0theta_min = 1/n_deep + 1e-12  # small buffer to avoid log(0)

    logc0_start = max(np.log(c0theta_min - 1. / n_deep),-100)

    logc0_stop = result_x - logc0_offset
    delta_start = obj_delta_y(
        logc0_start,
        y1, z1, y2, z2,
        layers,
        n_deep,downgoing,with_air
        )

    delta_stop = obj_delta_y(
            logc0_stop,
            y1, z1, y2, z2,
            layers,
            n_deep,downgoing,with_air
            )

    if(np.sign(delta_start) != np.sign(delta_stop)):
        result3 = optimize.brentq(obj_delta_y, logc0_start, logc0_stop, args=(y1, z1, y2, z2, layers, n_deep, downgoing, with_air), xtol=_brentq_xtol(with_air))


        if not np.any(np.isclose(result3, logc0s, rtol=0, atol=logc0_tol)):
            c_0 = get_c0_from_log(result3, n_deep)
            c_1, _, _, _ = compute_offsets(c_0,y1, z1, layers)
            logc0s.append(result3)
            solution_type = determine_solution_type(y1,z1,y2,z2, c_0, layers,downgoing,with_air)


            results.append({'type': solution_type,
                            'C0': c_0,
                            'C1': c_1,
                            'reflection': 0,
                            'reflection_case': 0,
                            'D' : result3,
                            'x1': x1,
                            'flag' : 4})

    results = _remove_unphysical_solutions(results, z1, z2, layers)

    if with_air:
        results = _remove_rays_turning_in_air(results, x1, x2, y1, z1, y2, z2, layers, downgoing, with_air)
        return _keep_one_air_solution(results)

    return sorted(results, key=itemgetter('type', 'C0'))
