import numpy as np
from operator import itemgetter

cdef extern from "analytic_raytracing.cpp":
    void find_solutions2(double * &, double * &, int * &, int & , double, double, double, double, double, double, double, int, int, double)
    double get_attenuation_along_path2(double, double, double, double, double, double, double, double, double, int)
    double get_attenuation_length_wrapper(double, double, int)
    void c_get_attenuation_along_path_frequencies "get_attenuation_along_path_frequencies"(
        double, double, double, double, double, const double *, double *, int, double, double, double, int, int) nogil
    bint openmp_enabled()

cpdef find_solutions(x1, x2, n_ice, delta_n, z_0, reflection, reflection_case, ice_reflection):
    cdef: # These will give a warning for not being assigned during compilation, but this is fine (they are assigned in find_solutions2)
        double * C0s
        double * C1s
        int * types
        int size

    find_solutions2(C0s, C1s, types, size, x1[0], x1[1], x2[0], x2[1], n_ice, delta_n, z_0, reflection, reflection_case, ice_reflection)

    solutions = []
    for i in range(size):
        solutions.append({'type': types[i],
                          'C0': C0s[i],
                          'C1': C1s[i],
                          'reflection': reflection,
                          'reflection_case': reflection_case})

    s = sorted(solutions, key=itemgetter('reflection', 'C0'))
    return s


cpdef get_attenuation_along_path(x1, x2, C0, frequency, n_ice, delta_n, z_0, model):
    return get_attenuation_along_path2(x1[0], x1[1], x2[0], x2[1], C0, frequency, n_ice, delta_n, z_0, model)

cpdef get_attenuation_length(z, freq, model):
    return get_attenuation_length_wrapper(z, freq, model)


def get_attenuation_along_path_frequencies(x1, x2, C0, frequencies, n_ice, delta_n, z_0, model, int n_threads=1):
    """
    Attenuation factors along the path for several frequencies in one call.

    Same results as calling `get_attenuation_along_path` for each frequency. If the module is built with OpenMP
    (see `openmp_enabled`), the frequencies are distributed over ``n_threads`` threads; the results do not depend
    on the number of threads.

    Returns
    -------
    attenuation: numpy.ndarray
        attenuation factor per frequency, NaN where the integration did not converge
    """
    cdef double[::1] freqs = np.ascontiguousarray(frequencies, dtype=np.float64)
    cdef int n_freqs = freqs.shape[0]
    attenuation = np.empty(n_freqs, dtype=np.float64)
    cdef double[::1] att = attenuation
    if n_freqs == 0:
        return attenuation
    cdef double y1 = x1[0], z1 = x1[1], y2 = x2[0], z2 = x2[1]
    cdef double c0 = C0, n = n_ice, dn = delta_n, z0 = z_0
    cdef int m = model
    if n_threads < 1:
        raise ValueError(f"n_threads has to be at least 1, got {n_threads}")
    with nogil:
        c_get_attenuation_along_path_frequencies(y1, z1, y2, z2, c0, &freqs[0], &att[0], n_freqs, n, dn, z0, m, n_threads)
    return attenuation


def is_openmp_enabled():
    """ Whether the C++ ray tracer is built with OpenMP, i.e. can use several threads for the attenuation. """
    return openmp_enabled()
