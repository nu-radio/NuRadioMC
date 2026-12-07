//! Rust implementation of the analytic ray tracer (the functions the python class
//! `NuRadioMC.SignalProp.AnalyticRayTracingImpl.single_layer_analytic_raytracer.ray_tracing_2D` uses for its
//! compiled backend), replacing the C++ implementation `CPPAnalyticRayTracing` with the same interface.
//!
//! Python module `NuRadioMC.SignalProp.AnalyticRayTracingImpl._raytracing_rust`, built with `install.sh`.

// the ported code keeps the form of the C++/GSL code (constants with their full precision, explicit loops, `-1.0 * x`)
#![allow(clippy::excessive_precision, clippy::needless_range_loop, clippy::neg_multiply, clippy::assign_op_pattern,
         clippy::manual_is_multiple_of)]

mod attenuation;
mod gsl;
mod raytracing;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use raytracing::Ice;

/// (y, z) from anything indexable (tuple, list, numpy array), as `x1[0], x1[1]` in the C++ wrapper
fn point(x: &Bound<'_, PyAny>) -> PyResult<[f64; 2]> {
    Ok([x.get_item(0)?.extract()?, x.get_item(1)?.extract()?])
}

fn check_model(model: i32) -> PyResult<()> {
    if attenuation::is_known_model(model) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("attenuation length model {model} unknown")))
    }
}

/// Finds all ray tracing solutions from x1 to x2 = (y, z), x2 above and to the right of x1.
///
/// Returns a list of dicts with the keys ``type`` (1: direct, 2: refracted, 3: reflected), ``C0``, ``C1``,
/// ``reflection`` and ``reflection_case``, sorted by C0 (the format of the C++ wrapper).
#[pyfunction]
#[pyo3(signature = (x1, x2, n_ice, delta_n, z_0, reflection=None, reflection_case=None, ice_reflection=0.0))]
#[allow(clippy::too_many_arguments)]
fn find_solutions<'py>(
    py: Python<'py>,
    x1: &Bound<'py, PyAny>,
    x2: &Bound<'py, PyAny>,
    n_ice: f64,
    delta_n: f64,
    z_0: f64,
    reflection: Option<&Bound<'py, PyAny>>,
    reflection_case: Option<&Bound<'py, PyAny>>,
    ice_reflection: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let x1 = point(x1)?;
    let x2 = point(x2)?;
    // the dicts contain the python objects passed (as the C++ wrapper)
    let reflection = match reflection {
        Some(r) => r.clone(),
        None => 0i32.into_pyobject(py)?.into_any(),
    };
    let reflection_case = match reflection_case {
        Some(r) => r.clone(),
        None => 1i32.into_pyobject(py)?.into_any(),
    };
    let n_reflection: i32 = reflection.extract()?;
    let n_reflection_case: i32 = reflection_case.extract()?;
    let ice = Ice { n_ice, delta_n, z_0 };

    let mut solutions = py.detach(|| {
        raytracing::find_solutions(x1, x2, ice, n_reflection, n_reflection_case, ice_reflection)
    });
    // stable sort by C0, as `sorted(solutions, key=itemgetter('reflection', 'C0'))` in the C++ wrapper
    solutions.sort_by(|a, b| a.c0.partial_cmp(&b.c0).unwrap_or(std::cmp::Ordering::Equal));

    solutions
        .iter()
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("type", s.solution_type)?;
            d.set_item("C0", s.c0)?;
            d.set_item("C1", s.c1)?;
            d.set_item("reflection", &reflection)?;
            d.set_item("reflection_case", &reflection_case)?;
            Ok(d)
        })
        .collect()
}

/// Attenuation factor exp(-int ds / L) along the path of the solution C0 from x1 to x2 at one frequency;
/// NaN if the integration does not converge. `model` as in ``NuRadioMC.utilities.attenuation.model_to_int``.
#[pyfunction]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn get_attenuation_along_path(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    C0: f64,
    frequency: f64,
    n_ice: f64,
    delta_n: f64,
    z_0: f64,
    model: i32,
) -> PyResult<f64> {
    let x1 = point(x1)?;
    let x2 = point(x2)?;
    check_model(model)?;
    let ice = Ice { n_ice, delta_n, z_0 };
    Ok(py.detach(|| raytracing::get_attenuation_along_path(&x1, &x2, C0, frequency, &ice, model)))
}

/// As `get_attenuation_along_path`, for several frequencies at once (one call instead of a python loop), with
/// NURADIOMC_RAYTRACER_THREADS threads.
#[pyfunction]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn get_attenuation_along_path_frequencies(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    C0: f64,
    frequencies: Vec<f64>,
    n_ice: f64,
    delta_n: f64,
    z_0: f64,
    model: i32,
) -> PyResult<Vec<f64>> {
    let x1 = point(x1)?;
    let x2 = point(x2)?;
    check_model(model)?;
    let ice = Ice { n_ice, delta_n, z_0 };
    let attenuation = |f: f64| raytracing::get_attenuation_along_path(&x1, &x2, C0, f, &ice, model);
    let threads = n_threads().min(frequencies.len());
    Ok(py.detach(|| {
        if threads <= 1 {
            return frequencies.iter().map(|&f| attenuation(f)).collect();
        }
        // the frequencies are independent: thread k computes k, k + threads, ... (the result does not depend on
        // the number of threads)
        let mut result = vec![0.0; frequencies.len()];
        let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|k| {
                    let frequencies = &frequencies;
                    let attenuation = &attenuation;
                    scope.spawn(move || frequencies.iter().skip(k).step_by(threads).map(|&f| attenuation(f)).collect())
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("thread of the attenuation calculation failed")).collect()
        });
        for (k, part) in parts.into_iter().enumerate() {
            for (j, value) in part.into_iter().enumerate() {
                result[k + j * threads] = value;
            }
        }
        result
    }))
}

/// number of threads for the attenuation calculation, from the environment variable NURADIOMC_RAYTRACER_THREADS
/// (default 1: simulations are usually run as one process per core)
fn n_threads() -> usize {
    std::env::var("NURADIOMC_RAYTRACER_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(1)
}

/// Attenuation length of the ice model `model` at depth z and the frequency.
#[pyfunction]
fn get_attenuation_length(z: f64, frequency: f64, model: i32) -> PyResult<f64> {
    check_model(model)?;
    Ok(attenuation::get_attenuation_length(z, frequency, model))
}

#[pymodule]
fn _raytracing_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_solutions, m)?)?;
    m.add_function(wrap_pyfunction!(get_attenuation_along_path, m)?)?;
    m.add_function(wrap_pyfunction!(get_attenuation_along_path_frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(get_attenuation_length, m)?)?;
    Ok(())
}
