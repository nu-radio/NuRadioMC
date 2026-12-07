//! Rust port of `NuRadioMC.SignalGen.ARZ.ARZ._get_vector_potential_loops`.
//!
//! Follows the python/numpy implementation operation by operation (same order of floating point
//! operations, numpy's `arange`, `linspace`, `interp` and pairwise summation), so the results agree with
//! the python implementation up to differences of the math library (`exp`, `pow`, `sin`, ...).

use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;

// constants of NuRadioMC.SignalGen.ARZ.ARZ in NuRadioReco units (python repr, i.e. exact)
const RHO: f64 = 5.767155003928648e+39;
const XMU: f64 = 2.0133542226782937e-07;
const C: f64 = 0.299792458;
const TEV: f64 = 1000000000000.0;
const NS: f64 = 1.0;

#[derive(Debug)]
enum Error {
    Value(String),
    Index(String),
    NotImplemented(String),
    ZeroDivision(String),
    Overflow(String),
}

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        match e {
            Error::Value(m) => PyValueError::new_err(m),
            Error::Index(m) => PyIndexError::new_err(m),
            Error::NotImplemented(m) => PyNotImplementedError::new_err(m),
            Error::ZeroDivision(m) => PyZeroDivisionError::new_err(m),
            Error::Overflow(m) => PyOverflowError::new_err(m),
        }
    }
}

type Result<T> = std::result::Result<T, Error>;

/// numpy's pairwise summation (`np.sum` of a contiguous float64 array), starting from the identity 0.
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

fn np_sum(a: &[f64]) -> f64 {
    0.0 + pairwise_sum(a)
}

/// `np.arange(start, stop, step)` for floats: length `ceil((stop - start) / step)`, filled as
/// `start + i * ((start + step) - start)` (numpy's `DOUBLE_fill`).
fn arange(start: f64, stop: f64, step: f64) -> Result<Vec<f64>> {
    if step == 0.0 {
        return Err(Error::ZeroDivision("division by zero".into()));
    }
    let delta_total = stop - start;
    let tmp_len = delta_total / step;
    // numpy: a step larger than the range gives one value (or none if the step points away from stop)
    let len_f = if tmp_len == 0.0 && delta_total != 0.0 {
        if tmp_len.is_sign_negative() { 0.0 } else { 1.0 }
    } else {
        tmp_len.ceil()
    };
    if len_f.is_nan() {
        return Err(Error::Value("arange: cannot compute length".into()));
    }
    if len_f > (isize::MAX as f64) / 8.0 {
        return Err(Error::Value("Maximum allowed size exceeded".into()));
    }
    if len_f <= 0.0 {
        return Ok(Vec::new());
    }
    let n = len_f as usize;
    let mut v = Vec::with_capacity(n);
    v.push(start);
    if n > 1 {
        let next = start + step;
        v.push(next);
        let delta = next - start;
        for i in 2..n {
            v.push(start + (i as f64) * delta);
        }
    }
    Ok(v)
}

/// `np.linspace(start, stop, num)` (numpy 2.x)
fn linspace(start: f64, stop: f64, num: i64) -> Result<Vec<f64>> {
    if num < 0 {
        return Err(Error::Value(format!("Number of samples, {num}, must be non-negative.")));
    }
    let num = num as usize;
    let delta = stop - start;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if num > 1 {
        let div = (num - 1) as f64;
        let step = delta / div;
        if step == 0.0 {
            for v in y.iter_mut() {
                *v = (*v / div) * delta;
            }
        } else {
            for v in y.iter_mut() {
                *v *= step;
            }
        }
    } else {
        for v in y.iter_mut() {
            *v *= delta;
        }
    }
    for v in y.iter_mut() {
        *v += start;
    }
    if num > 1 {
        y[num - 1] = stop;
    }
    Ok(y)
}

/// `np.interp(x, xp, fp)` (numpy's `arr_interp`, default left/right values)
fn interp(x: &[f64], xp: &[f64], fp: &[f64], out: &mut Vec<f64>) -> Result<()> {
    let n = xp.len();
    if n == 0 {
        return Err(Error::Value("array of sample points is empty".into()));
    }
    if n != fp.len() {
        return Err(Error::Value("fp and xp are not of the same length.".into()));
    }
    let (left, right) = (fp[0], fp[n - 1]);
    out.reserve(x.len());
    if n == 1 {
        for &xv in x {
            out.push(if xv < xp[0] { left } else if xv > xp[0] { right } else { fp[0] });
        }
        return Ok(());
    }
    for &xv in x {
        if xv.is_nan() {
            out.push(xv);
            continue;
        }
        let res = if xv < xp[0] {
            left
        } else if xv > xp[n - 1] {
            right
        } else {
            // largest j with xp[j] <= xv
            let j = xp.partition_point(|&v| v <= xv) - 1;
            if j == n - 1 || xp[j] == xv {
                fp[j]
            } else {
                let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
                let mut r = slope * (xv - xp[j]) + fp[j];
                if r.is_nan() {
                    r = slope * (xv - xp[j + 1]) + fp[j + 1];
                    if r.is_nan() && fp[j] == fp[j + 1] {
                        r = fp[j];
                    }
                }
                r
            }
        };
        out.push(res);
    }
    Ok(())
}

/// `np.argmax`: index of the first maximum, or of the first NaN
fn argmax(a: &[f64]) -> Result<usize> {
    if a.is_empty() {
        return Err(Error::Value("attempt to get argmax of an empty sequence".into()));
    }
    let mut best = 0;
    for (i, &v) in a.iter().enumerate() {
        if v.is_nan() {
            return Ok(i);
        }
        if v > a[best] {
            best = i;
        }
    }
    Ok(best)
}

/// `np.min` / `np.max` (NaN propagates)
fn np_minmax(a: &[f64]) -> (f64, f64) {
    let mut lo = a[0];
    let mut hi = a[0];
    for &v in a {
        if v.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

struct Prepared {
    ttt: Vec<f64>,
    profile_dense: Vec<f64>,
    profile_ce_interp: Vec<f64>,
    length: Vec<f64>,
    x: [f64; 3],
    xntot: f64,
}

/// `_prepare_vector_potential`
fn prepare(n: i64, dt: f64, theta: f64, profile_depth: &[f64], profile_ce: &[f64], distance: f64,
           interp_factor: f64, shift_for_xmax: bool) -> Result<Prepared> {
    let mut ttt = arange(0.0, ((n + 1) as f64) * dt, dt)?;
    let mean = np_sum(&ttt) / ttt.len() as f64;
    for v in ttt.iter_mut() {
        *v = (*v + 0.5 * dt) - mean;
    }
    if ttt.len() as i64 != n + 1 {
        ttt.pop();
    }

    let (profile_dense, profile_ce_interp) = if interp_factor != 1.0 {
        let f = interp_factor * profile_depth.len() as f64;
        if f.is_nan() {
            return Err(Error::Value("cannot convert float NaN to integer".into()));
        }
        if f.is_infinite() {
            return Err(Error::Overflow("cannot convert float infinity to integer".into()));
        }
        if profile_depth.is_empty() {
            return Err(Error::Value("min() iterable argument is empty".into()));
        }
        // builtin min/max: first element, replaced by later ones that compare smaller/larger
        let (mut lo, mut hi) = (profile_depth[0], profile_depth[0]);
        for &v in &profile_depth[1..] {
            if v < lo {
                lo = v;
            }
        }
        for &v in &profile_depth[1..] {
            if v > hi {
                hi = v;
            }
        }
        let dense = linspace(lo, hi, f.trunc() as i64)?;
        let mut ce = Vec::new();
        interp(&dense, profile_depth, profile_ce, &mut ce)?;
        (dense, ce)
    } else {
        (profile_depth.to_vec(), profile_ce.to_vec())
    };
    let length: Vec<f64> = profile_dense.iter().map(|&v| v / RHO).collect();
    let dxmax = length[argmax(&profile_ce_interp)?];

    let mut x = [distance * theta.sin(), 0.0, distance * theta.cos()];
    if shift_for_xmax {
        x[2] = distance * theta.cos() + dxmax;
    }
    if length.len() < 2 {
        return Err(Error::Index(format!("index 1 is out of bounds for axis 0 with size {}", length.len())));
    }
    let xntot = np_sum(&profile_ce_interp) * (length[1] - length[0]);
    Ok(Prepared { ttt, profile_dense, profile_ce_interp, length, x, xntot })
}

/// `_refine_profile`: writes the refined profile into `dense2`/`ce2` and returns whether it was refined.
fn refine(tt: &[f64], profile_dense: &[f64], profile_ce_interp: &[f64], interp_factor2: f64,
          indices: &mut Vec<usize>, dense2: &mut Vec<f64>, ce2: &mut Vec<f64>, tmp: &mut Vec<f64>) -> Result<bool> {
    if interp_factor2 == 1.0 {
        return Ok(false);
    }
    let in_window = |v: f64| v < 1.0 * NS && v > -1.0 * NS;
    indices.clear();
    for i in 0..tt.len().saturating_sub(1) {
        if in_window(tt[i + 1]) ^ in_window(tt[i]) {
            indices.push(i);
        }
    }
    if indices.is_empty() {
        return Ok(false);
    }
    let last = tt.len() - 1;
    if indices.len() % 2 != 0 {
        if in_window(tt[0]) && indices[0] != 0 {
            indices.insert(0, 0);
        } else if indices[indices.len() - 1] != last {
            indices.push(last);
        }
    }
    if indices.len() % 2 != 0 {
        return Ok(false);
    }
    if indices.len() != 2 && indices.len() != 4 {
        return Err(Error::NotImplemented("length of indices is not 2 nor 4".into()));
    }

    let dp = profile_dense[1] - profile_dense[0];
    let step = dp / interp_factor2;
    dense2.clear();
    ce2.clear();
    let mut prev_stop = 0;
    for k in (0..indices.len()).step_by(2) {
        let (i_start, i_stop) = (indices[k], indices[k + 1]);
        dense2.extend_from_slice(&profile_dense[prev_stop..i_start]);
        ce2.extend_from_slice(&profile_ce_interp[prev_stop..i_start]);
        let fine = arange(profile_dense[i_start], profile_dense[i_stop], step)?;
        tmp.clear();
        interp(&fine, &profile_dense[i_start..i_stop], &profile_ce_interp[i_start..i_stop], tmp)?;
        dense2.extend_from_slice(&fine);
        ce2.extend_from_slice(tmp);
        prev_stop = i_stop;
    }
    dense2.extend_from_slice(&profile_dense[prev_stop..]);
    ce2.extend_from_slice(&profile_ce_interp[prev_stop..]);
    Ok(true)
}

struct Model {
    amplitude: f64,
    t0_pos: f64,
    freq_pos: f64,
    exp_pos: f64,
    t0_neg: f64,
    freq_neg: f64,
    exp_neg: f64,
    norm: f64,
}

/// `_integrate_vector_potential`
fn integrate(x: &[f64; 3], z: &[f64], profile_ce: &[f64], tobs: f64, xn: f64, m: &Model) -> [f64; 3] {
    let mut vp = [0.0; 3];
    let mut f_prev = [0.0; 3];
    for i in 0..z.len() {
        let r = ((x[0] * x[0]) + (x[1] * x[1]) + (x[2] - z[i]) * (x[2] - z[i])).sqrt();
        let tt = -(z[i] - (C * tobs - xn * r)) / C;
        let mut f_p = 0.0;
        if tt < 20.0 * NS && tt > -20.0 * NS {
            let att = tt.abs();
            f_p = if tt > 0.0 {
                m.amplitude * ((-att / m.t0_pos).exp() + (1.0 + m.freq_pos * att).powf(m.exp_pos)) * m.norm
            } else {
                m.amplitude * ((-att / m.t0_neg).exp() + (1.0 + m.freq_neg * att).powf(m.exp_neg)) * m.norm
            };
        }
        let u_x = x[0] / r;
        let u_y = x[1] / r;
        let u_z = (x[2] - z[i]) / r;
        let weight = -profile_ce[i] * f_p / r;
        let f_cur = [u_x * u_z * weight, u_y * u_z * weight, -(u_x * u_x + u_y * u_y) * weight];
        if i > 0 {
            let dz = z[i] - z[i - 1];
            for k in 0..3 {
                vp[k] += 0.5 * dz * (f_prev[k] + f_cur[k]);
            }
        }
        f_prev = f_cur;
    }
    vp
}

/// Computes the vector potential for the observer times `ttt[first]`, `ttt[first + stride]`, ...
/// and returns the non-zero ones as (index, value).
fn time_loop(p: &Prepared, r: &[f64], tt_base_min: f64, tt_base_max: f64, t_offset: f64, xn: f64,
             interp_factor2: f64, m: &Model, first: usize, stride: usize) -> Result<Vec<(usize, [f64; 3])>> {
    let n_z = p.length.len();
    let mut tt = vec![0.0; n_z];
    let (mut indices, mut dense2, mut ce2, mut tmp, mut z2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut out = Vec::new();
    for it in (first..p.ttt.len()).step_by(stride) {
        let tobs = p.ttt[it] + t_offset;
        if tobs + tt_base_min > 21.0 * NS || tobs + tt_base_max < -21.0 * NS {
            continue;
        }
        let mut any_in_window = false;
        for i in 0..n_z {
            tt[i] = -(p.length[i] - (C * tobs - xn * r[i])) / C;
            if tt[i] < 20.0 * NS && tt[i] > -20.0 * NS {
                any_in_window = true;
            }
        }
        if !any_in_window {
            continue;
        }
        let refined = refine(&tt, &p.profile_dense, &p.profile_ce_interp, interp_factor2,
                             &mut indices, &mut dense2, &mut ce2, &mut tmp)?;
        let vp = if refined {
            z2.clear();
            z2.extend(dense2.iter().map(|&v| v / RHO));
            integrate(&p.x, &z2, &ce2, tobs, xn, m)
        } else {
            integrate(&p.x, &p.length, &p.profile_ce_interp, tobs, xn, m)
        };
        out.push((it, vp));
    }
    Ok(out)
}

/// Number of threads: environment variable ``NURADIOMC_ARZ_THREADS`` (default 1)
fn n_threads() -> usize {
    std::env::var("NURADIOMC_ARZ_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(1)
}

#[allow(clippy::too_many_arguments)]
fn vector_potential(shower_energy: f64, theta: f64, n: i64, dt: f64, profile_depth: &[f64], profile_ce: &[f64],
                    af: f64, freq_pos: f64, freq_neg: f64, exp_pos: f64, exp_neg: f64, t0_pos: f64, t0_neg: f64,
                    shower_type: &str, n_index: f64, distance: f64, interp_factor: f64, interp_factor2: f64,
                    shift_for_xmax: bool, mut em_factor: f64) -> Result<(usize, Vec<f64>)> {
    if shower_type != "HAD" {
        em_factor = 1.0;
    }
    if shower_type == "TAU" {
        return Err(Error::NotImplemented("Tau showers are not yet implemented".into()));
    }
    if shower_type != "HAD" && shower_type != "EM" {
        return Err(Error::NotImplemented(format!("showers of type {shower_type} are not implemented. Use 'HAD', 'EM'")));
    }
    let p = prepare(n, dt, theta, profile_depth, profile_ce, distance, interp_factor, shift_for_xmax)?;
    let n_t = p.ttt.len();
    let xn = n_index;
    let factor = -XMU / (4.0 * std::f64::consts::PI);
    let fc = 4.0 * std::f64::consts::PI / (XMU * (1.0 / n_index).acos().sin());
    let m = Model {
        amplitude: af * shower_energy / TEV,
        t0_pos, freq_pos, exp_pos, t0_neg, freq_neg, exp_neg,
        norm: fc / p.xntot * em_factor,
    };

    let x = &p.x;
    let r: Vec<f64> = p.length.iter()
        .map(|&l| ((x[0] * x[0]) + (x[1] * x[1]) + (x[2] - l) * (x[2] - l)).sqrt()).collect();
    let tt_base: Vec<f64> = p.length.iter().zip(&r).map(|(&l, &ri)| -(l + xn * ri) / C).collect();
    let (tt_base_min, tt_base_max) = np_minmax(&tt_base);
    let t_offset = ((x[0] * x[0]) + (x[1] * x[1]) + (x[2] * x[2])).sqrt() / C * xn;

    let mut vp = vec![0.0; 3 * n_t];
    let threads = n_threads().min(n_t.max(1));
    let results = if threads <= 1 {
        vec![time_loop(&p, &r, tt_base_min, tt_base_max, t_offset, xn, interp_factor2, &m, 0, 1)?]
    } else {
        // Each observer time is computed independently (same operations in the same order), so the result
        // does not depend on the number of threads. Thread k takes the times k, k + threads, ...: the times
        // that need the most work (close to the Cherenkov time) are adjacent and get spread over all threads.
        std::thread::scope(|s| -> Result<Vec<_>> {
            let handles: Vec<_> = (0..threads).map(|k| {
                let (p, r, m) = (&p, &r, &m);
                s.spawn(move || time_loop(p, r, tt_base_min, tt_base_max, t_offset, xn, interp_factor2, m, k, threads))
            }).collect();
            handles.into_iter().map(|h| h.join().expect("thread panicked")).collect()
        })?
    };
    for (it, v) in results.into_iter().flatten() {
        vp[3 * it..3 * it + 3].copy_from_slice(&v);
    }
    for v in vp.iter_mut() {
        *v *= factor;
    }
    Ok((n_t, vp))
}

fn to_f64_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(a);
    }
    let np = py.import("numpy")?;
    np.call_method1("ascontiguousarray", (obj, "float64"))?.extract::<PyReadonlyArray1<f64>>().map_err(Into::into)
}

#[pyfunction]
#[pyo3(signature = (shower_energy, theta, N, dt, profile_depth, profile_ce, Af, freq_pos, freq_neg, exp_pos, exp_neg, t0_pos, t0_neg, shower_type = None, n_index = None, distance = None, interp_factor = None, interp_factor2 = None, shift_for_xmax = None, em_factor = None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn _get_vector_potential_loops<'py>(
    py: Python<'py>, shower_energy: f64, theta: f64, N: i64, dt: f64,
    profile_depth: &Bound<'py, PyAny>, profile_ce: &Bound<'py, PyAny>,
    Af: f64, freq_pos: f64, freq_neg: f64, exp_pos: f64, exp_neg: f64, t0_pos: f64, t0_neg: f64,
    shower_type: Option<&Bound<'py, PyAny>>, n_index: Option<f64>, distance: Option<f64>,
    interp_factor: Option<f64>, interp_factor2: Option<f64>, shift_for_xmax: Option<bool>, em_factor: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shower_type: String = match shower_type {
        None => "HAD".into(),
        Some(s) => match s.extract::<String>() {
            Ok(s) => s,
            Err(_) => {
                // python: "showers of type " + shower_type raises a TypeError (after the "HAD"/"TAU" checks)
                return Err(PyTypeError::new_err(format!(
                    "can only concatenate str (not \"{}\") to str", s.get_type().name()?)));
            }
        },
    };
    let depth = to_f64_array(py, profile_depth)?;
    let ce = to_f64_array(py, profile_ce)?;
    let (depth, ce) = (depth.as_slice()?, ce.as_slice()?);
    let (n_t, vp) = py.detach(|| vector_potential(
        shower_energy, theta, N, dt, depth, ce, Af, freq_pos, freq_neg, exp_pos, exp_neg, t0_pos, t0_neg,
        &shower_type, n_index.unwrap_or(1.78), distance.unwrap_or(1.0), interp_factor.unwrap_or(1.0),
        interp_factor2.unwrap_or(100.0), shift_for_xmax.unwrap_or(false), em_factor.unwrap_or(1.0)))?;
    let arr = numpy::ndarray::Array2::from_shape_vec((n_t, 3), vp).expect("shape");
    Ok(PyArray2::from_owned_array(py, arr))
}

#[pymodule]
fn _arz_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_get_vector_potential_loops, m)?)?;
    Ok(())
}
