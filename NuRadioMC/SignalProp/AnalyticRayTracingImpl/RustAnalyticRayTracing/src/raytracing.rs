//! Analytic ray tracing in an exponential index of refraction profile n(z) = n_ice - delta_n * exp(z / z_0),
//! a port of the C++ ray tracer (`CPPAnalyticRayTracing/analytic_raytracing.cpp`, itself a recast of the python
//! implementation in `single_layer_analytic_raytracer.py`). Only the functions the python ray tracer calls are
//! ported: `find_solutions` and `get_attenuation_along_path`.
//!
//! The arithmetic follows the C++ code operation by operation (`pow(x, 2.)` is `x * x`, which compilers make of
//! it), so that the results agree with the C++ implementation.

use std::cell::RefCell;

use crate::attenuation::get_attenuation_length;
use crate::gsl::{self, Brent, Secant, Status};

thread_local! {
    /// workspace of the integration, reused between calls (the C++ code allocates one per call)
    static WORKSPACE: RefCell<gsl::Workspace> = RefCell::new(gsl::Workspace::new(2000));
}

/// "infinity for all practical purposes"
const INF: f64 = 1e130;

/// Parameters of the exponential index of refraction profile
#[derive(Clone, Copy, Debug)]
pub struct Ice {
    pub n_ice: f64,
    pub delta_n: f64,
    pub z_0: f64,
}

/// A ray tracing solution
#[derive(Clone, Copy, Debug)]
pub struct Solution {
    pub c0: f64,
    pub c1: f64,
    /// 1: direct, 2: refracted, 3: reflected (off the surface)
    pub solution_type: i32,
}

impl Ice {
    #[inline]
    fn get_gamma(&self, z: f64) -> f64 {
        self.delta_n * (z / self.z_0).exp()
    }

    /// turning point (maximum) of the ray tracing path: (gamma, z)
    #[inline]
    fn get_turning_point(&self, c: f64) -> (f64, f64) {
        let b = 2.0 * self.n_ice;
        let gamma2 = b * 0.5 - (0.25 * (b * b) - c).sqrt();
        let z2 = (gamma2 / self.delta_n).ln() * self.z_0;
        (gamma2, z2)
    }

    /// `c` as computed in most C++ functions (`pow(n_ice, 2.) - pow(C0, -2.)`)
    #[inline]
    fn get_c(&self, c0: f64) -> f64 {
        self.n_ice * self.n_ice - c0.powf(-2.0)
    }

    /// turning point, or the surface if the ray reaches it (`z_turn >= 0`)
    #[inline]
    fn get_turning_point_or_surface(&self, c: f64) -> (f64, f64) {
        let (gamma_turn, z_turn) = self.get_turning_point(c);
        if z_turn >= 0.0 {
            // signal is reflected at the surface
            return (self.get_gamma(0.0), 0.0);
        }
        (gamma_turn, z_turn)
    }

    #[inline]
    fn get_y(&self, gamma: f64, c0: f64, c1: f64) -> f64 {
        let n_ice = self.n_ice;
        let b = 2.0 * n_ice;
        let c = n_ice * n_ice - c0.powf(-2.0);
        let root = (gamma * gamma - gamma * b + c).abs();
        let logargument = gamma / (2.0 * c.sqrt() * root.sqrt() - b * gamma + 2.0 * c);
        self.z_0 * 1.0 / (n_ice * n_ice * (c0 * c0) - 1.0).sqrt() * logargument.ln() + c1
    }

    #[inline]
    fn get_y_with_z_mirror(&self, z: f64, c0: f64, c1: f64) -> f64 {
        let c = self.get_c(c0);
        let (gamma_turn, z_turn) = self.get_turning_point_or_surface(c);
        let y_turn = self.get_y(gamma_turn, c0, c1);
        if z < z_turn {
            let gamma = self.get_gamma(z);
            self.get_y(gamma, c0, c1)
        } else {
            let gamma = self.get_gamma(2.0 * z_turn - z);
            2.0 * y_turn - self.get_y(gamma, c0, c1)
        }
    }

    /// y coordinate of the turning point (reflection off the surface or the transition from up- to downgoing)
    fn get_y_turn(&self, c0: f64, x1: &[f64; 2]) -> f64 {
        let n_ice = self.n_ice;
        let c = n_ice * n_ice - 1.0 / (c0 * c0);
        let (mut gamma_turn, mut z_turn) = self.get_turning_point(c);
        if z_turn > 0.0 {
            z_turn = 0.0; // a reflection is just a turning point at z = 0
            gamma_turn = self.get_gamma(z_turn);
        }
        let c1 = x1[0] - self.get_y_with_z_mirror(x1[1], c0, 0.0);
        self.get_y(gamma_turn, c0, c1)
    }

    fn get_c1(&self, pos: &[f64; 2], c0: f64) -> f64 {
        pos[0] - self.get_y_with_z_mirror(pos[1], c0, 0.0)
    }

    fn get_c0_from_log(&self, log_c0: f64) -> f64 {
        log_c0.exp() + 1.0 / self.n_ice
    }

    #[inline]
    fn get_z_unmirrored(&self, z: f64, c0: f64) -> f64 {
        let c = self.get_c(c0);
        let (_, z_turn) = self.get_turning_point_or_surface(c);
        if z > z_turn {
            2.0 * z_turn - z
        } else {
            z
        }
    }

    /// derivative dy(z)/dz
    #[inline]
    fn get_y_diff(&self, z_raw: f64, c0: f64) -> f64 {
        let (n_ice, delta_n, z_0) = (self.n_ice, self.delta_n, self.z_0);
        let b = 2.0 * n_ice;
        let z = self.get_z_unmirrored(z_raw, c0);
        let c = n_ice * n_ice - c0.powf(-2.0);
        let term1 = -c.sqrt() * (z / z_0).exp() * b * delta_n
            + 2.0 * (-b * delta_n * (z / z_0).exp() + delta_n * delta_n * (2.0 * z / z_0).exp() + c).sqrt() * c
            + 2.0 * c.powf(3.0 / 2.0);
        let term2 = 2.0 * c.sqrt() * (-b * delta_n * (z / z_0).exp() + delta_n * delta_n * (2.0 * z / z_0).exp() + c).sqrt()
            - b * delta_n * (z / z_0).exp()
            + 2.0 * c;
        let term3 = -b * delta_n * (z / z_0).exp() + delta_n * delta_n * (2.0 * z / z_0).exp() + c;
        let term4 = n_ice * n_ice * (c0 * c0) - 1.0;
        let mut res = term1 / term2 * 1.0 / term3.sqrt() * 1.0 / term4.sqrt();
        if z != z_raw {
            res *= -1.0;
        }
        res
    }

    /// the mirrored end point, so that y(z) can be used as a continuous function
    fn get_z_mirrored(&self, pos: &[f64; 2], pos2: &[f64; 2], c0: f64) -> [f64; 2] {
        let c = self.get_c(c0);
        let c1 = pos[0] - self.get_y_with_z_mirror(pos[1], c0, 0.0);
        let (gamma_turn, z_turn) = self.get_turning_point_or_surface(c);
        let y_turn = self.get_y(gamma_turn, c0, c1);
        let z_start = pos[1];
        let mut z_stop = pos2[1];
        if y_turn < pos2[0] {
            z_stop = z_start + (z_turn - pos[1]).abs() + (z_turn - pos2[1]).abs();
        }
        [pos2[0], z_stop]
    }

    /// point where the signal is reflected off the bottom of the ice shelf
    fn get_reflection_point(&self, c0: f64, c1: f64, ice_reflection: f64) -> [f64; 2] {
        let n_ice = self.n_ice;
        let c = n_ice * n_ice - 1.0 / (c0 * c0);
        let (_, mut z_turn) = self.get_turning_point(c);
        if z_turn > 0.0 {
            z_turn = 0.0; // a reflection is just a turning point at z = 0
        }
        let z = ice_reflection;
        [self.get_y_with_z_mirror(-z + 2.0 * z_turn, c0, c1), z]
    }

    /// difference in y between the path given by C0 and the end point x2. Changes `x1` if there are
    /// reflections (as the C++ function, which gets x1 as a pointer).
    #[allow(clippy::too_many_arguments)]
    fn get_delta_y(&self, c0: f64, x1: &mut [f64; 2], x2: &[f64; 2], reflection: i32, reflection_case: i32,
                   ice_reflection: f64) -> f64 {
        let lower_bound = 1.0 / self.n_ice;
        let upper_bound = INF;
        if c0 < lower_bound || c0 > upper_bound {
            return INF;
        }
        let c = self.get_c(c0);

        // two cases: 1) the rays start rising (default), 2) the rays start decreasing -> start at the position
        // left of the start point that has rising rays that go through x1
        if reflection > 0 && reflection_case == 2 {
            let y_turn = self.get_y_turn(c0, x1);
            let dy = y_turn - x1[0];
            x1[0] = x1[0] - 2.0 * dy;
        }

        for _ in 0..reflection {
            // reflections at the bottom layer: calculate the reflection point and start the ray tracing from there
            let c1 = x1[0] - self.get_y_with_z_mirror(x1[1], c0, 0.0);
            *x1 = self.get_reflection_point(c0, c1, ice_reflection);
        }

        let c1 = x1[0] - self.get_y_with_z_mirror(x1[1], c0, 0.0);

        // three cases to reach x2: 1) direct ray (before the turning point), 2) refracted ray (after the
        // turning point but not touching the surface), 3) reflected ray (after the ray reaches the surface)
        let (mut gamma_turn, mut z_turn) = self.get_turning_point(c);
        if z_turn > 0.0 {
            z_turn = 0.0; // a reflection is just a turning point at z = 0, i.e. cases 2 and 3 are the same
            gamma_turn = self.get_gamma(z_turn);
        }
        let y_turn = self.get_y(gamma_turn, c0, c1);
        if z_turn < x2[1] {
            // turning point is deeper than x2, can't reach the target. Return a smooth function of C0
            // that has the solutions as the only minima.
            let dz = z_turn - x2[1];
            let dy = y_turn - x2[0];
            return -((dz * dz + dy * dy).powf(0.5) + 10.0 * (z_turn - x2[1]).abs());
        }
        if y_turn > x2[0] {
            // direct ray
            let y2_fit = self.get_y(self.get_gamma(x2[1]), c0, c1);
            x2[0] - y2_fit
        } else {
            // transform the coordinates to the mirrored part of the function
            let gamma = self.get_gamma(x2[1]);
            let y2_raw = self.get_y(gamma, c0, c1);
            let y2_fit = 2.0 * y_turn - y2_raw;
            let diff = x2[0] - y2_fit;
            -1.0 * diff
        }
    }

    /// 1: direct, 2: refracted, 3: reflected
    fn determine_solution_type(&self, x1: &[f64; 2], x2: &[f64; 2], c0: f64) -> i32 {
        let c = self.get_c(c0);
        let c1 = x1[0] - self.get_y_with_z_mirror(x1[1], c0, 0.0);
        let (gamma_turn, z_turn) = self.get_turning_point_or_surface(c);
        let y_turn = self.get_y(gamma_turn, c0, c1);
        if x2[0] < y_turn {
            1
        } else if (z_turn - 0.0).abs() < 1e-6 {
            3
        } else {
            2
        }
    }

    /// path between x1 and x2 (if C0 is a solution) at `n_points` equidistant depths: (y, z)
    fn get_path(&self, x1: &[f64; 2], x2: &[f64; 2], c0: f64, n_points: usize) -> (Vec<f64>, Vec<f64>) {
        let c = self.get_c(c0);
        let c1 = x1[0] - self.get_y_with_z_mirror(x1[1], c0, 0.0);
        let (gamma_turn, z_turn) = self.get_turning_point_or_surface(c);
        let y_turn = self.get_y(gamma_turn, c0, c1);
        let zstart = x1[1];
        let zstop = self.get_z_mirrored(x1, x2, c0)[1];
        let step_size = (zstop - zstart) / (n_points as f64 - 1.0);
        let mut ys = Vec::with_capacity(n_points);
        let mut zs = Vec::with_capacity(n_points);
        for i in 0..n_points {
            let z = zstart + i as f64 * step_size;
            if z < z_turn {
                ys.push(self.get_y(self.get_gamma(z), c0, c1));
                zs.push(z);
            } else {
                ys.push(2.0 * y_turn - self.get_y(self.get_gamma(2.0 * z_turn - z), c0, c1));
                zs.push(2.0 * z_turn - z);
            }
        }
        (ys, zs)
    }
}

/// Inputs of the objective functions of the root finding
struct Problem {
    ice: Ice,
    x1: [f64; 2],
    x2: [f64; 2],
    reflection: i32,
    reflection_case: i32,
    ice_reflection: f64,
}

impl Problem {
    fn delta_y(&self, c0: f64, x1: &mut [f64; 2]) -> f64 {
        self.ice.get_delta_y(c0, x1, &self.x2, self.reflection, self.reflection_case, self.ice_reflection)
    }

    /// signed distance in y between the path and x2 (`obj_delta_y`)
    fn obj_delta_y(&self, log_c0: f64) -> f64 {
        let mut x1 = self.x1;
        self.delta_y(self.ice.get_c0_from_log(log_c0), &mut x1)
    }

    /// squared distance (`obj_delta_y_square`)
    fn obj_delta_y_square(&self, log_c0: f64) -> f64 {
        let d = self.obj_delta_y(log_c0);
        d * d
    }

    /// squared distance and its finite difference derivative with respect to C0 (`obj_delta_y_square_fdf`).
    /// As in the C++ function, the three evaluations share x1, i.e. with reflections the later ones start from
    /// the reflection point of the earlier one (evaluated from left to right, as clang does).
    fn obj_delta_y_square_fdf(&self, log_c0: f64) -> (f64, f64) {
        let mut x1 = self.x1;
        let c0 = self.ice.get_c0_from_log(log_c0);
        let increment_size = c0 / 10000.0;
        let y = self.delta_y(c0, &mut x1);
        let d_plus = self.delta_y(c0 + increment_size, &mut x1);
        let d = self.delta_y(c0, &mut x1);
        (y * y, (d_plus * d_plus - d * d) / increment_size)
    }

    fn solution(&self, log_c0: f64) -> Solution {
        let c0 = self.ice.get_c0_from_log(log_c0);
        Solution {
            c0,
            c1: self.ice.get_c1(&self.x1, c0),
            solution_type: self.ice.determine_solution_type(&self.x1, &self.x2, c0),
        }
    }

    /// Brent root finding of `obj_delta_y` between `start` and `stop`, as for the second and third solution in
    /// the C++ function. If the C++ code would abort (GSL error with the default error handler), no root is found.
    fn find_root_brent(&self, start: f64, stop: f64, max_iter: i32, precision_fit: f64) -> Option<f64> {
        let mut f = |x: f64| self.obj_delta_y(x);
        let mut solver = Brent::new(&mut f, start, stop).ok()?;
        let mut iter = 0;
        loop {
            iter += 1;
            // as in the C++ code, the status of the iteration is not used (a non-finite function value leaves
            // the solver unchanged)
            let _ = solver.iterate(&mut f);
            let status = gsl::test_interval(solver.x_lower, solver.x_upper, 0.0, precision_fit);
            if status == Status::Success {
                return Some(solver.root);
            }
            if !(status == Status::Continue && iter < max_iter) {
                return None;
            }
        }
    }
}

/// All ray tracing solutions between x1 and x2 = (y, z); x2 must be above and to the right of x1.
/// Unsorted, in the order the C++ function finds them.
#[allow(clippy::too_many_arguments)]
pub fn find_solutions(x1: [f64; 2], x2: [f64; 2], ice: Ice, reflection: i32, reflection_case: i32,
                      ice_reflection: f64) -> Vec<Solution> {
    let problem = Problem { ice, x1, x2, reflection, reflection_case, ice_reflection };
    let mut results = Vec::new();

    // first root: secant method from several start values
    let max_iter = 200;
    let precision_fit = 1e-9;
    let mut found_root_1 = false;
    let mut root_1 = -10000000.0;
    let mut num_badfunc_tries = 0;
    let max_badfunc_tries = 100;

    // We have to guess the location of the first root (if it exists at all) and try several start values.
    // The most difficult regions of parameter space are (1) vertices that are mostly sideways from the receiver
    // and (2) within ~100 m of the receiver (https://github.com/nu-radio/NuRadioMC/issues/286).
    let mut x_guess_start_ic = 3.0;
    let x_guess_stop_ic = -2.0;
    let mut step_size = 1.0;

    let start_depth = x1[1];
    let horz_distance = (x2[0] - x1[0]).abs();
    let vert_dist = (x2[1] - x1[1]).abs();
    let total_dist = ((x1[0] - x2[0]) * (x1[0] - x2[0]) + (x1[1] - x2[1]) * (x1[1] - x2[1])).sqrt();

    // first trouble region: vertices mostly horizontal from the receiver
    if vert_dist.abs() < start_depth.abs() / 100.0 && horz_distance.abs() < start_depth.abs() / 5.0 {
        x_guess_start_ic = 10.0;
        step_size = 0.25;
    }
    // second trouble region: vertices very close to the receiver
    if total_dist < 100.0 {
        x_guess_start_ic = 10.0;
        step_size = 0.25;
    }

    let mut f_square = |x: f64| problem.obj_delta_y_square(x);
    let mut iter = 0;
    let mut x_guess_start = x_guess_start_ic;
    while x_guess_start > x_guess_stop_ic {
        if found_root_1 {
            break;
        }
        let mut x_guess = x_guess_start;
        let (f, df) = problem.obj_delta_y_square_fdf(x_guess);
        let mut solver = Secant::new(x_guess, f, df);
        loop {
            iter += 1;
            let status = if solver.iterate(&mut f_square) == Status::BadFunc {
                // the function blew up: skip, but continue
                num_badfunc_tries += 1;
                Status::Continue
            } else {
                // the residual is tested at the previous estimate
                root_1 = x_guess;
                x_guess = solver.root;
                let status = gsl::test_residual(problem.obj_delta_y_square(root_1), precision_fit);
                if status == Status::Success {
                    found_root_1 = true;
                }
                status
            };
            if !(status == Status::Continue && iter < max_iter && num_badfunc_tries < max_badfunc_tries) {
                break;
            }
        }
        if !found_root_1 {
            num_badfunc_tries = 0;
            iter = 0;
        }
        x_guess_start -= step_size;
    }

    if !found_root_1 {
        return results;
    }
    results.push(problem.solution(root_1));

    // second root: a solution with a larger log(C0)
    let start = root_1 + 0.0001;
    let stop = 100.0;
    if problem.obj_delta_y(start).is_sign_negative() != problem.obj_delta_y(stop).is_sign_negative() {
        if let Some(root_2) = problem.find_root_brent(start, stop, max_iter, precision_fit) {
            results.push(problem.solution(root_2));
        }
    }

    // third root: a solution with a smaller log(C0)
    let stop = root_1 - 0.0001;
    let start = -100.0;
    if problem.obj_delta_y(start).is_sign_negative() != problem.obj_delta_y(stop).is_sign_negative() {
        if let Some(root_3) = problem.find_root_brent(start, stop, max_iter, precision_fit) {
            results.push(problem.solution(root_3));
        }
    }

    results
}

/// Attenuation factor exp(-int ds / L) along the path of the solution `c0` from x1 to x2 at `frequency`.
/// NaN if the integration does not reach the precision (as the C++ function). `model` must be known.
#[allow(clippy::too_many_arguments)]
pub fn get_attenuation_along_path(pos: &[f64; 2], pos2: &[f64; 2], c0: f64, frequency: f64, ice: &Ice,
                                  model: i32) -> f64 {
    // optimized calculation for GL3
    if model == 5 {
        let attenuation_integral = get_attenuation_integral_gl3(pos, pos2, c0, frequency, ice);
        return (-1.0 * attenuation_integral).exp();
    }

    let x2_mirrored = ice.get_z_mirrored(pos, pos2, c0);
    let mut dt_freq = |t: f64| {
        let z = ice.get_z_unmirrored(t, c0);
        let dy = ice.get_y_diff(t, c0);
        (dy * dy + 1.0).sqrt() / get_attenuation_length(z, frequency, model)
    };

    let epsabs = 0.0; // only the relative error
    let mut epsrel: f64 = 1.0e-7; // small initial relative error
    let max_epsrel: f64 = 1.0e-5; // maximum accepted relative error
    let max_badfunc_tries = 5;
    let mut num_badfunc_tries = 0;
    let delta_epsrel = (max_epsrel.log10() - epsrel.log10()) / max_badfunc_tries as f64;

    // adaptive relative error: if the integration fails, increase the tolerated relative error in 5
    // logarithmic steps up to 1e-5; if that is not reached either, return NaN
    let (mut status, mut result);
    loop {
        (status, result) = WORKSPACE.with_borrow_mut(|workspace| {
            gsl::qag15(&mut dt_freq, pos[1], x2_mirrored[1], epsabs, epsrel, 2000, workspace)
        });
        if num_badfunc_tries == max_badfunc_tries {
            break;
        }
        if status != Status::Success {
            status = Status::Continue;
            epsrel = 10f64.powf(epsrel.log10() + delta_epsrel);
            num_badfunc_tries += 1;
        }
        if !(status == Status::Continue && num_badfunc_tries <= max_badfunc_tries) {
            break;
        }
    }

    if status == Status::Success {
        (-1.0 * result).exp()
    } else {
        f64::NAN
    }
}

/// attenuation integral for GL3 as a sum over 5 m steps in depth
fn get_attenuation_integral_gl3(pos: &[f64; 2], pos2: &[f64; 2], c0: f64, frequency: f64, ice: &Ice) -> f64 {
    let step_size = 5.0;
    let pos2_mirrored = ice.get_z_mirrored(pos, pos2, c0);
    // as the C++ int conversion (truncation; NaN gives 0 here)
    let n_points = ((pos[1] - pos2_mirrored[1]).abs() / step_size + 1.0) as usize;
    if n_points < 2 {
        return 0.0;
    }
    let (xx, zz) = ice.get_path(pos, pos2, c0, n_points);

    let mut attenuation_integral = 0.0;
    for i in 0..n_points - 1 {
        let delta_x = xx[i] - xx[i + 1];
        let delta_z = zz[i] - zz[i + 1];
        let segment_length = (delta_x * delta_x + delta_z * delta_z).sqrt();
        attenuation_integral = attenuation_integral + segment_length / get_attenuation_length(zz[i], frequency, 5);
    }
    attenuation_integral
}
