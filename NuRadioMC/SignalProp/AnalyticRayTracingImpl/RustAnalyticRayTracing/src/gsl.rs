//! The GSL algorithms used by the C++ ray tracer, ported from GSL 2.8 (identical in 2.7.1 and 2.9) so that the
//! results agree with the C++ implementation: the secant and Brent root finders (`roots/secant.c`,
//! `roots/brent.c`, `roots/convergence.c`) and the adaptive Gauss-Kronrod integration `gsl_integration_qag`
//! with the 15 point rule (`integration/qag.c`, `qk.c`, `qk15.c`, `qpsrt.c`, `util.c`).
//!
//! GSL: Copyright (C) 1996-2007 Reid Priedhorsky, Brian Gough, GPL-3.0-or-later (as NuRadioMC).

const DBL_EPSILON: f64 = f64::EPSILON;
const DBL_MIN: f64 = f64::MIN_POSITIVE;

/// GSL status codes used here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Success,
    Continue,
    /// invalid argument (GSL_EINVAL)
    Inval,
    /// function value or derivative not finite (GSL_EBADFUNC)
    BadFunc,
    /// derivative is zero (GSL_EZERODIV)
    ZeroDiv,
    /// tolerance cannot be achieved (GSL_EBADTOL)
    BadTol,
    /// roundoff error (GSL_EROUND)
    Round,
    /// bad integrand behaviour (GSL_ESING)
    Sing,
    /// maximum number of subdivisions reached (GSL_EMAXITER)
    MaxIter,
    /// generic failure (GSL_EFAILED)
    Failed,
}

// GSL_MAX_DBL / GSL_MIN_DBL / GSL_MIN are the macros `a > b ? a : b` and `a < b ? a : b` (NaN: b)
fn max_dbl(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

fn min_dbl(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// `gsl_root_test_residual`
pub fn test_residual(f: f64, epsabs: f64) -> Status {
    if epsabs < 0.0 {
        return Status::BadTol;
    }
    if f.abs() < epsabs {
        return Status::Success;
    }
    Status::Continue
}

/// `gsl_root_test_interval`
pub fn test_interval(x_lower: f64, x_upper: f64, epsabs: f64, epsrel: f64) -> Status {
    let abs_lower = x_lower.abs();
    let abs_upper = x_upper.abs();
    if epsrel < 0.0 || epsabs < 0.0 {
        return Status::BadTol;
    }
    if x_lower > x_upper {
        return Status::Inval;
    }
    let min_abs = if (x_lower > 0.0 && x_upper > 0.0) || (x_lower < 0.0 && x_upper < 0.0) {
        min_dbl(abs_lower, abs_upper)
    } else {
        0.0
    };
    let tolerance = epsabs + epsrel * min_abs;
    if (x_upper - x_lower).abs() < tolerance {
        return Status::Success;
    }
    Status::Continue
}

/// `gsl_root_fdfsolver_secant`. `f` is the function, the derivative is only needed for the start
/// value and given to `new` (as by the `fdf` function of the GSL solver).
pub struct Secant {
    pub root: f64,
    f: f64,
    df: f64,
}

impl Secant {
    /// `gsl_root_fdfsolver_set` with the function value `f` and derivative `df` at `root`
    pub fn new(root: f64, f: f64, df: f64) -> Self {
        Secant { root, f, df }
    }

    /// `gsl_root_fdfsolver_iterate`
    pub fn iterate(&mut self, func: &mut impl FnMut(f64) -> f64) -> Status {
        let x = self.root;
        let f = self.f;
        let df = self.df;
        if f == 0.0 {
            return Status::Success;
        }
        if df == 0.0 {
            return Status::ZeroDiv;
        }
        let x_new = x - (f / df);
        let f_new = func(x_new);
        let df_new = df * ((f - f_new) / f);
        self.root = x_new;
        self.f = f_new;
        self.df = df_new;
        if !f_new.is_finite() || !df_new.is_finite() {
            return Status::BadFunc;
        }
        Status::Success
    }
}

/// `gsl_root_fsolver_brent`
pub struct Brent {
    pub root: f64,
    pub x_lower: f64,
    pub x_upper: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    fa: f64,
    fb: f64,
    fc: f64,
}

impl Brent {
    /// `gsl_root_fsolver_set`; an error if the interval is invalid, a function value is not finite or the
    /// function values at the endpoints have the same sign (with the default GSL error handler, which the
    /// C++ ray tracer has active at this point, these abort the program)
    pub fn new(func: &mut impl FnMut(f64) -> f64, x_lower: f64, x_upper: f64) -> Result<Self, Status> {
        if x_lower > x_upper {
            return Err(Status::Inval);
        }
        let f_lower = func(x_lower);
        if !f_lower.is_finite() {
            return Err(Status::BadFunc);
        }
        let f_upper = func(x_upper);
        if !f_upper.is_finite() {
            return Err(Status::BadFunc);
        }
        if (f_lower < 0.0 && f_upper < 0.0) || (f_lower > 0.0 && f_upper > 0.0) {
            return Err(Status::Inval);
        }
        Ok(Brent {
            root: 0.5 * (x_lower + x_upper),
            x_lower,
            x_upper,
            a: x_lower,
            fa: f_lower,
            b: x_upper,
            fb: f_upper,
            c: x_upper,
            fc: f_upper,
            d: x_upper - x_lower,
            e: x_upper - x_lower,
        })
    }

    /// `gsl_root_fsolver_iterate`
    pub fn iterate(&mut self, func: &mut impl FnMut(f64) -> f64) -> Status {
        let mut ac_equal = false;
        let (mut a, mut b, mut c) = (self.a, self.b, self.c);
        let (mut fa, mut fb, mut fc) = (self.fa, self.fb, self.fc);
        let (mut d, mut e) = (self.d, self.e);

        if (fb < 0.0 && fc < 0.0) || (fb > 0.0 && fc > 0.0) {
            ac_equal = true;
            c = a;
            fc = fa;
            d = b - a;
            e = b - a;
        }

        if fc.abs() < fb.abs() {
            ac_equal = true;
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol = 0.5 * DBL_EPSILON * b.abs();
        let m = 0.5 * (c - b);

        if fb == 0.0 {
            self.root = b;
            self.x_lower = b;
            self.x_upper = b;
            return Status::Success;
        }

        if m.abs() <= tol {
            self.root = b;
            if b < c {
                self.x_lower = b;
                self.x_upper = c;
            } else {
                self.x_lower = c;
                self.x_upper = b;
            }
            return Status::Success;
        }

        if e.abs() < tol || fa.abs() <= fb.abs() {
            d = m; // use bisection
            e = m;
        } else {
            // use inverse cubic interpolation
            let mut p;
            let mut q;
            let s = fb / fa;
            if ac_equal {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                let r = fb / fc;
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < min_dbl(3.0 * m * q - (tol * q).abs(), (e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                // interpolation failed, fall back to bisection
                d = m;
                e = m;
            }
        }

        a = b;
        fa = fb;

        if d.abs() > tol {
            b += d;
        } else {
            b += if m > 0.0 { tol } else { -tol };
        }

        fb = func(b);
        if !fb.is_finite() {
            // GSL returns before storing the new state
            return Status::BadFunc;
        }

        self.a = a;
        self.b = b;
        self.c = c;
        self.d = d;
        self.e = e;
        self.fa = fa;
        self.fb = fb;
        self.fc = fc;

        // update the best estimate of the root and bounds on each iteration
        self.root = b;
        if (fb < 0.0 && fc < 0.0) || (fb > 0.0 && fc > 0.0) {
            c = a;
        }
        if b < c {
            self.x_lower = b;
            self.x_upper = c;
        } else {
            self.x_lower = c;
            self.x_upper = b;
        }
        Status::Success
    }
}

// abscissae of the 15-point Kronrod rule (xgk[1], xgk[3], ... are the abscissae of the 7-point Gauss rule)
const XGK: [f64; 8] = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144838258730,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.000000000000000000000000000000000,
];

// weights of the 7-point Gauss rule
const WG: [f64; 4] = [
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
];

// weights of the 15-point Kronrod rule
const WGK: [f64; 8] = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
];

fn rescale_error(err: f64, result_abs: f64, result_asc: f64) -> f64 {
    let mut err = err.abs();
    if result_asc != 0.0 && err != 0.0 {
        let scale = (200.0 * err / result_asc).powf(1.5);
        if scale < 1.0 {
            err = result_asc * scale;
        } else {
            err = result_asc;
        }
    }
    if result_abs > DBL_MIN / (50.0 * DBL_EPSILON) {
        let min_err = 50.0 * DBL_EPSILON * result_abs;
        if min_err > err {
            err = min_err;
        }
    }
    err
}

struct QkResult {
    result: f64,
    abserr: f64,
    resabs: f64,
    resasc: f64,
}

/// `gsl_integration_qk15`
fn qk15(func: &mut impl FnMut(f64) -> f64, a: f64, b: f64) -> QkResult {
    const N: usize = 8;
    let mut fv1 = [0.0; N];
    let mut fv2 = [0.0; N];
    let center = 0.5 * (a + b);
    let half_length = 0.5 * (b - a);
    let abs_half_length = half_length.abs();
    let f_center = func(center);

    let mut result_gauss = 0.0;
    let mut result_kronrod = f_center * WGK[N - 1];
    let mut result_abs = result_kronrod.abs();

    if N % 2 == 0 {
        result_gauss = f_center * WG[N / 2 - 1];
    }

    for j in 0..(N - 1) / 2 {
        let jtw = j * 2 + 1;
        let abscissa = half_length * XGK[jtw];
        let fval1 = func(center - abscissa);
        let fval2 = func(center + abscissa);
        let fsum = fval1 + fval2;
        fv1[jtw] = fval1;
        fv2[jtw] = fval2;
        result_gauss += WG[j] * fsum;
        result_kronrod += WGK[jtw] * fsum;
        result_abs += WGK[jtw] * (fval1.abs() + fval2.abs());
    }

    for j in 0..N / 2 {
        let jtwm1 = j * 2;
        let abscissa = half_length * XGK[jtwm1];
        let fval1 = func(center - abscissa);
        let fval2 = func(center + abscissa);
        fv1[jtwm1] = fval1;
        fv2[jtwm1] = fval2;
        result_kronrod += WGK[jtwm1] * (fval1 + fval2);
        result_abs += WGK[jtwm1] * (fval1.abs() + fval2.abs());
    }

    let mean = result_kronrod * 0.5;
    let mut result_asc = WGK[N - 1] * (f_center - mean).abs();
    for j in 0..N - 1 {
        result_asc += WGK[j] * ((fv1[j] - mean).abs() + (fv2[j] - mean).abs());
    }

    // scale by the width of the integration region
    let err = (result_kronrod - result_gauss) * half_length;
    result_kronrod *= half_length;
    result_abs *= abs_half_length;
    result_asc *= abs_half_length;

    QkResult { result: result_kronrod, abserr: rescale_error(err, result_abs, result_asc), resabs: result_abs, resasc: result_asc }
}

/// `gsl_integration_workspace` (without the bisection levels, which `qag` does not use)
pub struct Workspace {
    limit: usize,
    size: usize,
    nrmax: usize,
    i: usize,
    alist: Vec<f64>,
    blist: Vec<f64>,
    rlist: Vec<f64>,
    elist: Vec<f64>,
    order: Vec<usize>,
}

impl Workspace {
    pub fn new(limit: usize) -> Self {
        let n = limit.max(1);
        Workspace {
            limit: n,
            size: 0,
            nrmax: 0,
            i: 0,
            alist: vec![0.0; n],
            blist: vec![0.0; n],
            rlist: vec![0.0; n],
            elist: vec![0.0; n],
            order: vec![0; n],
        }
    }

    fn initialise(&mut self, a: f64, b: f64) {
        self.size = 0;
        self.nrmax = 0;
        self.i = 0;
        self.alist[0] = a;
        self.blist[0] = b;
        self.rlist[0] = 0.0;
        self.elist[0] = 0.0;
        self.order[0] = 0;
    }

    fn retrieve(&self) -> (f64, f64, f64, f64) {
        let i = self.i;
        (self.alist[i], self.blist[i], self.rlist[i], self.elist[i])
    }

    #[allow(clippy::too_many_arguments)]
    fn update(&mut self, a1: f64, b1: f64, area1: f64, error1: f64, a2: f64, b2: f64, area2: f64, error2: f64) {
        let i_max = self.i;
        let i_new = self.size;
        if error2 > error1 {
            self.alist[i_max] = a2; // blist[i_max] is already == b2
            self.rlist[i_max] = area2;
            self.elist[i_max] = error2;
            self.alist[i_new] = a1;
            self.blist[i_new] = b1;
            self.rlist[i_new] = area1;
            self.elist[i_new] = error1;
        } else {
            self.blist[i_max] = b1; // alist[i_max] is already == a1
            self.rlist[i_max] = area1;
            self.elist[i_max] = error1;
            self.alist[i_new] = a2;
            self.blist[i_new] = b2;
            self.rlist[i_new] = area2;
            self.elist[i_new] = error2;
        }
        self.size += 1;
        self.qpsrt();
    }

    /// maintains the descending ordering of the error estimates (`qpsrt.c`)
    fn qpsrt(&mut self) {
        let last = self.size - 1;
        let limit = self.limit;
        let mut i_nrmax = self.nrmax;
        let mut i_maxerr = self.order[i_nrmax];

        // check whether the list contains more than two error estimates
        if last < 2 {
            self.order[0] = 0;
            self.order[1] = 1;
            self.i = i_maxerr;
            return;
        }

        let errmax = self.elist[i_maxerr];

        // only executed if, due to a difficult integrand, subdivision increased the error estimate
        while i_nrmax > 0 && errmax > self.elist[self.order[i_nrmax - 1]] {
            self.order[i_nrmax] = self.order[i_nrmax - 1];
            i_nrmax -= 1;
        }

        // number of elements in the list to be maintained in descending order
        let top: isize = if last < (limit / 2 + 2) { last as isize } else { (limit - last + 1) as isize };

        // insert errmax by traversing the list top-down
        let mut i = i_nrmax as isize + 1;
        while i < top && errmax < self.elist[self.order[i as usize]] {
            self.order[(i - 1) as usize] = self.order[i as usize];
            i += 1;
        }
        self.order[(i - 1) as usize] = i_maxerr;

        // insert errmin by traversing the list bottom-up
        let errmin = self.elist[last];
        let mut k = top - 1;
        while k > i - 2 && errmin >= self.elist[self.order[k as usize]] {
            self.order[(k + 1) as usize] = self.order[k as usize];
            k -= 1;
        }
        self.order[(k + 1) as usize] = last;

        i_maxerr = self.order[i_nrmax];
        self.i = i_maxerr;
        self.nrmax = i_nrmax;
    }

    fn sum_results(&self) -> f64 {
        let mut result_sum = 0.0;
        for k in 0..self.size {
            result_sum += self.rlist[k];
        }
        result_sum
    }
}

fn subinterval_too_small(a1: f64, a2: f64, b2: f64) -> bool {
    let e = DBL_EPSILON;
    let u = DBL_MIN;
    let tmp = (1.0 + 100.0 * e) * (a2.abs() + 1000.0 * u);
    a1.abs() <= tmp && b2.abs() <= tmp
}

/// `gsl_integration_qag` with the 15 point Gauss-Kronrod rule (`GSL_INTEG_GAUSS15`); returns the status and
/// the result (the absolute error estimate is not needed here)
pub fn qag15(
    func: &mut impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    workspace: &mut Workspace,
) -> (Status, f64) {
    workspace.initialise(a, b);

    if limit > workspace.limit {
        return (Status::Inval, 0.0);
    }
    if epsabs <= 0.0 && (epsrel < 50.0 * DBL_EPSILON || epsrel < 0.5e-28) {
        return (Status::BadTol, 0.0);
    }

    // perform the first integration
    let q0 = qk15(func, a, b);
    workspace.size = 1;
    workspace.rlist[0] = q0.result;
    workspace.elist[0] = q0.abserr;

    // test on accuracy
    let mut tolerance = max_dbl(epsabs, epsrel * q0.result.abs());
    let round_off = 50.0 * DBL_EPSILON * q0.resabs;

    if q0.abserr <= round_off && q0.abserr > tolerance {
        return (Status::Round, q0.result);
    } else if (q0.abserr <= tolerance && q0.abserr != q0.resasc) || q0.abserr == 0.0 {
        return (Status::Success, q0.result);
    } else if limit == 1 {
        return (Status::MaxIter, q0.result);
    }

    let mut area = q0.result;
    let mut errsum = q0.abserr;
    let mut iteration: usize = 1;
    let mut roundoff_type1 = 0;
    let mut roundoff_type2 = 0;
    let mut error_type = 0;

    loop {
        // bisect the subinterval with the largest error estimate
        let (a_i, b_i, r_i, e_i) = workspace.retrieve();
        let a1 = a_i;
        let b1 = 0.5 * (a_i + b_i);
        let a2 = b1;
        let b2 = b_i;

        let q1 = qk15(func, a1, b1);
        let q2 = qk15(func, a2, b2);

        let area12 = q1.result + q2.result;
        let error12 = q1.abserr + q2.abserr;

        errsum += error12 - e_i;
        area += area12 - r_i;

        if q1.resasc != q1.abserr && q2.resasc != q2.abserr {
            let delta = r_i - area12;
            if delta.abs() <= 1.0e-5 * area12.abs() && error12 >= 0.99 * e_i {
                roundoff_type1 += 1;
            }
            if iteration >= 10 && error12 > e_i {
                roundoff_type2 += 1;
            }
        }

        tolerance = max_dbl(epsabs, epsrel * area.abs());

        if errsum > tolerance {
            if roundoff_type1 >= 6 || roundoff_type2 >= 20 {
                error_type = 2; // round off error
            }
            // bad integrand behaviour at a point of the integration range
            if subinterval_too_small(a1, a2, b2) {
                error_type = 3;
            }
        }

        workspace.update(a1, b1, q1.result, q1.abserr, a2, b2, q2.result, q2.abserr);
        iteration += 1;

        if !(iteration < limit && error_type == 0 && errsum > tolerance) {
            break;
        }
    }

    let result = workspace.sum_results();
    let status = if errsum <= tolerance {
        Status::Success
    } else if error_type == 2 {
        Status::Round
    } else if error_type == 3 {
        Status::Sing
    } else if iteration == limit {
        Status::MaxIter
    } else {
        Status::Failed
    };
    (status, result)
}
