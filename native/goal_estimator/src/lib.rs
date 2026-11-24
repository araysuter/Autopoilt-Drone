//! Causal simulator odometry in launch-heading forward/left/up coordinates.
mod ground_aided;
type V = [f64; 3];
type M = [V; 3];
const ZERO: V = [0.; 3];
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, s: f64) -> V {
    a.map(|x| x * s)
}
fn dot(a: V, b: V) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn mv(m: M, v: V) -> V {
    m.map(|row| dot(row, v))
}
fn tr(m: M) -> M {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}
fn mm(a: M, b: M) -> M {
    tr(tr(b).map(|v| mv(a, v)))
}
fn rotation([r, p, y]: V) -> M {
    let (sr, cr) = r.sin_cos();
    let (sp, cp) = p.sin_cos();
    let (sy, cy) = y.sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

struct Sample {
    dt: f64,
    visual: V,
    inertial: V,
}
struct Segment {
    lineage: i64,
    time: f64,
    last: f64,
    origin: V,
    offset: V,
    position: V,
    velocity: V,
    axes: M,
    samples: Vec<Sample>,
    scale: Option<f64>,
    last_fix: Option<(f64, V)>,
}
pub struct Estimator {
    target: V,
    mount: M,
    lever: V,
    angles: V,
    position: V,
    velocity: V,
    start: Option<f64>,
    last: f64,
    fix: Option<f64>,
    segment: Option<Segment>,
    aligned: bool,
    anchor_reliable: bool,
}
impl Estimator {
    fn new(target: V, pitch: f64, lever: V) -> Self {
        let (s, c) = pitch.to_radians().sin_cos();
        Self {
            target,
            mount: [[0., s, c], [-1., 0., 0.], [0., -c, s]],
            lever,
            angles: ZERO,
            position: ZERO,
            velocity: ZERO,
            start: None,
            last: 0.,
            fix: None,
            segment: None,
            aligned: false,
            anchor_reliable: true,
        }
    }
    fn update(&mut self, t: f64, imu: &[f64], pose: Option<(V, M)>, lineage: i64) -> [f64; 4] {
        let first = self.start.is_none();
        let start = *self.start.get_or_insert(t);
        let dt = if first { 0. } else { t - self.last };
        self.last = t;
        if first {
            self.angles = [imu[3], imu[4], 0.];
        }
        // The simulator supplies gravity-referenced filtered tilt. Unchecked gyro-only
        // tilt drift would leak gravity into horizontal acceleration.
        let (sr, cr) = imu[3].sin_cos();
        self.angles = [
            imu[3],
            imu[4],
            self.angles[2] + dt * (sr * imu[6] + cr * imu[7]) / imu[4].cos().max(0.2),
        ];
        let attitude = rotation(self.angles);
        if let Some((origin, rot)) = pose {
            let fresh = self
                .segment
                .as_ref()
                .map_or(true, |s| s.lineage != lineage || t - s.last > 0.25);
            if fresh {
                self.segment = Some(Segment {
                    lineage,
                    time: t,
                    last: t,
                    origin,
                    offset: mv(attitude, self.lever),
                    position: self.position,
                    velocity: self.velocity,
                    axes: mm(mm(attitude, self.mount), tr(rot)),
                    samples: Vec::new(),
                    scale: None,
                    last_fix: None,
                });
                // Scale cannot reconstruct launch-to-first-fix motion after a long blind interval.
                self.anchor_reliable &= t - self.fix.unwrap_or(start) <= 0.6;
                self.fix = None;
            }
        }
        let accel = sub(mv(attitude, [imu[0], imu[1], imu[2]]), [0., 0., 9.8]);
        self.position = add(
            self.position,
            add(mul(self.velocity, dt), mul(accel, 0.5 * dt * dt)),
        );
        self.velocity = add(self.velocity, mul(accel, dt));
        // Reject solutions inconsistent with the simulator's bounded motion envelope.
        let speed = dot(self.velocity, self.velocity).sqrt();
        if speed > 2.5 {
            self.velocity = mul(self.velocity, 2.5 / speed);
        }
        if let (Some((camera, _)), Some(s)) = (pose, self.segment.as_mut()) {
            s.last = t;
            let age = t - s.time;
            let visual = mv(s.axes, sub(camera, s.origin));
            let lever_delta = sub(mv(attitude, self.lever), s.offset);
            if age == 0. {
                s.position = self.position;
                s.velocity = self.velocity;
            }
            if age > 0. && s.scale.is_none() {
                let inertial = add(
                    sub(sub(self.position, s.position), mul(s.velocity, age)),
                    lever_delta,
                );
                s.samples.push(Sample {
                    dt: age,
                    visual,
                    inertial,
                });
                // Scale and unknown initial velocity are jointly observable only with excitation.
                // Eliminate the velocity nuisance term by projecting out time from both tracks.
                if s.samples.len() >= 12 && s.samples.len() % 4 == 0 {
                    if let Some((scale, dv)) = calibrate(&s.samples) {
                        let initial_velocity = add(s.velocity, dv);
                        if dot(initial_velocity, initial_velocity) > 6.25 || dot(dv, dv) > 6.25 {
                            s.last = t - 1.;
                        } else {
                            s.scale = Some(scale);
                            if !self.aligned {
                                s.position = add(s.position, mul(dv, s.time - start));
                                self.aligned = true;
                            }
                            self.velocity = add(self.velocity, dv);
                            s.samples.clear();
                        }
                    }
                }
                if s.samples.len() >= 160 {
                    // Start a new bounded calibration window on the next valid visual frame.
                    s.last = t - 1.;
                }
            }
            if let Some(scale) = s.scale {
                let measured = add(s.position, sub(mul(visual, scale), lever_delta));
                let innovation = sub(measured, self.position);
                let plausible_speed = s.last_fix.map_or(true, |(old, point)| {
                    let delta = sub(measured, point);
                    dot(delta, delta).sqrt() <= 2.5 * (t - old) + 0.05
                });
                if plausible_speed && (s.last_fix.is_none() || dot(innovation, innovation) < 0.09) {
                    if let Some((old_t, old_pos)) = s.last_fix {
                        if t - old_t >= 0.2 {
                            let speed = mul(sub(measured, old_pos), 1. / (t - old_t));
                            self.velocity = add(mul(self.velocity, 0.7), mul(speed, 0.3));
                            s.last_fix = Some((t, measured));
                        }
                    } else {
                        s.last_fix = Some((t, measured));
                    }
                    self.position = measured;
                    if self.anchor_reliable {
                        self.fix = Some(t);
                    }
                } else {
                    s.last = t - 1.;
                    self.fix = None;
                }
            }
        }
        if !first && (pose.is_none() || self.fix != Some(t)) {
            return [0.; 4];
        }
        let remain = mv(
            tr(rotation([0., 0., self.angles[2]])),
            sub(self.target, self.position),
        );
        [remain[0], remain[1], remain[2], 1.]
    }
}
fn calibrate(samples: &[Sample]) -> Option<(f64, V)> {
    let tt: f64 = samples.iter().map(|v| v.dt * v.dt).sum();
    let slope = |visual: bool| {
        mul(
            samples.iter().fold(ZERO, |a, v| {
                add(a, mul(if visual { v.visual } else { v.inertial }, v.dt))
            }),
            1. / tt,
        )
    };
    let vs = slope(true);
    let is = slope(false);
    let (mut vv, mut iv, mut ii) = (0., 0., 0.);
    for v in samples {
        let x = sub(v.visual, mul(vs, v.dt));
        let y = sub(v.inertial, mul(is, v.dt));
        vv += dot(x, x);
        iv += dot(x, y);
        ii += dot(y, y);
    }
    let scale = iv / vv;
    if !(ii / samples.len() as f64 > 0.0004
        && iv > 0.
        && iv * iv > 0.92 * vv * ii
        && scale.is_finite())
    {
        return None;
    }
    Some((scale, sub(mul(vs, scale), is)))
}

// The Python wrapper owns one opaque handle and supplies fixed-size contiguous f64 buffers.
#[no_mangle]
pub unsafe extern "C" fn goal_new(
    goal: *const f64,
    pitch: f64,
    lever: *const f64,
) -> *mut Estimator {
    Box::into_raw(Box::new(Estimator::new(
        *(goal as *const V),
        pitch,
        *(lever as *const V),
    )))
}
#[no_mangle]
pub unsafe extern "C" fn goal_free(handle: *mut Estimator) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
#[no_mangle]
pub unsafe extern "C" fn goal_update(
    handle: *mut Estimator,
    t: f64,
    imu: *const f64,
    pose: *const f64,
    lineage: i64,
    out: *mut f64,
) {
    let pose = if pose.is_null() {
        None
    } else {
        Some((*(pose as *const V), *(pose.add(3) as *const M)))
    };
    let result = (*handle).update(t, std::slice::from_raw_parts(imu, 8), pose, lineage);
    std::ptr::copy_nonoverlapping(result.as_ptr(), out, 4);
}

/// A metric odometry provider registers its own translation and yaw to launch.
/// No Stella coordinates or unobserved scale factor are consumed by this path.
#[no_mangle]
pub unsafe extern "C" fn goal_from_metric_pose(
    target: *const f64,
    position: *const f64,
    yaw_since_launch: f64,
    valid: bool,
    out: *mut f64,
) {
    let mut result = [0.; 4];
    if valid {
        let displacement = sub(*(target as *const V), *(position as *const V));
        let current = mv(tr(rotation([0., 0., yaw_since_launch])), displacement);
        result[..3].copy_from_slice(&current);
        result[3] = 1.;
    }
    std::ptr::copy_nonoverlapping(result.as_ptr(), out, 4);
}
