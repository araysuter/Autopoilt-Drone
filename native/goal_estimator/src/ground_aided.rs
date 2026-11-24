//! Register monocular Stella camera poses to independent, concurrent floor odometry.
//! Each map starts with a fresh similarity transform and a new scale fit.
use super::{add, dot, mm, mul, mv, rotation, sub, tr, M, V};
use std::collections::VecDeque;

const MIN_BASELINE_M: f64 = 0.35;
const MAX_GROUND_OUTAGE_S: f64 = 0.75;
const MAX_STELLA_GAP_S: f64 = 0.15;
const MAX_INNOVATION_M: f64 = 0.25;
const MAX_ATTITUDE_DISAGREEMENT_RAD: f64 = 0.2;

#[derive(Clone, Copy)]
struct MetricPose {
    position: V,
    yaw: f64,
}
#[derive(Clone, Copy)]
struct VisualPose {
    center: V,
    rotation: M,
    lineage: i64,
}
struct Registration {
    lineage: i64,
    map_origin: V,
    launch_camera_origin: V,
    map_to_launch: M,
    pairs: VecDeque<(V, V)>,
    scale: Option<f64>,
    last_time: f64,
    last_ground: f64,
    last_metric: Option<V>,
}

fn norm(v: V) -> f64 {
    dot(v, v).sqrt()
}
impl Registration {
    fn new(t: f64, visual: VisualPose, ground: MetricPose, tilt: V, mount: M, lever: V) -> Self {
        let body = rotation([tilt[0], tilt[1], ground.yaw]);
        Self {
            lineage: visual.lineage,
            map_origin: visual.center,
            launch_camera_origin: add(ground.position, mv(body, lever)),
            map_to_launch: mm(mm(body, mount), tr(visual.rotation)),
            pairs: VecDeque::new(),
            scale: None,
            last_time: t,
            last_ground: t,
            last_metric: None,
        }
    }
    fn observe_scale(&mut self, visual_delta: V, ground_delta: V) {
        if self.pairs.len() == 120 {
            self.pairs.pop_front();
        }
        self.pairs.push_back((visual_delta, ground_delta));
        if self.scale.is_some() || self.pairs.len() < 8 {
            return;
        }
        // Fit one positive length scale with origin and 3D axes anchored independently.
        let mut xx = 0.;
        let mut xy = 0.;
        let mut yy = 0.;
        let mut longest: f64 = 0.;
        for &(x, y) in &self.pairs {
            xx += dot(x, x);
            xy += dot(x, y);
            yy += dot(y, y);
            longest = longest.max(norm(y));
        }
        if longest < MIN_BASELINE_M || xx <= 1e-12 || xy <= 0. {
            return;
        }
        let scale = xy / xx;
        let rms = ((yy - xy * scale).max(0.) / self.pairs.len() as f64).sqrt();
        if rms <= 0.035 && xy * xy >= 0.985 * xx * yy && scale.is_finite() {
            self.scale = Some(scale);
        }
    }
}

pub struct Hybrid {
    target: V,
    mount: M,
    lever: V,
    reg: Option<Registration>,
}
impl Hybrid {
    fn update(
        &mut self,
        t: f64,
        tilt: V,
        ground: Option<MetricPose>,
        visual: Option<VisualPose>,
    ) -> (Option<MetricPose>, i32) {
        let fallback = (ground, if ground.is_some() { 1 } else { 0 });
        let Some(visual) = visual else {
            self.reg = None;
            return fallback;
        };
        let fresh = self.reg.as_ref().map_or(true, |r| {
            r.lineage != visual.lineage || t - r.last_time > MAX_STELLA_GAP_S
        });
        if fresh {
            self.reg =
                ground.map(|g| Registration::new(t, visual, g, tilt, self.mount, self.lever));
            return fallback;
        }
        let reg = self.reg.as_mut().unwrap();
        let dt = t - reg.last_time;
        reg.last_time = t;
        let body = mm(mm(reg.map_to_launch, visual.rotation), tr(self.mount));
        let yaw = body[1][0].atan2(body[0][0]);
        let delta = mv(reg.map_to_launch, sub(visual.center, reg.map_origin));
        if let Some(g) = ground {
            let measured_body = rotation([tilt[0], tilt[1], g.yaw]);
            let relative = mm(tr(measured_body), body);
            let angle = ((relative[0][0] + relative[1][1] + relative[2][2] - 1.) / 2.)
                .clamp(-1., 1.)
                .acos();
            if angle > MAX_ATTITUDE_DISAGREEMENT_RAD {
                self.reg = None;
                return fallback;
            }
            let center = add(g.position, mv(measured_body, self.lever));
            reg.observe_scale(delta, sub(center, reg.launch_camera_origin));
            reg.last_ground = t;
        } else if t - reg.last_ground > MAX_GROUND_OUTAGE_S {
            self.reg = None;
            return fallback;
        }
        let Some(scale) = reg.scale else {
            return fallback;
        };
        let pos = sub(
            add(reg.launch_camera_origin, mul(delta, scale)),
            mv(body, self.lever),
        );
        let jump = reg
            .last_metric
            .is_some_and(|p| norm(sub(pos, p)) > 2.5 * dt + 0.03);
        let disagrees = ground.is_some_and(|g| norm(sub(pos, g.position)) > MAX_INNOVATION_M);
        if jump || disagrees {
            self.reg = None;
            return fallback;
        }
        reg.last_metric = Some(pos);
        (Some(MetricPose { position: pos, yaw }), 2)
    }
}

#[no_mangle]
pub unsafe extern "C" fn hybrid_new(
    target: *const f64,
    pitch: f64,
    lever: *const f64,
) -> *mut Hybrid {
    let (s, c) = pitch.to_radians().sin_cos();
    Box::into_raw(Box::new(Hybrid {
        target: *(target as *const V),
        mount: [[0., s, c], [-1., 0., 0.], [0., -c, s]],
        lever: *(lever as *const V),
        reg: None,
    }))
}
#[no_mangle]
pub unsafe extern "C" fn hybrid_free(handle: *mut Hybrid) {
    drop(Box::from_raw(handle));
}
#[no_mangle]
pub unsafe extern "C" fn hybrid_update(
    handle: *mut Hybrid,
    t: f64,
    tilt: *const f64,
    ground: *const f64,
    visual: *const f64,
    lineage: i64,
    out: *mut f64,
) -> i32 {
    let hybrid = &mut *handle;
    let ground = (!ground.is_null()).then(|| MetricPose {
        position: *(ground as *const V),
        yaw: *ground.add(3),
    });
    let visual = (!visual.is_null()).then(|| VisualPose {
        center: *(visual as *const V),
        rotation: *(visual.add(3) as *const M),
        lineage,
    });
    let (estimate, source) = hybrid.update(t, [*tilt, *tilt.add(1), 0.], ground, visual);
    let mut result = [0.; 4];
    if let Some(pose) = estimate {
        let goal = mv(
            tr(rotation([0., 0., pose.yaw])),
            sub(hybrid.target, pose.position),
        );
        result = [goal[0], goal[1], goal[2], 1.];
    }
    std::ptr::copy_nonoverlapping(result.as_ptr(), out, 4);
    source
}
