# Command error improves while autonomous flight regresses

Audited map96 trainer source `30c1261f57c900694bfcfb962c8c8a28b008f3da`.
The raw evaluation registrations, scene order, evaluator hash and source hashes
match across the following completed DEVELOPMENT evaluations:

| Epoch | Index /100 | Goals /24 | Collisions | Exits | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 29.5625 | 5 | 3 | 16 | 0 |
| 10 | 19.8125 | 3 | 4 | 17 | 0 |
| 15 | 9.8125 | 0 | 1 | 23 | 0 |
| 20 | 8.375 | 0 | 5 | 19 | 0 |

Five CPU action replays reproduced recorded poses and estimated states exactly.
These are replay/teacher diagnostics, not additional model evaluations or data
to train on. No development layout is eligible for training.

After the user's replacement authorization, the already-started epoch20 suite
was completed and the old learner stopped, preserving its exact checkpoint/NAS
version. Epoch5 remained the best evaluated checkpoint, SHA256
`2f7e58bdebebb59655b5cd71d85fd49838e25a478ef44b280975ac132ef7344f`.

## Confirmed observations

From epoch5 to15, overall validation MSE fell from .00697379 to .00605257 and
critical-frame MSE fell36.4%. However, ordinary-frame validation MSE rose56.5%,
from .00215404 to .00337192. Its lateral error rose97.9% and yaw error54.9%.
The aggregate graph hides a regression in maintaining an ordinary trajectory.
Ordinary training error fell at the same time, which supports a generalization
problem in that subset. Epoch16 ordinary validation error improved again; the
observations do not prove that every subsequent checkpoint must be worse.

For epoch15 central-islands at35seconds, the goal was behind and left in the
true body frame: (-.76,3.20)m. The normalized student command was approximately
(.919,-.061,-.104), while the qualified geometry teacher requested
(-.221,.929,1.0). The student kept advancing and turning slightly right instead
of correcting left/backward. All boundary exits in these three evaluations were
horizontal; there were no altitude violations. The low-level controller was
executing the supplied motion commands.

The dataset contained72,578 training frames from32 independent layouts, not
72,578 independent situations. Of these,70,207(96.7%) requested forward>.8;
212(.29%) requested forward<.5; zero requested reverse motion, and zero had
horizontal command magnitude<.1. Recovery disturbances occurred at2seconds,
under expert control. This is not coverage of the learner's late off-route
states. The old task terminates immediately on passing within22cm and supplies
no stationary goal-hold demonstrations.

The simulated dead-reckoning estimate also conflicts with the expert's precise
goal information. At the last pre-terminal training sample, true goal distance
was .220–.243m while median estimated distance was .800m. The median lower bound
on goal-vector error was .566m. In validation the corresponding median estimate
was .835m and error lower bound .597m. The teacher uses true geometry/position;
the student receives noisy odometry without loop closure. This does not prove
localization is the sole cause: in replayed failures it also ignored useful
directional corrections already present in its estimate.

## Interpretation and limits

The optimizer minimizes demonstration command error, not autonomous flight
outcomes. A saved best-flight pointer preserves weights but does not roll back
each optimization step. Lower one-step errors on expert trajectories can coexist
with accumulated steering drift on trajectories produced by the learner.
The 50/50 critical/ordinary loss did not prevent that mismatch. Its isolated
causal contribution has not been measured by a controlled ablation.

The clearest next changes are actual learner-state recovery labels, goal capture
and reverse examples, separate ordinary/recovery diagnostics, and an explicit
localization assumption compatible with the arrival task. Preserve old results;
evaluate parent and child under identical newly registered settings. A lower
noise simulation is a different sensor assumption, not proof of real SLAM.
