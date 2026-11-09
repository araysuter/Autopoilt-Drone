# AI visual drone navigation: evidence and practical direction

Research date: 2026-11-08. Scope: selected influential methods and recent relevant primary sources, rather than an exhaustive history. Recommendations concern this repository's benign simulator navigation task. No training, remote workload, vehicle control, or architecture change was performed for this review.

## Main conclusion

The literature does not establish that the current failures require a larger image backbone. Successful systems address three separable problems: extracting useful geometry or task information from images; choosing actions under partial observability; and obtaining a policy that remains effective under the states its own actions create. Several strong systems use small perception networks or compact intermediate representations. More parameters cannot by themselves repair incorrect action semantics, an unsuitable teacher, missing recovery coverage, or optimization against the wrong validation distribution.

For this project, the highest-value next research step is a controlled diagnostic and data experiment around the existing direct-attitude contract. Preserve LeViT/GRU512 as the current candidate, compare against smaller and privileged diagnostic baselines, and collect expert corrections at states reached by the student. Treat depth-assisted and learned-trajectory architectures as explicitly different experimental contracts. A switch to large-scale pixel RL or a world model should follow evidence that simpler interventions cannot solve the task.

This is an engineering inference from the evidence below, not a result demonstrated on the current checkpoint.

## What the current contract actually asks the learner to do

The local [contract](../drone_nav/attitude_contract.py) and [dataset/model documentation](LEVIT_ATTITUDE.md) specify `levit224-gru512-state13-prevaction4-attitude20hz-v1`: 224px RGB; 13 numeric state values; four previous normalized actions; and persistent GRU512 state. State13 includes world-relative goal displacement, world velocity, Euler attitude, world angular velocity, and altitude. Outputs are **roll and pitch angles**, **yaw rate**, and **collective thrust fraction**, updated at 20 Hz. Twelve attitude/physics ticks run per action at 240 Hz. This is a hybrid attitude interface, distinct from the collective-thrust/body-rate interface common in racing papers and from direct motor commands.

The documentation records 20,657,640 total parameters and an initial dataset of 120 training flights / 88,374 examples and 30 validation flights / 22,282 examples across 20 scene families. Those are expert demonstration statistics, not evidence of learned navigation. The supplied investigation context reports poor recent closed-loop LeViT flight despite low offline error; this review does not independently rerun that checkpoint or certify current Studio status.

Two implications follow from the local contract. First, this is not a camera-only policy: useful goal and motion information already exists. Second, the central unresolved perceptual problem is obstacle geometry and its relationship to motion; replacing the entire state estimator is not presently necessary. Exact world-frame state is a simulator assumption whose future onboard availability must be specified separately.

## What representative successful systems actually do

Rates below distinguish the visual/policy update from the faster controller where verified. An unspecified rate means this review did not verify it; rates must not be inferred from a video's frame rate.

| Method | Policy observations and output | Learning and environment assumptions | What transfers to this project |
|---|---|---|---|
| Deep Drone Racing, CoRL 2018 | RGB to local waypoint and desired speed; minimum-jerk planner/controller below | Supervised perception/navigation; visually identifiable racing gates, including moving gates; fully onboard; no explicit global map required | Learned local guidance can work well when paired with a stable tracker. A waypoint architecture's failure in this repository does not invalidate the entire family. [Paper](https://proceedings.mlr.press/v87/kaufmann18a.html) |
| Deep Drone Racing, 2019 preprint / T-RO | Similar learned perception plus model-based planning/control | Synthetic appearance and illumination randomization; zero-shot physical transfer reported | Randomize appearance independently from route geometry. The released stack was tested on Ubuntu/ROS, not Studio/MPS. [Paper](https://arxiv.org/abs/1905.09727), [code](https://github.com/uzh-rpg/sim2real_drone_racing) |
| Agile Autonomy / Learning High-Speed Flight in the Wild, Science Robotics 2021 | Depth, attitude, velocity, desired direction to three one-second position trajectories and collision costs; MPC tracks the chosen trajectory | Privileged planning expert plus DAgger; unknown natural/man-made obstacle environments, not merely gates; all deployment computation onboard | Most directly relevant historical unknown-obstacle method. Its demonstration count alone is misleading; coverage and collection strategy matter. [Paper](https://arxiv.org/html/2110.05113), [code](https://github.com/uzh-rpg/agile_autonomy) |
| Swift, Nature 2023 | Camera/IMU perception becomes a filtered state; small MLP outputs collective thrust and body rates | Simulation RL; mapped racing track, gate localization, VIO, empirical perception/dynamics residuals identified using real data | Champion racing is not evidence for raw-RGB behavior cloning through arbitrary obstacles. [Paper](https://www.nature.com/articles/s41586-023-06419-4) |
| Demonstrating Agile Flight from Pixels without State Estimation, RSS 2024 | Gate-edge image abstraction to collective thrust/body rates; deployed gate segmentation from a Swin detector | Asymmetric actor-critic RL with privileged training information; structured gates; offboard computation in the experimental setup | A visual bottleneck can make learning easier, while retaining a strong task-specific assumption. [Paper](https://www.roboticsproceedings.org/rss20/p082.pdf) |
| Bootstrapping RL with Imitation for Vision-Based Agile Flight, CoRL 2024 | History of visual embeddings or gate corners to flight controls | Privileged state RL teacher, imitation, then adaptive RL fine-tuning; racing tracks; physical demonstration uses rendered-image hardware-in-the-loop | Behavior cloning can be a useful initialization rather than the final learning objective. [Paper](https://arxiv.org/html/2403.12203v2) |
| Learning Vision-Based Agile Flight via Differentiable Physics, Nature Machine Intelligence 2025; 2024 preprint | Very low-resolution inverse depth plus target velocity, attitude, optional velocity to recurrent policy and thrust-acceleration output | Gradient optimization through simplified dynamics; clutter and multi-agent scenarios; real depth sensor | Strong evidence for task representation and objective design; not evidence that monocular RGB automatically supplies metric depth. [Preprint](https://arxiv.org/html/2407.10648v2), [project](https://henryhuyu.github.io/DiffPhysDrone_Web/), [code](https://github.com/HenryHuYu/DiffPhysDrone) |
| Dream to Fly, 2025 preprint / 2026 revision | RGB and recurrent world model to collective thrust/body rates | DreamerV3 model-based RL; structured racetrack; real dynamics tested with rendered visual observations | Genuine pixel-policy learning, with a narrower physical visual-transfer claim than its title might suggest. [Paper, v2](https://arxiv.org/html/2501.14377) |
| SkyDreamer, 2025 preprint | Segmentation masks and recurrent latent state to motor commands | Informed Dreamer; privileged state/parameter decoder during training; onboard real-camera experiments; learned/trained gate tracks | Learned memory can estimate hidden state and vehicle parameters, but this is not arbitrary RGB navigation through unseen clutter. [Paper](https://arxiv.org/html/2510.14783v1) |
| MonoRace, 2026 preprint describing 2025 competition | Monocular camera/IMU gate-based estimation to a small state-based neural motor controller | Simulation RL and robust estimation/calibration; known gate geometry; fully onboard competition racing | A single camera champion system can remain modular and heavily structured. [Paper](https://arxiv.org/html/2601.15222) |

### Details that materially change interpretation

**Agile Autonomy:** the paper reports roughly 90K samples across 850 randomized environments, with iterative student rollout and expert labeling; another 100 narrow-gap environments contribute roughly 10K samples. The student uses a MobileNetV3 visual branch. Ablations degrade when replacing depth with RGB, removing multiple trajectory hypotheses, or predicting only a single future point. Its deployed trajectory predictor runs at 24.7 Hz, MPC at 100 Hz, and the low-level controller at 2 kHz. Thus “about 90K samples worked” is not a sufficient comparison with 88K temporally adjacent expert frames. Sensor representation, independent environments, learner-distribution coverage, and output structure differ. [Paper](https://arxiv.org/html/2110.05113), [author thesis with implementation supplement](https://rpg.ifi.uzh.ch/docs/PhD21_Loquercio.pdf)

**Swift:** the vision camera runs at 30 Hz; reported sensorimotor latency is 40 ms. The control policy has two hidden layers of 128 units. Training uses 100 parallel simulated agents and about 100 million environment interactions; the authors report 50 minutes on their specific RTX3090 workstation. Those numbers concern a low-dimensional state policy, not RGB LeViT training. A map and perception pipeline carry much of the task structure. [Paper](https://www.nature.com/articles/s41586-023-06419-4)

**Differentiable physics:** in the inspected preprint, inverse depth is pooled to 16×12; a compact CNN produces 192-dimensional features and feeds a GRU. The depth camera operates at 15 Hz. The loss combines target-velocity tracking, obstacle separation, and smoothness, and is differentiated through simplified point-mass dynamics. Training does not imitate a fixed expert dataset. The public training implementation contains a CUDA environment; its reported training efficiency does not establish compatibility or speed on MPS. The NMI publisher page was inaccessible to this browser, so implementation details here come from the linked preprint and official code, not an asserted line-by-line verification of the final journal text. [Preprint](https://arxiv.org/html/2407.10648v2), [code](https://github.com/HenryHuYu/DiffPhysDrone)

**Bootstrapping:** the paper explicitly compares observation histories and discusses expert actions that depend on information absent from the student's observation. More imitation cannot resolve such aliasing by itself. Its adaptive fine-tuning warms the critic before adjusting the actor. This supports testing both history sufficiency and teacher observability before an RL experiment. [Paper](https://arxiv.org/html/2403.12203v2)

**Dream to Fly:** the inspected April 2026 revision explicitly describes hardware-in-the-loop with rendered observations and reports up to 9 m/s. It learns an RGB world model and an actor within imagined trajectories. This establishes a useful training direction, but does not demonstrate that the model consumed an actual flight camera stream under a visual reality gap. [Paper](https://arxiv.org/html/2501.14377)

**SkyDreamer:** the inspected preprint reports actual onboard segmentation and policy inference on an Orin NX 16GB. It reports 1.3 ms policy runtime and 3 ms segmentation runtime in benchmarks, with a 90 Hz camera setting policy frequency. Inputs are segmentation masks; a training-only decoder supervises latent state/parameter estimation. The authors identify unseen tracks and unstructured environments as future work. These timings describe its optimized TensorRT stack, not LeViT on a shared Jetson. [Paper](https://arxiv.org/html/2510.14783v1)

**MonoRace:** the small learned motor controller runs at 500 Hz on the flight controller, downstream of camera/IMU estimation. Its architecture uses gate geometry and calibration optimization rather than directly mapping arbitrary RGB to motors. Treat it as evidence for a compact controller plus strong estimation, not as confirmation that a 500 Hz vision transformer is necessary. [Paper](https://arxiv.org/html/2601.15222)

## Classical planning remains a useful comparison

[Fast-Planner](https://github.com/HKUST-Aerial-Robotics/Fast-Planner) supplies mapping, kinodynamic search, and trajectory optimization for fast movement through unknown environments. [EGO-Planner](https://arxiv.org/abs/2008.08835) avoids the expense of constructing an ESDF for its trajectory optimization; **ESDF-free does not mean perception-free or map-free**. It still needs obstacle information. Its [official repository](https://github.com/ZJU-FAST-Lab/ego-planner) points users toward the later EGO-Swarm implementation.

For this simulator, a classical baseline can answer a scientific question: does a controller with explicit usable geometry solve the same dynamics and goals? An oracle map planner is a privileged diagnostic upper bound. A depth-based local planner is a different sensor condition. Neither may silently become a student input under the existing RGB contract. A fair comparison fixes speed, initial conditions, collision geometry, termination, and goal criterion. Report sensor assumptions alongside the score.

MPC is also a controller choice rather than a complete navigation solution. It can track a proposed trajectory and enforce specified dynamic constraints; it does not automatically infer a safe path from an RGB image or guarantee obstacle avoidance with an incomplete map. Whether its overhead is worthwhile here is an experiment, not a conclusion from published racing speeds.

## Why low offline error and failed flight can coexist

The foundational [DAgger paper](https://proceedings.mlr.press/v15/ross11a.html) formalizes the problem that actions affect future observations. Training only on expert trajectories leaves the learner evaluated on a different state distribution after it makes an error. Dataset aggregation repeatedly rolls out the learner, queries the expert at those visited states, and retrains on the aggregate. Its guarantees depend on assumptions about learning and expert recoverability; the name DAgger does not itself guarantee success for a neural controller.

For this project, several distinct hypotheses remain compatible with the reported symptoms:

1. **Control or preprocessing mismatch.** A sign, coordinate frame, normalization, timestamp, action hold, or hidden-state lifecycle mismatch can yield plausible offline predictions and disastrous rollouts. Even correctly sized tensors do not establish semantics.
2. **Teacher dependence on hidden geometry.** If the expert turns before an obstacle becomes inferable from the permitted observation history, identical student information can require different expert actions. Ordinary MSE rewards an average that may be unhelpful. Test this before increasing model size.
3. **Recovery states absent from training.** Straight successful demonstrations can miss lateral drift, excessive yaw, low altitude, braking, and partially occluded approaches. The learner may fail as soon as it leaves the demonstrated corridor.
4. **Mean-dominated metrics.** Numerous easy flight frames can conceal errors in brief turns and altitude recovery. A small systematic thrust error can accumulate. Report errors in physical units and by phase instead of relying on one scalar average.
5. **Appearance shortcuts.** A network may associate materials with route turns without extracting geometry. Independent appearance/geometry changes are needed to expose this.
6. **Memory training or use.** GRU512 capacity does not establish that the recurrent state encodes relevant history. Truncated sequences, resets, stale hidden states, and weak training gradients can all change its behavior. Conversely, memory cannot infer an obstacle never observed from any useful viewpoint.

These are hypotheses for targeted tests, not findings established by the papers or by this report.

## Recommended experiment sequence

### 1. Establish one reliable diagnostic ladder

Freeze exact source, checkpoint, camera, simulator, seeds, and scoring before changing training. Replay the expert through the same action conversion and simulator path used by the learner. Run a constant-hover baseline and a simple state-feedback goal tracker in obstacle-free scenes. Then compare the current policy on the exact same starts with images intact, zeroed, and shuffled in time. Keep speed and episode length fixed.

The image ablations are causal diagnostics: a large score change establishes that images influence behavior, but does not establish that the policy uses geometry correctly. An unchanged score can reflect ignored vision, easy scenes, or a state-dominated task; inspect action changes and difficult cases as well.

For recurrent diagnosis, compare intact recurrence with per-step hidden-state reset and time-shuffled visual history, using no new training initially. Follow with a compact feedforward/state-only baseline trained under the same split if justified. Record teacher-vs-student action divergence before the first collision, goal progress, altitude, minimum obstacle separation, saturation frequency, time to failure, and recovery success. The earliest divergence is often more informative than the terminal crash frame.

### 2. Collect corrections on the student's actual distribution

Choose a frozen failed checkpoint and a bounded set of training-only scenes. Roll it out, save **causal pre-action observations** and the actual previous action/hidden-state sequence, and ask the expert what action to take at those exact visited states. Verify that the expert can recover from each queried state; mark unrecoverable states and impossible teacher decisions rather than assigning convenient labels.

Include recoverable drift, speed, altitude and yaw perturbations plus blocked-forward and braking cases. Save failed rollouts as evidence. Mix corrections with original successful data so routine flight is retained. Compare a small, predeclared correction mixture against the same number of additional expert-only frames and an unchanged control. Match optimizer updates and wall budget as closely as practical.

Selecting only near-crash frames can miss the earlier decision that caused the crash. Label contiguous histories before and through divergence. Do not repeatedly tune against final held-out test seeds. If the expert uses hidden geometry, identify when that geometry becomes visually observable and adjust the curriculum or teacher objective; adding labels cannot fix an impossible information contract.

### 3. Separate representation from capacity

Before switching backbones, compare a small RGB encoder against LeViT at matched data and evaluation, and optionally test a geometry auxiliary head on the current encoder. Training-only depth supervision can encourage useful features without adding depth as a runtime input. Its benefit must be measured rather than assumed; metric monocular depth can remain ambiguous.

A real depth-input policy is a separate contract and useful diagnostic. Compare ground-truth simulator depth, corrupted/limited depth, and RGB-derived depth distinctly. Ground-truth depth success only establishes that geometry helps; it does not show that a monocular camera can provide the same signal under motion blur, texture changes, scale ambiguity, and occlusion.

### 4. Compare output structures only after the simpler diagnosis

Keep the current angle/yaw-rate/thrust policy as the compatibility baseline. An alternate contract could predict a short local trajectory, desired velocity, or bounded residual around an independently validated controller. A trajectory head can expose multiple feasible routes without averaging opposing turns; a residual can reduce the amount of stabilization the neural policy must learn. These are proposed experiments, not claims of superiority on this repository.

Use the same observation information and evaluation scenes. Inspect why the old waypoint policy stalled: output horizon, speed objective, route progress, teacher consistency, local minima, and tracker response. A previous failure cannot determine whether its underlying issue was MobileNet capacity, the waypoint abstraction, data, or control tuning.

Changing the action type, sensor set, time step, or target semantics requires a new contract/run identifier and preserved old checkpoints. Do not reinterpret the existing four outputs as body rates or motors because a paper uses that convention.

### 5. Consider RL after a competent recoverable policy exists

If imitation plus verified corrections produces useful but limited behavior, a privileged-critic RL fine-tune can optimize progress and collision outcomes directly while retaining the permitted student observations. It needs a bounded experiment, clear rewards, independent evaluation, and a stable simulator; it is not a repair for action-frame mistakes. Monitor regression and collapse, and retain the pretrained policy as a fixed comparator.

World-model RL and differentiable simulation deserve separate feasibility studies. A simplified differentiable dynamics model must agree with the task's actual dynamics sufficiently well; a custom CUDA implementation needs deliberate porting for MPS. Learning a world model adds a model, replay system, multiple losses, and failure modes. Neither direction should be installed as an assumed drop-in replacement for the current trainer.

## Data, memory, and evaluation acceptance

Count independent layouts, recoverable states, obstacle encounters, route choices, and appearance combinations, not only frames. Twenty adjacent frames in one second are strongly correlated. Seed-disjoint episodes from the same family test a narrower kind of generalization than held-out geometry families. Use separate evaluations for familiar geometry/new appearance, new geometry/familiar appearance, both new, perturbation recovery, and longer partial-visibility sequences.

Memory tasks should require a relevant observation in the past and an ambiguous present. Control the delay and occlusion length, and compare against a no-memory policy with equivalent current inputs. Longer episodes alone do not prove memory. Each drone requires its own hidden state, previous action, episode reset, and timestamp handling even if inference is batched.

Use a modest frozen screening set for iteration and a larger untouched acceptance set for promotion. Report completed goals and collisions with denominators; include timeouts/stalls, speed/progress, and failure types. Pair candidates on identical seeds and include uncertainty. A 20/20 result is evidence about those 20 trials, not general navigation. Offline loss remains useful for fitting and debugging, but promotion should depend on closed-loop behavior.

## Studio and shared-Jetson implications

Training remains on the Mac Studio using PyTorch MPS. Published CUDA training times and optimized TensorRT inference numbers do not predict Studio learning time or a different Jetson's capacity. Before a new architecture, measure real end-to-end training on a representative ordered sequence, including backward, optimizer, memory, and checkpoint/resume. Run one bounded candidate at a time alongside existing workload constraints.

For an eventual shared Jetson, specify the exact board, power mode, number of simultaneous streams, camera rate, image preprocessing, transport, precision, and export backend. At four drones and 20 Hz the system needs 80 aggregate observations per second, with each observation meeting its own 50 ms control period. Batching can improve throughput and also add waiting time; average frames/s does not establish deadline performance.

Measure camera-to-action age and p50/p95/p99 latency under the intended stream count, including encoding/decoding, networking, queues, synchronization, and worst-case recurrent scheduling. Preserve per-drone ordering and state isolation; discard stale work according to a defined simulation policy rather than letting a queue grow silently. If the Jetson is offboard/shared, explicitly model the radio delay and jitter. Fully onboard papers do not validate a centralized link.

The local documentation's Studio batch-forward benchmark is a compute probe, not a Jetson benchmark or learned-flight result. No new speed, energy, multi-drone, or real-flight qualification is claimed here.

## Source and evidence limitations

This review followed primary papers, author project pages, and official code. It did not reproduce any published result, audit all code paths, establish final-paper equivalence for every preprint, or enumerate all work through November 2026. Journal dates and preprint revisions are distinguished where material. SkyDreamer is discussed as the inspected 2025 preprint; Dream to Fly as its inspected 2026 revision; MonoRace as the inspected 2026 preprint describing a 2025 competition.

Reported physical flight results belong to those research systems. They neither validate this project's simulator policy nor authorize or establish readiness for real vehicles. The actionable conclusion here is a tighter experiment: verify semantics, expose failure distribution, collect recoverable corrections, and compare representation/capacity at fixed closed-loop conditions before committing to a larger model or a new training paradigm.
