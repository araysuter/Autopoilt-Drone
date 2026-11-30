# Active simulator navigation campaign

## November 29 improved simulator campaign

The current recipe is one 150-epoch imitation-learning run on the Mac Studio. It uses a 224 × 224 camera image, a 96 × 96 three-channel Stella map, and 19 pre-action telemetry values. The ideal simulator position, heading, and velocity supply goal-relative features. The low-level controller holds altitude. All flight outcomes in this campaign are simulated.

On November 30 the run was shortened to 75 additional epochs from saved epoch 19. The Studio launch file sets `stop_after_epoch` to 94. It retains the original optimizer schedule and checkpoint identity, saves the epoch-94 weights, and scores each fifth epoch through 90. The private final-test and model-publication tools still require a completed 150-epoch selection. The shortened run can be compared on development flights.

The learner checks for missing gradients and uses the clipping norm to detect invalid values before each optimizer update. If the MPS norm overflows, it recomputes that reduction in double precision on CPU, logs the norm, and applies the original clipping threshold. A confirmed non-finite gradient stops the learner.

### What changes in the learner

Start the visual backbone, telemetry network, recurrent policy and action head from the pinned Recovery96 parent. Reinitialize the map encoder under the registered seed because Stella landmarks have different semantics from the earlier metric occupancy map. All layers can train from epoch one. The measured **2.90** is the transferred-parent development reference before the encoder reset. The **60.25** score used the historical observation pipeline. The contribution of each individual input change to that gap remains uncertain.

The base recordings preserve the 203 training, 140 validation and 20 development split. Additional training geometry uses independent seeds. On those approaches the predecessor drives the simulator and a memoryless expert is queried at the state actually reached. The recurrent learner sees the original prefix and receives supervised loss only on the labeled suffix. A correction example records an expert's advice even when the predecessor subsequently crashes. The base dataset and checkpoint are pinned in the [restore instructions](SIMULATOR_GPS_RUN.md).

### Added demonstrations and localization checks

The additional corpus contains 20 training layouts, one per family, including training siblings of all 12 full-course collision families from the transferred-parent evaluation. Across 3,398 controls, 3,198 have expert labels and 200 supply recurrent context. Each of four lighting and material regimes appears five times. The learner collided on three approaches and reached the collection time limit on 17. Nine flights experienced tracking loss after a fix; 593 supervised observations occurred during those loss intervals. The corpus manifest SHA-256 is `fc3b247e9fee02c6a53596f3dc81fade012c499f40a7e85a55a44e1d6ad54719`.

OpenVINS produced causal observations for all 3,968 frames of four recorded validation flights. Their terminal goal errors were 0.98, 2.20, 6.22 and 1.36 metres, above the 0.22 m tolerance. These results keep OpenVINS out of this run's goal inputs. Fixed-trajectory feature comparisons, closed-loop input ablations and unassisted score measurements answer different questions. See the [localization audit](HELDOUT_LOCALIZATION.md) and [appearance and supervisor diagnostics](SIMULATOR_STRESS_DIAGNOSTICS.md).

### What the parent actually used

On three matched development full-course starts the transferred parent produced two collisions and one timeout with all inputs, three collisions with a blank map, and three exits in each of the Stella-goal and geometry-masked conditions. None finished. Changing the map changed outcomes, but this small comparison does not establish a beneficial map contribution. Repeat `python -m drone_nav.simulator_input_ablation` on the selected trained policy. Each live trial recomputes its own observations from its own trajectory.

On four fixed recorded validation histories, replacing GPS-derived telemetry with causal OpenVINS telemetry changed mean absolute normalized forward, sideways and yaw commands by 0.131, 0.063 and 0.065. These are action differences on identical recorded images and maps. Closed-loop OpenVINS flight remains unqualified.

### How to judge this run

Every fifth epoch queues 60 development flights plus the registered exact training starts. Rank the checkpoints on full-course holds, collisions, exits and median terminal distance in metres. Read the historical index alongside those physical outcomes. The minimum publication criteria require more full-course holds, a closer median full-course endpoint, no increase in full-course or overall collisions, and an index above 2.90. A complete 150-epoch run gives 30 development checkpoints. Only a frozen eligible selection can enter the separate final suite.

The final suite commits to 20 fresh layout seeds and three launch scenarios per layout. Its registration was frozen before training under SHA-256 `7a0b2e8a81221da3a7d2dc20a57c407dfb3485812a5af2ac8efa2baeda8e31f4`. Keep the protected reservation on the Studio. Do not use final traces for choosing checkpoints, labeling corrections or adjusting this recipe. Physical guards and altered-appearance diagnostics have separate outputs from the standard unassisted score.

### Manual operation

Use the staged improved-run launcher after the Studio is free. The check mode verifies the checkpoint, original inputs, correction manifest and hashes. The Start command writes a separate experiment and preserves the earlier unified run. Optimizer state, per-epoch checkpoints and the asynchronous evaluation queue are local to this run. Use the exact staged source for resume.

## Archived November 10 Recovery96 restart

The November 10 instructions superseded an earlier continuation: stop the old
learner after a saved epoch, add targeted finish and wall recoveries, restart
from the verified highest-index checkpoint, and evaluate immutable snapshots
every five epochs while learning continues. The old turn/finish branch was
stopped cleanly at NAS-verified epoch41; its selected best remains epoch5,
SHA b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac,
index60.25 on the consumed full60 development suite.

Read RECOVERY96_TARGETED_ASYNC_TRAINING_2026-11-10.md and
RECOVERY96_WALL_REPAIR_2026-11-10.md. Execution source is pinned to the source_commit recorded in the runtime
handoff; never change a running checkout. The current runtime handoff is
.runtime/recovery96-targeted-001/handoff.json. Inspect that handoff and actual
Studio processes/status before launching, resuming or reporting completion.
Do not restart an already running learner or change its pinned source.

Qualified finish corpus is stoprepair-001; wall corpus is wallrepair-003,
schema recovery96-fullhistory-scripted-wall-repair-v3. Old wall001/wall002/prototypes
are archived failed/provisional experiments, never training inputs. All original
160 training flights are retained; add20 finish and20 wall flights, with
separate validation cohorts and strictly disjoint fresh layouts. Each manifest
must be fully qualified and NAS-verified before launch. Private HF backup is
asynchronous and does not gate compute.

New run is targeted-001/learner, bounded by50 epochs or28800 cumulative seconds.
It is an exact best5 model/AdamW/RNG fork with an explicit quarter-LR new recipe,
not an exact continuation of the old data recipe. MPS remains mandatory.
A source-matched real MPS concurrency probe passed with finite equivalent
weights, zero new swap and separate simulator evaluation. Its tiny work sample
showed39.94s serial versus38.59s concurrent; this is not a broad speed guarantee.

Every epoch gets a verified immutable NAS checkpoint; one independent evaluator
consumes every fifth snapshot, with at most two outstanding requests. Current
training epoch and evaluating epoch are displayed separately. Only complete
hash-verified full60 results can replace the parent. Strong repeated regression,
swap, worker failure or a wall-budget limit stops for review. Queued/partial
scores are not completed results. No app automation has been re-enabled.

## Targeted CPU example preparation during continuation (2026-11-10)

The user requested failure-local data improvements while the current learner
continues. Read RECOVERY96_FAILURE_DIAGNOSIS_2026-11-10.md and
RECOVERY96_STOP_REPAIR_2026-11-10.md. Prepare a separate, versioned full-history
premature-stop repair corpus on CPU using fresh train/validation layouts.
These are scripted disturbances with expert labels, not model-driven DAgger.
Do not replace the running dataset or compete for its GPU. Check actual
processes and preparation manifests before resuming or duplicating collection.
Private HF releases must include the exact checkpoint's twenty-scene learned
and dashed/faded teacher reference plate; development references never enter
training. The current branch's epoch-5 best remains selected until later
complete flight evidence surpasses it.

## User-selected highest-index continuation (2026-11-10)

All four accuracy pilots completed. Read RECOVERY96_SWEEP_RESULTS_2026-11-10.md.
Turn/finish weighting scored60.25 (9/20navigation,38/40recovery), the highest
registered index; quarterLR scored58.525 (8/20,40/40). The automatic supervisor
stopped on a false competing-job detection of the Studio metrics collector; its
original deadline has expired and must remain recorded. The user now explicitly
authorizes continuing the60.25checkpoint for a new long run, overriding the old
automatic40/40recovery gate for this chosen branch. Resume its exact pilot epoch5
to epoch50 through the original immutable learner source, with a separately
recorded launch/window, per-epoch NAS and every-five-epoch flight evaluation.
Keep the cumulative eight-hour trainer cap and preserve all old supervisor/run
evidence. Check the latest private handoff and live processes before acting.

## Accuracy comparisons after recovery epoch26 memory stop (2026-11-09)

The recovery96-v2 learner completed25epochs, then hit its MPS memory cap during
epoch26 backward. Preserve the failed run and all versions; do not restart it
from old instructions. The best matched full60 DEVELOPMENT result is epoch10:
5/20 navigation goals,40/40 recovery goals,9collisions and6timeouts,index48.55.
The user now prioritizes accuracy: lower learning rates, changed example balance
and targeted data, then approximately50additional epochs. Read
RECOVERY96_ACCURACY_SWEEP_2026-11-09.md. Four five-epoch stateful forks share that
parent and common validation. Use effectiveB2/micro1/T128 to fix peak activation
memory without a throughput sweep. New full-history DAgger layouts are training
and validation only; existing development and final namespaces remain protected.
Review completed actual-flight comparisons using the registered evidence gates
before selecting a50epoch continuation (pilot5plus45). A separately pinned bounded
supervisor may perform that reproducible review and exact continuation within the
original campaign deadline; no qualifying arm means no automatic longer run.
Actual processes, pinned checkouts and private runtime handoff
remain authoritative. Never duplicate a live collector or learner.

## Authorized all20-family recovery v2 learner (2026-11-09)

The user authorized correcting map96 regression, adding braking/reverse recovery
in all20families, and50epochs from the best previousflight checkpoint. Read
MAP96_SCORE_DIAGNOSIS_2026-11-09.md and RECOVERY96_TRAINING_2026-11-09.md.
The oldrun is being ended after its epoch20 evaluation; select by verified
flight evidence, retainallversions, and do notrestart it. New recovery96v2 has
explicit low-drift sensor/stop-hold task contracts, fresh data/optimizer/schedule,
weight-only parenttransfer, full60matchedparent/child development, and once-epoch
NAS versions. Verify actual processes/privatehandoff before any launch. The
prior map96 learner instructions below are historical after authorizedreplacement.

## Authorized map96 50-epoch learner (2026-11-09)

Dataset preparation completed and the user explicitly authorized approximately
50 epochs with measured throughput tuning. Read SLAM96_TRAINING_2026-11-09.md.
Use batch2/chunk128, full-flight ordered uint8 RAM caches, critical-example
balanced loss, all weights trainable, warmup/cosine learning rates and strict
Studio MPS. One hash-verified NAS checkpoint per epoch; autonomous new24-flight
development evaluations everyfiveepochs, kept distinct from historical16.
Bound by50epochs/eighthours, exact-resume preflight and no-new-swap guards.
Actual detached process, pinned source and private runtime handoff remain
authoritative. Do not duplicate or modify a healthy running checkout. The older
preparation-only restriction below is superseded by this user authorization.

## SLAM96 dataset preparation (2026-11-09)

The map-enabled continuation through75 is complete, with no reliable improvement.
User authorized a96x96 remembered map and more varied paired image/map/state/action
data. Read SLAM96_DATASET_2026-11-09.md and SLAM_FAILURE_AUDIT_2026-11-09.md.
New model/data contracts preserve old experiments. Register96train/24validation
expert flights,32/8independent layouts and baseline/lateral/heading variants.
Prepare on StudioCPU and archive to verified NAS; no long learner auto-launch.
Check actual processes and latest private handoff before starting duplicate work.

## Local-map extension to epoch 75 (2026-11-09)

The paired pilot completed25epochs. Map-enabled epoch25 achieved1/8 navigation
and0/8 recovery goals; zero-map achieved0/8 in both. User authorized50moreepochs.
Read docs/SLAM_CONTINUATION_2026-11-09.md. New isolated runtime/output preserves
weights, optimizer and RNG through a strict budget-only identity migration.
Latest user steering: continue only the map-enabled arm. Keep map-disabled
results frozen at epoch25. Adopt the active26–30block without interruption;
the separate map-only scheduler uses the original immutable training checkout
to preserve exact resume identity. Reuse unchanged data and model; evaluate
everyfiveepochs, cap75 and the original fourhour deadline, verify each NAS
checkpoint and stop on new swap/errors. Do not relaunch the paired scheduler.
Check live processes and latest private handoff before launching or resuming.


## Paired simulated local-map pilot (2026-11-09)

The overnight continuation ended with no navigation improvement; original velocity
policy remains best. User authorized a new GPS-free sensor-input experiment and
25epochs before review. Read docs/SLAM_INPUT_PILOT_2026-11-09.md. New contract;
visible-map and map-zero arms, same initialization/data, evaluated everyfiveepochs.
This is noisy simulated odometry plus observed rendered depth, not real visual
SLAM. Training only StudioMPS; private dashboard; per-epoch verifiedNAS. Check
actualprocess/runtimehandoff before launch. Previous runs/checkouts remain intact.


## Registered overnight continuation (2026-11-09)

User authorized up to ten hours following review of velocity pilot v002.
Read `docs/VELOCITY_OVERNIGHT_2026-11-09.md` for measured results and the fixed
staged schedule. Runtime state, detached processes and the latest private handoff
remain authoritative; do not launch a duplicate from this note.

The five-epoch pilot completed with all NAS checkpoint hashes verified and no
new swap. Epoch five reached 4/8 training goals and 3/8 development goals. The
old recovery setup yielded 7 successes, 9 collisions, 2 exits and 6 invalid
setups in 24 attempts; preserve that result. The new physical-disturbance-v2
suite removes an inappropriate teacher-route precondition; rerun the original
checkpoint under it before comparing candidates. No generalization claim yet.

The new continuation trainer uses explicit full-policy forks with fresh optimizer
state at stage boundaries and exact optimizer/RNG resumes inside a stage.
Continue in five-epoch blocks, then qualified training-only DAgger, then gated
layout expansion. Preserve every raw attempt and failed data. Freeze any strong
candidate before fresh confirmation; never train on the confirmation layouts.

## Velocity recovery pilot (2026-11-09)

PRs #5, #6 and #7 are merged into main. Runtime checkouts remain pinned; a
repository merge must never change a running experiment.

The new contract is `velocity224-gru512-state13-bodyxyyaw20hz-altitudehold-v1`:
RGB224 and state13 feed LeViT + GRU512, with no previous-command input. The
20 Hz outputs are heading-frame horizontal velocity and yaw rate. A conventional
240 Hz controller tracks velocity and holds altitude at 1 m. This is a deliberately
limited 2.5D simulator curriculum, not free 3D navigation or real flight control.
All visual weights train; BatchNorm running statistics stay frozen. Only the
original pretrained visual backbone is reused, with fresh memory and action layers.

Dataset v001 used source `6f96c8a65a0001f02ce38b338775a438f39c1608` and collected
32 training flights (24,072 frames) and 32 validation flights (23,207 frames).
All training flights succeeded; one validation drift flight failed teacher
qualification before any model training. The drone remained collision-free, but
the rectangular routing margin rejected a diagonal position with sufficient
Euclidean clearance. The complete failed version is preserved with a verified
NAS archive (281 files, 1,352,612,054 bytes). Do not reuse or silently relabel it.

The repair adds an explicit, geometrically checked corner escape to reconnect to
the unchanged canonical route, preserving the 0.4 m Euclidean clearance. Recollect
the same registered layouts into v002 with the new source hashes; do not remove
the failing case. Source and causal/outcome checks must pass before learning.

Registration: eight families, eight independent layouts per split. Training
seeds 1700000–1700007; validation 1710000–1710007; development 1720000–1720007.
Each collection split has baseline, altitude, lateral-drift and heading cases:
32 full sequences. Final seeds in [1730000,1740000) remain reserved and unused.
The separate 1800000-series controller proof is development evidence only.

The first learner trial is capped at five epochs and 3,600 cumulative seconds on
strict Studio MPS, using 128-frame chunks, vision LR 1e-5 and other LR 3e-4.
It must prove finite gradients across every component, file-based optimizer/RNG
continuation, no new swap and once-per-epoch verified NAS checkpoints. The overall
pipeline is bounded at two hours. Check current runtime status and processes
before any launch; do not infer a running job from this historical note.

After training: eight training-layout flights, eight development flights and 24
recovery-development flights, reporting success, collision, exit and timeout
separately. No composite score or generalization claim until complete evidence.
Only then collect limited learner-roll-in corrections on TRAINING layouts: advance
memory through a teacher warmup, let the learner drive for one second while the
expert labels its actual observations, then record the teacher's recovery. These
are separate data, not automatically fed into a second training run. Review actual
flight results before growing the curriculum or changing the learning recipe.

## Completed sweep and diagnostic review (2026-11-08)

Live verification: no training/coordinator remains. Three arms completed25epochs,
zero new swap reported, latest checkpoints verified byte-for-byte on mounted NAS.
Recovery arm never ran (integer-key .lower() collector bug); expert recovery
qualification stopped after49 successes on unsafe_origin. No composite qualifies.
All9candidate development evals were0/20 success. Final control14collision6exit,
visionLR12collision8exit, throttleloss11collision9exit. Highest numeric score6.5
is throttle epoch15 with0success7collision13altitudeexit: do not promote.

New bounded tests from throttle15: measured-state altitude controller2success,
16collision2horizontalexit, zeroaltitudeexit; unchanged model0/20 on sampled
TRAIN layouts; privileged expert20/20 on development. Input probe3840earlyval
frames: ownpreviouspredictions ~3xMSE, resetmemory~6x, blankRGB~1.29x. Memory
is used, exposure mismatch supported, no evidenceyet thatbackbone size islimiting.
See docs/LEVIT_SWEEP_REVIEW_2026-11-08.md and companionliterature/sourceaudit.
Raw diagnostics andscripts NASverified under runs/levit-sweep-001/diagnostics-20261108.
No newtrainingstarted. Recommendednextphase: repairteacher/collector, tested
velocity/altitude tracking plusnewlearnedlocalguidancecontract, smalllearnability
pilot andrealcorrectivehistories, independentgeometry/appearance checks.

New usermac-studioskill read. Current sweep runs directory is TimeMachine
Included; models,HFcache,and designatedNotBackedUproot verifiedExcluded.
Before futuremultiGBjobs plan bulkoutputs underverifiedexcludedtaskfolder while
preserving agreedNASbackup ofuniquecheckpoints/data. No exclusionsorrelocations
were changed in this investigation. Existing Noonextension is historical only.


## Noon deadline extension (2026-11-06)

User extended available time to Saturday November7 noon America/Detroit.
Existing coordinator retains its startup deadline; runtime-only continuation
`runs/sweep-001/extend_until_noon.py` in tmux `drone-sweep-noon-extension`
waits for it to exit. It resumes ONLY on wall-budget exhaustion, never memory
or training failures, and preserves25epochs/arm. Receiptdeadline-extension.json.
Originalsource checkout remains pinned unchanged. Dashboard's original remaining
count applies until continuation takes over. Recovery collection failed on
integer optimizer dictionary keys in _checkpoint_seeds; that arm blocked.
Expert recovery qualification also failed; composite unavailable. Otherarmsrunning.

## Controlled LeViT sweep preparation (2026-11-06)

Current authorization: four independent arms from full-run epoch76, targeting
25 epochs each in five-epoch rotation, at most 12 hours including preparation
and evaluations. Arms: control, vision LR 3e-5 vs 1e-5, training-only corrective
frames replacing at most 25 percent, throttle loss weight 4 vs 1. Other LR3e-4,
all layers trainable, common128-frame chunks, seed20261106. No automatic150epochrun.

The previous quick ten-epoch LR attempt completed ZERO epochs; its memory guard
stopped it. User authorized graceful shutdown of Studio VMPal sp-base; verified
stopped. Existing swap is not a new training failure; guard new swapouts.

New isolated source: `/Users/generator/ai/drone-levit-sweep-001`;
run root `runs/sweep-001`, NAS `drone-model/runs/levit-sweep-001`.
Parent SHA ddd85913bd4b46b014dc05872fd437a24425f37d97642866e9d93db6e33f1fd2.
Current status: launched 2026-11-06 17:27 EST, deadline 2026-11-07 05:27 EST.
Pinned source92b81a135379c7cce279c285ba6c500e1c3557cd, draftPR6.
29 Studio tests passed. Actual MPS finite-update and save/load continuation
preflight passed; control epoch1 is actively progressing. Coordinator tmux
`drone-sweep-001`; dashboard `drone-sweep-dashboard`, port8765, refreshed and
verified live in browser. Full-epoch acceptance remains automatic gate before
collection/remaining arms. Read sweep.json/processes before any future launch.

Registered nav20 and recovery60 development suite, v1. Recovery expert must
succeed on all60 before composite qualifies; otherwise navigation only, compositeNA.
Evaluation milestones5,15,25; no invented per-epoch flight scores. Training-only
recovery seeds1500000–1500039; evaluation recovery1600000–1600059. Preservefinalseeds.
First control epoch must prove real full-model MPS update, resume, no new swap,
and verified NAS mirror. Bound children and stop on training failure.


## Active vision-learning-rate experiment (2026-11-06)

User authorized10 additional epochs starting full-run epoch76, visionLR3e-5,
otherLR3e-4. New isolated source a67ee828f9adc57df563821867363ab674d687fa at
`/Users/generator/ai/drone-levit-lr-001`; runtime `runs/levit-lr-001`;
tmux `drone-levit-lr-001`. Fresh optimizer for changed-LR experiment.
Coordinator launch.py trains1–5, evaluates20 existing development layouts, resumes
same optimizer/RNG for6–10, then evaluates20 again. Each training block max2400s,
each evaluation max900s. Errors or swap stop sequence; no automatic15-epoch phase.
Dataset/splits unchanged,256-frame full-vision chunks. NAS onceper epoch plus
verified evaluation copies under `/Volumes/ML_Checkpoints/drone-model/runs/levit-lr-001`.
Dashboard now new run, tmux `drone-levit-lr-dashboard`, port8765/log-loss.
Previous full-run epoch76:0/20 success17collisions3boundary exits; epoch83:
0/20 success12collisions8altitude exits. Completed results NASverified.
Do not duplicate detached jobs. Check coordinator/status and actualprocesses.

## Full LeViT memory-guard restart (2026-11-05)

First full run `levit-full-001` stopped at117seconds before epoch1 completed due
new system swapouts.512-frame short benchmark was not sufficient sustained proof.
Preserved failed run and receipts. Authorized replacement `levit-full-002` uses
same pinned f412 source,256-frame chunks,100epoch ceiling,28000second watchdog.
Tmux `drone-levit-full-002`; NAS `/Volumes/ML_Checkpoints/drone-model/runs/levit-full-002`.
Dashboard now targets full-002 with256-frame label. Check actual processes before
acting. Training must prove completed epoch and NAS mirror without new swap.

## Previous full LeViT launch (2026-11-05)

User authorized all model weights trainable, 100 epochs or eight hours maximum.
Studio checkout `/Users/generator/ai/drone-levit-full-001` pinned at
`f4125562e70b97375581057dc916a45de4b7c5fa`; detached tmux `drone-levit-full`.
Run `runs/levit-full-001`, starts from pilot epoch3 SHA
`7b30573c60548d941567a14674862d83e86b5f41ccb3d7880aecc69d7ef78381`, fresh optimizer.
Raw RGB compressed in RAM, full backbone gradients, vision LR1e-5 and other layers3e-4.
512-frame chunks measured563 frames/sec in three-update actual MPS benchmark,
26.45GB driver allocation, zero new swapouts; end-to-end epoch timing still pending.
NAS once/epoch at `/Volumes/ML_Checkpoints/drone-model/runs/levit-full-001`.
External watchdog28800s, internal budget and no-new-swap guard. Do not duplicate jobs.
Dashboard port8765 now points to this full-model run; automation remains paused.
Pilot completed5 epochs14.6min. Epoch3 development replay0/20:12collisions,
8altitude exits. Expert training replay separately in progress, all commands and
camera frames checked against original dataset. It is not learned-policy media.

## Active LeViT pilot (2026-11-05)

User authorized launch and live dashboard. Five-epoch, 3600-second maximum pilot
is running on Studio strict MPS in detached tmux `drone-levit-pilot`.
Pinned learner source `8406b0b912f7c95cc018202ef08cab61c1a9a51c` lives at
`/Users/generator/ai/drone-levit-pilot-001`. Runtime is `runs/levit-pilot-001`.
Do not launch a duplicate or modify the running source. Backbone is frozen;
spatial features cached in RAM; visual projection, telemetry, GRU and control head train.
Actual MPS optimizer-update and save/load continuation preflight passed.
NAS once-per-epoch versions: `/Volumes/ML_Checkpoints/drone-model/runs/levit-pilot-001`.
New swapouts stop training; external watchdog imposes one hour including preparation.
Status and epoch metrics are live at the existing Tailscale dashboard port 8765,
served by isolated `levit-dashboard.py`, tmux `drone-levit-dashboard`.
Previous dashboard process stopped; older results and files remain intact.
Offline validation uses expert previous commands and is not closed-loop success.
Flight evaluation and further epochs require review after this pilot. Automation remains paused.
Source PR: https://github.com/araysuter/Autopoilt-Drone/pull/5

## Current direction: LeViT preparation complete

The user authorized a new 20 Hz LeViT attitude policy with persistent GRU512
and fresh control-labeled data on 2026-11-05. Prepared model has 20,657,640
parameters and a level-hover initialization calibrated to this simulator.
Actual Studio MPS forward/backward and a 400-frame 20-second memory sequence
passed. Initialized checkpoint is verified on NAS. See [LEVIT_ATTITUDE.md](LEVIT_ATTITUDE.md).

Dataset collection is complete on isolated Studio checkout
`/Users/generator/ai/drone-levit-001`, pinned
`b87092905b8965c7092b4cc84fcea911d3a037d3`.
There are 120 training flights / 88,374 examples and 30 validation flights / 22,282 examples
across 20 families. All 150 expert demonstrations succeeded. These are expert
outcomes; learned navigation training has not started. The scheduled task
remains paused.

NAS and private HF publication completed and restored payloads were verified.
Version `aa0334bc640b932506515a9bbe33a4de3c2ae56be40fb8f55913654dc914a667`
is under `datasets/levit-attitude-v1/`. Publication source is
`01bf27953934e83d767b25988468ab3e5d878839`, separate from collector source.
The private bucket uses 28.31 GB of 100 GB. Prior dataset versions remain available.
Small QA/publication receipts are in local `.runtime/levit-attitude-001-receipts/`.

The following sections describe previous MobileNet experiments.

## Current direction: full-model fine-tuning viability passed

User requested unfreezing the entire existing model before adopting a much
larger EVA model. Prepare the isolated new arm described in
[FULL_MODEL_FINETUNE_PILOT.md](FULL_MODEL_FINETUNE_PILOT.md). A bounded three-update
raw-RGB/full128 MPS probe passed on isolated source cdcebe; all6.335M parameters
trainable, actual vision/memory weight changes, no new swap, ~0.7seconds per
window after warmup. Probe ended; it proves viability only, not navigation
improvement or full-trainer resume. Trainer acceptance and a measured pilot
are next. Keep existing results/checkpoints, data
splits and paused automation. The preceding epochs2–6 evaluation stopped at
its cap with40 common cases: epoch2=11 successes, epoch6=8, epoch1=7,
original=9. Eight cases per new policy remain unverified; no resume authorized
by this new model experiment and no promotion has been made.

## New interactive training authorization

Continuation LAUNCHED 2026-11-04T13:09:12Z, learner40572/coordinator40566
(historical launch PIDs; verify actual processes). Stage
/Users/generator/ai/drone-current-train/.runtime/current-policy-round-001/block-002-006.
Independent prelaunch PASS: ordinary latest07d39 exactly matches immutablef09
model/optimizer/all RNG/counters/identity/totals; only final-save memory snapshot
and cumulative wall time differ. CLI uses ordinary same-run path as required.
Stop epoch6,1800second cap with1755+45shutdown reserve; source remainsd3bd.
Epoch-one archives preserved. Estimated five additional epochs~23minutes.

User asked to begin a 50-epoch run or take a better preliminary step. Root
selected a reviewed five-additional-epoch continuation (epochs2–6) before
committing to the remainder, and informed the user. Current pilot f09 scored9/48
versus original11/48, with0/16 light-ground successes; offline loss alone does
not justify an unattended50. Resume exact current-policy state on pinned d3bd,
same data/architecture/optimizer/RNG/quotas, at most1800seconds for this block,
NAS once per epoch and no new swap. temporal_training owns preparation/launch;
failure_code_review actual preflight PASS authorizes launch without another
root prompt. No further block until flight review. Scheduled automation stays
PAUSED; this new interactive authorization does not re-enable it.

## Scheduling paused by user

Dashboard labeling fix deployed from GitHub commit9bb06a476a81c193c4c006b3e74f217c8a917550
as isolated /Users/generator/ai/drone-dashboard-ui/<commit>/dashboard.py,
PID50548 at deployment, Tailscale100.110.197.4:8765. Learner checkout remainsd3bd.
29 dashboard tests pass; actual API/served HTML verified pilot1/1, configured50
ceiling distinct, explicit last-training-update label, completed48/48 model and
parent evaluation. Existing novel results preserved. No training resumed.

Final already-running evaluation has now completed and stopped: new current-policy
epoch-one candidate 9/48 successes, 23 collisions, 8 boundary exits, 8 timeouts;
original parent 11/48, 27 collisions, 10 boundary exits, 0 timeouts. Shared wall
1,686.52 seconds, no swap growth; all native evidence and NAS copies verified.
Candidate is not promoted. Results published to current private dashboard.
Completion handoff SHA9a09bca5e99b193b14a5df5e35e19bcdd68b1e00560df7124a4e038bd6bdd0e8;
stopped handoff SHAbcdc72a646832260a9009d7b7fb92f89cbd8d5ca27fa5501a96a9c5ea81145cd.
Current-policy canonical private HF copy is verified: 975 objects / 5.44 GB,
bucket total25.14 GB; full source snapshots remain on NAS. Dashboard labeling
fix is separately authorized to show actual1/1 pilot rather than configured50
ceiling and distinguish training freshness from evaluation completion.

User requested the scheduled task be turned off. Automation
`drone-training-progress` was updated to `PAUSED` and confirmed by the app.
Leave the already-running bounded current-policy epoch-one evaluation intact;
its owner may finish verification, publication and handoff. Do not launch new
training blocks or further experiments from the paused schedule.

Updated 2026-11-03. The user explicitly authorized repeated, reviewed five-epoch
blocks, scene preparation in parallel, and a recurring follow-up in this chat.
Their suggested 40/48 successes is a rough milestone, not an exact stopping rule.
Aim for strong performance across scene types, then challenge a frozen candidate
on fresh layouts and appearances. Do not promise perfect navigation.

## Current control and learner

- Selected original control: epoch 98, SHA256
  `4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd`.
- Experimental learner: `studio-retention-001`, action-history memory with the
  existing MobileNet backbone, context 128. Epoch 3 latest SHA256
  `9161f64e76cd8397002b59ed376690a17e32d4d0a1af8c066e7e310e972e5e23`.
- Last complete development comparison: original 34/40; learner epoch 1 15/40,
  epoch 3 23/40. Epoch 3 had 5 collisions, 9 boundary exits and 3 timeouts.
  These are consumed development scenes, not unseen final results.
- Studio checkout: `/Users/generator/ai/drone-retention-train`, pinned commit
  `19abd25746bddac31eb168e27abe58dbf5d56df9`. Do not update this checkout while
  training or use a documentation commit as a new exact-resume identity.
- Run directory: `/Users/generator/ai/drone-retention-train/runs/studio-retention-001`.
  The trainer requires `--resume` to reference the ordinary checkpoint inside
  this run directory. Verify it against the immutable epoch snapshot first.
  Resume model, optimizer, counters and all RNG states; no weight-only restart.
- Initial new block: epochs 4 through 8, same data, architecture, optimizer and
  sampling, at most 1,800 seconds. It completed at 22:30:19 UTC in 1,198 seconds,
  adding 2,410 updates without new swap. Every epoch was verified against NAS.
  Review the new flight comparison before another block.
- Actual device must be Studio PyTorch MPS with fallback disabled. No Ubuntu or
  CPU training. Stop and diagnose new swap growth, nonfinite values or failed
  provenance checks. Existing swap usage alone is not new growth.

## Monitoring and ownership

Use Tailscale SSH: `/Applications/Tailscale.app/Contents/MacOS/Tailscale ssh
generator@generator`. Check live processes and detached sessions before starting
anything. Do not duplicate a healthy learner or evaluator. Keep unrelated AI,
SMI and other services intact. Scene/source preparation can proceed during
training; GPU evaluation waits until training ends.

Heartbeat ID: `drone-training-progress`, attached to this chat every 15 minutes.
Use the Codex automation tool to update or pause it. Check this document, the
latest runtime handoff and actual processes at each wakeup. Remain quiet when
nothing meaningful changed. Report block completion, meaningful improvement,
failure, or a required decision. The user has authorized continued blocks;
do not ask again for routine continuation within this scope.

The earlier two-epoch handoff is
`.runtime/retention-round-001/continuation-epochs002-003/compact-proof.json`.
The epochs 4–8 block started at 2026-11-03 22:10:22 UTC with learner PID 96429
and coordinator PID 96426. Its Studio handoff is
`/Users/generator/ai/drone-retention-train/.runtime/retention-round-001/block-004-008-attempt002/`:
`launch.json`, `command.json`, `coordinator.py`, and eventual `proof.json`.
These PIDs are historical launch identifiers; check actual live status before
acting. An earlier archived-path resume attempt was rejected before any updates;
its log is preserved. Attempt 2 uses the verified ordinary run checkpoint.
The isolated evaluation checkout is `/Users/generator/ai/drone-novel-eval`, pinned
to `efd626b939d2c030c03fbbf740ba51ee1dc9c981`. Its training-bound base source files
were verified byte-identical to source 19. Local combined evaluator/dashboard
checks passed: 64 tests. The private dashboard now runs from this checkout while
reading the existing learner's run directory; this did not change learner source.

Canonical protocol directory:
`/Users/generator/ai/drone-novel-eval/.runtime/novel48-v1`.
Its registration binds `development-manifest.json`, the unopened
`held_out-manifest.json`, and historical exclusions (1,743 excluded seeds from
16 checkpoint/cache/ledger/teacher references). CPU physical expert qualification
completed with 48/48 successes and no collisions or boundary exits. Its report
SHA256 is `ae0c56627224fd48abdeda47007b3e2d0055859eb2f3ebf5c85ca1caf1a345f6`.
This is an expert preview, not a learned-policy result. Final geometry remains
unopened.

The first new-scene comparison is authorized after learner completion and
successful qualification: original parent, actual epoch-8 latest, and the best
validation checkpoint if its model differs. Freeze all identities before any
student results. Up to four concurrent MPS workers; 144 flights/2,400 seconds
for three policies or 96/1,800 for two. Cache the parent's 48 controls only with
exact suite/loader/source/settings identity. The existing 34/40 controls are
not controls for the new suite. Preparation source and command notes are in
`.runtime/novel48-evaluation-prep/`.
See [the protocol](NOVEL_SCENE_PROTOCOL.md) for CLI and final-freeze details.

### Fresh current-policy pilot complete; reviewed flight comparison authorized

04:06 UTC heartbeat: actual learner handoff verified complete, one epoch /
482 updates / 271.85 seconds on Studio MPS; no new swap and all owned GPU
jobs ended. Independent smoke review passed before the pilot. Frozen original
parent unchanged; latest and best contain the same learned policy and are
verified on NAS. Immutable latest SHA
f09c6b5962f4959324fa85bf082dcd68cd99e769c43a09406ff824509267780a;
best c70bc3c7df6269c507b6ff8c64101b4b9b869f82de8bfb81f3eb4d567f697d1a.
Studio handoff current-policy-round-001/learner-001/handoff.json SHA
00773a44b13bb0481f523aab1762997daf57faf6ab3448a834dcb39f333105b5.

Separate current-policy validation: 8,161 endpoints / 20 episodes; teacher MSE
old appearance pilot .055594 -> new .038082, episode-balanced .052143 -> .039308.
This is offline fit evidence only, not improved flight success.

Root authorized memory_model to bind actual candidate/source/NAS/finite/idle
proofs and obtain failure_code_review actual-gate PASS, then launch prepared
100-execution / 96-unique-development-case comparison without another heartbeat.
One shared 2,400-second cap including both-role equivalence proofs, no retries,
no final scenes, original parent on identical 48 cases. No extra training epochs.
temporal_training owns private-dashboard switch to the new run and coordinates
with memory_model for subsequent separately labeled verified evaluation results.
HF canonical publication was approved on same-action reconsideration using
native user-message authorization records; low-priority IO is independent.

### Current-policy collection and encoding complete; learner smoke authorized

03:51 UTC heartbeat: collector completed 60/60 in 1,216.36 seconds, no retries
or new swap. Training 40 flights: 21 successes, 6 collisions, 8 boundary exits,
5 timeouts; validation 20: 10 successes, 3 collisions, 2 exits, 5 timeouts.
These are behavior-collection outcomes, not evidence of a newly improved learner.
24,942 observations / 23,092 eligible / 1,850 masked unsafe labels retained.
All 60 episodes have eligible endpoints. Raw NAS mirror verified 1,008 files /
5,444,712,527 bytes; receipt SHA
585d7e361e963833ad3295c31825ce967c45d78afe4fe025eda327c37567c3b5.

Actual MPS encoding, live parity and feature NAS mirror passed in 121.21 seconds,
no new swap. 429 files / 386,735,685 bytes mirrored. New train sidecar SHA
455e7063c3200d45d4162b1c1cfb9351657b86b3feb9581906dabe4ed32f4572;
validation 958437fc321e0480eadee6ca6d7f4183cce1da1422fa1aac2c1490264ba38c3a.
GPU released to temporal_training for preauthorized bounded resume/parity smoke;
only independent actual-proof PASS permits the one-epoch pilot, not extra epochs.
audit_dataset owns selective private HF publication independently of compute.

Two CPU-only teacher takeover checks succeeded from failed training prefixes
850006 and 850013 with exact recorded-prefix replay. These privileged teacher
recoveries are proof only, not learned successes or added weighted episodes.

New evaluation observer now captures the actual common NumpySession.predict
boundary for both original parent and temporal candidate; parent bypassed the
old ActionTemporalPlannerSession hook. Independent CPU review PASS. Worker
8d34ad83, proof runner fa8e7525, coordinator 31c06737 remain runtime-only.
Execution still awaits verified actual pilot, immutable identities and GPU handoff.

### Current-policy collection active; evaluation proof budget authorized

Latest live check in the 03:36 UTC heartbeat: 43/60 flights committed
(40 training, 3 validation), 849.9 seconds into the bounded full phase.
Collector and its detached coordinator are healthy; swapouts and swap usage
have not increased. Preflight passed independent review before this continuation.
Do not start a duplicate collector or competing GPU work.

Root authorized the future same-core chunk equivalence proof for both roles:
candidate and original parent each run two singles versus one count-two chunk
on development cases 0/1. Reuse chunk rows in the 96 unique scored cases:
100 actual executions including four duplicate proof flights, all within the
existing 2,400-second shared budget. Before execution, independently review
that passive instrumentation captures the parent prediction path as well as
the temporal candidate; empty or missing streams cannot establish parity.
This is protocol approval, not GPU launch approval. Actual verified pilot,
review gates and explicit GPU ownership handoff remain prerequisites.

### Current-policy preflight launched; full learner source published

Collector source4c223 pinned /Users/generator/ai/drone-current-collect.
Preflight LAUNCHED tmuxdrone-current-policy-preflight-001,1train+1val,360sec
shared watchdog. Runtime .runtime/current-policy-pilot-001/preflight-001.
failure_code_review independentlyreviewsactualproof; standingconditionalGO39+19
under1800sec onlyafterPASS, no retries/sourcechange/duplicatejobs.

Completecache/trainer/readersource published d3bd50599849738fab60ff49cfd343e05519b5cc
(tree1ffaad64929703adeb3942b55ab79d63fabf7056), reviewerPASS, root75testsPASS;
agentbroader97testspassed57.63sec. Separate /Users/generator/ai/drone-current-train
willstaypinnedd3bd. Oldsixcacheimplementationbytesunchanged from2dd.

sequence_data deploysnewlearnercheckout+finalactualRGBMPSencoding onlyafter
full40/20canonicalcollection+explicitGPUrelease. <=600sec/no swap/NASfullhash
mirror/liveparity/currentactor0de vsencoder4c proof. No repeatedpartialprobe.
temporal_training preparesfreshstudio-current-policy-001 original4c/3cb,
samefouroriginquotas/246325samples482updates/B512/LR1e-4. Verifyactual40old+
40currenteligibleepisodes andseed17cohortalloc30788/30794 (rounding), no fake50/50.
AfterfullcachePASS/GPUrelease runactual3+NASrestore2vs5+epoch0paritysmoke;
independentfailure_code_review PASS authorizesONLYfresh1epoch<=900sec.
No additionalepochs. Keepactiveagentsforhandoffs, don'twaitrootheartbeatifall
standinggatesPASS. Runtimeposthoc currentvalMSE vsoldV3epoch1 baseline may be
separate; oldvalcheckpointselectionunchanged.

memory_model preparesnewd3bddev-onlyregistration/CPUqualification (1worker/
600sec, nofinalgeometry) andfuture96candidate+parent comparison. Runtimecount2
chunk orchestration needsfocusedreview; native2dd two-caseequivalence measured,
newcandidateequivalence mayneed2additionalsingles asproof (notextrascores),
bounded2400total. NoGPUeval beforeactualpilotcomplete/gates. Noactivecoreedits.

### Current-policy pilot source reviewed; preflight deployment authorized

Root75combinedtests passed50.12sec, reviewer accepted collector and complete
cache/trainer/reader pipeline. Collector-only commit4c2236c5fc8991b16d8326c0fdb960796e8b393f,
tree441371d80093ef0169f0f9cdc75787e377742a4f. eval_audit owns separateStudio
/Users/generator/ai/drone-current-collect deployment/pin and1train+1val preflight,
shared360sec cap (actualactorreference validationcost), actualreservation/source/
actor0de/encoder4c/teacher002/NAS+GPUidle gates. Neverupdateproducercheckout.

RootstandingconditionalGO: afterfailure_code_review independentlyacceptsactual
preflightproof (arrays/action9/native128/source/no-swap), resume39+19 withsame
plans+checkpoint/source, oneMPSworker/shared1800sec hardcap/no retries. Reviewer
maytellcollectorPASS directly; don'twaitrootnextheartbeat. Preserveallpartial
outputs. No training untilnewactualRGBcaches/loader/RAM/MPS gates passed.
Newpipelinecode remainslocal untilrootpublishesnextcommit; oldsource2dd untouched.

### Next intervention: current-policy DAgger, preparation authorized

CPUposthocteacheranalysis complete1.05sec,1060valid/139unsafe_origin masked.
026near-goal candidatewaypointlengths.604/.507/.490xteacher vsparent.845/.698/.634;
046validlateobservations mostlypointawayfromteacher, notjustshortpoints.
Evidence reports .runtime/material-pilot-prep/epoch006-posthoc-teacher-001/.
Exactduplicatedtrainingtargetaudit464rows cosine.9986, weightedaverage length
99.98%parent, so generic cancellation/lengthpenalty notsupported asmaincause.
Concretecoveragegap: all40newappearanceflights fleworiginalparent4c007;
NO V3epoch1/6 realbehavior/actionhistories intraining.

Rootauthorizedminimal NEWcurrent_policy_collection.py/tests/docs byeval_audit:
40NEWtrain850000..39/20val950000..19 pendingfullreservationaudit, same20families/
materialprofile/base-correctivebalance, frozenV3epoch6actor0de209/context128/
realaction9/currentteacherquality002. Oldproducer/cacheimpl bytesunchanged.
2flightpreflightthenfull60 bounded1800s afterrootreview/commit+idleGPU. Optional
separate2TRAINONLY safeearlyprefix teacher-takeover physicalproof, nothiddenextra
trainingepisodes; reuseexistingcore. Noevaltracesaddedtotraining.

Combineold40parentappearance+new40current inexistingepisode-balanced newDAQ
origin≈12.5%each, old25%anchor/25%retention/25%oldDAQ unchanged. Exact246325
samples/482updates, same3cbfreshhead fromoriginal4c, samearchitecture/objective,
onefreshmatchedpilotonly afterdata/cache/MPSgates. Noresumingregressedepoch6.
temporal_training coordinatesdataadapter: retainoldcachevalidatorbytes, but
minimalexplicitnewtrainer/readercontractbranch inNEWcheckout allowedifneeded.
Nevermonkeypatch/relabelcurrentdataasoldprofile. Per-currentvalidationmetric
canberuntimeposthoc; oldcheckpointselectionconstant, mixture clearlylabelled.
Actualper-behavior allocation mustbeverified, zeroeligibleepisodes surfaced.

sequence_data currentlyownsapprovedFOURFLIGHTMPSchunkproof only, afterreviewPASS:
2singles+onecount2, source2dd/epoch6 cases0,1, passivefullstreamdigests,
550sactive+50sshutdownreserve. COMPLETEPASS227.91sec/GPUreleased:
exactRGB/state/action9/prediction/commands/fulltrajectory streams matchedtwo
cases across2singlesvsonecount2. Singles136.55sec vschunk91.24sec (1.497x
measuredtwo-casewallratio), no swap. ProofSHA978a2eab1f6a38e5e2170f669716bb6476c0bcf9af9aef0e0012d1a1d3da866e
at material-train/.runtime/chunk-equivalence-001/proof.json. No count4/8adoption.
Afterproof, sequence_data designs NEWcurrentpolicycacheadapter/encoder onactual
newRGB, preservingoldercachebytes/identity. No newcollectionGPU untilrootcommit.

### Current diagnosis: replays complete, expert comparison and efficiency proof next

All3instrumentedepoch6replayspassed101.92sec/strictMPS/no retries/no swap,
nativeendfields reproduced/sourceweightsunchanged, all25files274.36MB NASverified.
Local metadata .runtime/material-pilot-prep/epoch006-three-case-001/.
Traceanalysis SHA2603ece8a52bf3b09dfadd5e7e5c72ddf0b9e95570fd19893d33c1b07acf4af0.
016earlycollisionstillmoving~.44m/s.046 approached1.971m, thenmovedaway and
collided6.089m; last10smoved3.56m withoutnewbestprogress.026timeoutwasSTILL
PROGRESSING(last10spath2.87m/gained2.36m), final1.32m, no8cmstop/revisits;
candidatefirstpointmedian.199m vsparent same-statecounterfactual.282m.
DoNOTcallalltimeoutsstationarystalls orclaimmemory/routingcauseproven.

Active authorizednextwork:
- eval_audit CPU-onlyposthoccanonicalteacher labels onrecorded3actual10Hzstates,
  exactsource/teacherquality/scene, comparecandidate+parentshadowdirections,
  length/MSE/invalidlabels; <=600s, noGPU/replay/sourcechange.
- temporal_training read-onlyobjective/historydistributiondiagnosis; prioritize
  CURRENTpolicy DAgger onfreshtrainseeds vsisolatedlosschange, noepoch7/code.
- sequence_data runtime-onlyactualMPSchunk equivalence proof,2singlesvs1count2
  onconsumeddevindices0,1,epoch6immutable/source2dd; atmost4flights<=600s,
  PASSIVEobs/state/action9/prediction/command/pose streamdigests preferred.
  No core sourceedits. Mustreceivefailure_code_reviewPASS+verifyGPUidlebefore
  launching underrootstandingconditionalGO. Keepfullbefore/aftervalidators;
  preservenativereports/checkpoints, no retries/no swap. Actualtimingandnumerical
  proof required beforeadoptingcount4; CPUtoyproofaloneisnotsufficient.
- failure_code_review ownsreviewofthatboundedchunkproof, noGPUitself.
No furthertraining untilposthoc/traceevidenceguidesnewdata/objectivepilot.
Originalselected4c007 preserved. Existingheld-out970geometryunopened.

### Offline comparison complete; three-case trace gate approved

Offline reconciliation verified all96native reports; finalbest47 hadcompleted
postchecks beforeprocess teardown. Preservedoriginalpartial/95accepted/
2390.52sec interruptionrecord; no replay/fakedexit0. Supplementalproof
6d5ee47baa32033584f0e98bbeddfd1eba45b326455a8ff6782e74c96f9d46a2.
Fullscores latest6=1/48(19collision3bounds25timeout), best5=2/48
(23collision7bounds16timeout), parent11/48. Bothlostall5epoch1successes
ANDall11parentsuccesses;zeroof19epoch1timeoutsrescued. No unchangedtraining.

Root readboundplan andapprovedtrace execution02:40UTC:
Studio material-train/.runtime/epoch006-three-case-001/bound-plan.json
SHA04aa797d4fb989c1ff61051ec04093c2e5f7a7b3d91e1321f66e5f705c6faaab.
root-gate.json SHA29b4ea514d046a20b49df0f647d718191f7ac7546b7efdcdee2a0469314b5f00.
ActualGPUidleverified; source2dd4/runtime8c51df05/epoch6CP0de209 unchanged.
eval_audit ownsdetachedlaunch/execution; checkprocessesandoutputbeforeaction.
Exactly3cases960016/046/026, parent-shadowON/posthocteacherOFF,600sec,
512MiBtracecap/no retries, actualNASmirror. These casesnowcollision7.1958s,
collision52.6625s, timeout60s respectively; originalpredeclaredlistpreserved.
No moretraining/newsceneGPUwork untiltracesreviewed. Nativeendfieldscompare;
historicalfullpath/commands unavailable, do notclaimequivalencebeyondproof.

### Current stage: more training regressed; stop unchanged recipe, trace failures

Continuation comparison coordinator STOPPEDpartial at2390.52sec within2400cap,
95/96accepted. Latest6FULL48=1success/19collision/3bounds/25timeouts, worse
thanepoch1=5/48 andparent11/48. Noepoch7orfurtherunchangedtraining authorized.
Best5accepted47=2success/23collision/7bounds/15timeouts, case47interrupted.
However finalbest47native report existscomplete/verified+logprintedcomplete
beforecoordinatortermination. memory_model is OFFLINEvalidating/reconciling
allpostchecks/hash/identity; preserveoriginalpartialprogress/interruptrecord,
neverfakeexit0. Ifvalid, supplementalcompletionproof+fullmerged/dashboardexport;
otherwise reportmissingproofbeforeanyboundedmissingcasefollowup. NoGPUretryyet.

Rootauthorizedeval_audit deployPREPAREONLY reviewedruntime replay8c51df05 on
Studio, fixedcases960016/046/026 andepoch6immutable0de209. Mustwaitwholecomparison
completionproof, bindnative48+summary/plan/source2dd/registration/checkpoint.
Parent-shadowON(counterfactualonly), posthocteacherOFFinitially. Sendrootboundplan
SHA/fields+GPUidleforgate review; then3actualMPSreplays<=600sec/no retries/NAS.
No sourcecheckoutchanges. Script/localhandoff .runtime/material-pilot-prep/
replay_epoch006.py, REPLAY_EPOCH006_HANDOFF.md, epoch006-replay-preparation.json.
Independent6CPUtests/reviewerPASS. Loggingispassive; nativeendoutcome/steps/
distance reproduce, original fullpath/commands unavailable acknowledged.
Goal diagnoseactualcommands/progress/reversals insteadofassumingstationarystalls,
8cmshrinkage, loops ormodelcapacity. DoNOTrepeatmoreepochswhilethisisunresolved.

### Current stage: epochs2–6 complete, latest/best flight comparison authorized

Block completed01:43:54UTC in1206.81sec, epochs2–6/2410newupdates/2892total,
no epoch7. Allfive local+NASversions/source/finite/parent/no-swap verified.
Latestepoch6 SHA0de2099d27903cac40b4b94d9b2ddf6043c4e2672ae34395da4ad36e633cd382;
oldvalidation-bestepoch5 SHA145d4c85995c452cc394751ef547c829d6a301d8aab44b5f98062510ffde7901.
Modeltensorsdiffer. Handoff .runtime/appearance-round-001/block-002-006/handoff.json.
Oldval6=.00900562; newappearanceMSE6=.0175389; oldvalbest5=.00874660.
No navigationimprovement inferred fromloss.

Root01:51heartbeat reactivatedmemory_model with explicitGO to run96newcandidate
flights(latest6+best5),2400sec/4workers afterindependentcompletiongates, exact
verified48parentcacheoriginalepoch1carrier/rows retained. Runtimecontinuation
dispatcher9bc72385/helper30c2136f reviewedPASS, changed/missingresumedrowsreject.
No newparentflights, noepoch7. Publishfullverifiedsummary tocurrentnewrun,
includeepoch1pairedsuccesschanges andoutcomesof19previous timeoutcases.
Checkliveprocesses/handoff; do notduplicate ifalreadylaunched.

Read-onlyfailureanalysis saved .runtime/material-pilot-prep/v3-epoch001-failure-analysis.json:
15/19timeoutsnewrelativebotholdV2models,15families,medianenddistance2.101m,
nonewithin.5m. Noonlinewaypoint/commandtraces, so stationary/loop/8cmcauseunproven.
Inspectedmaterialteacherlabelsnotcollapsed. Collision→timeout is NOTa rescue.

sequence_data nowprepares runtime-only fixedpolicychunk feasibility usingexisting
CLIcount toamortize~50sec/provenanceoverhead, noGPU/deploy/sourcechanges until
rootequivalencegate. Current96evaluation mustremainunchanged/uninterrupted.

### Latest decision: completed V3 epoch1 evaluation, one continuation block

All96 flights completed1787.60sec, no missingcases/no swap, source/checkpoints/
NASverified; dashboardnewrunupdated. V3epoch1:5success/22collisions/2bounds/
19timeouts. Parent:11success/27collisions/10bounds/0timeouts, exactsameoutcomes
as priorbaseline. Originalremainsselected; no claimed navigationimprovement.
LatestexportSHA04dcb23aff6990402f2396d959a5f767c7d260bb7a365e457bd89d4e0c2b8e7a.
Completion local .runtime/material-pilot-prep/v3-novel-development/completed/
comparison-completion-handoff.json; timing-summary.json nexttoit. Medianoutside
rollout time~51–55sec vs~9sec oldrun, cause notindividuallyprofiled.

Rootauthorized ONEcontinued5epochblock1→6 onexisting2dd4/data/objective,
max1800sec, exactordinarylatestresume(corestatevsimmutable59bede),482updates
perepoch/B512/LR1e-4/NASperepoch/no-newswap. temporal_training ownslaunch;
LAUNCHED01:23:47UTC learner67328/coordinator67323. Runtime
material-train/.runtime/appearance-round-001/block-002-006/{launch.json,command.json,proof.json}.
Checkactualprocesses/handoff, neverduplicate. This is firstcontinuationblock
fornewappearance data. No furtherunchangedblocksifthisdoesnotimproveflight.
eval_audit doesread-onlytimeoutanalysis vsparent+oldV2results, noGPU/replay.
memory_model preparespostblockevaluation withsame2dd4registration andverified
freshparentcache; latest6+valbestifdifferent,96candidateflights/2400sec iftwo,
48/1800sec ifone. NoGPUevaluationuntiltrainingdoneandverifiedgate. Keepstrict
source/cacheidentity; no activecheckoutoptimization. Stallanalysis willguide
nextdecision.19timeouts areobserved, exactmechanism notyetestablished.

### Latest backup and evaluation checkpoint

Canonical material raw HF publication COMPLETE in existingPRIVATEbucket
araysuter/Autopoilt-Drone, datasets/material-pilot-001/
018c7260f9be58b29a5ac098ec889aafb3dfa245bace5d29cf5b41059d38390a.
1001objects/5,444,817,123bytes includingcompletionmarker;1000payloads
restored/SHAverified onStudio, markerlast, privacyverifiedbefore/after.
Projectedbucket19,693,346,171bytes below100GB. NASraw996files preserved.
Proof collectioncheckout .runtime/material-pilot-001/hf-publication-001/publication-verification.json
SHAccded4b341dbb55cf6d4c209d8129e1a6551b8a43aac05a9ec9f42e7ff7ef9b8.
The earlierapprovalrejection wasresolved bysame-review exactuserauthorization;
no blockerremains andno bypasswasused.

At01:06UTC evaluationstillhealthy73/96flights after1397sec, zero newswap.
Candidate36complete/4success vsparent37complete/8success, unmatchedpartial.
Do NOTtreattheseasfinal orstartanotherlearner.1800sec capunchanged.

### Current stage: epoch1 complete, paired evaluation running

Pilot completed1epoch/482updates in264.04seconds and STOPPED beforeepoch2.
Source2dd4 remains pinned. Immutable latest59bede13314d866f2a8ab477cb727a65cbdccbacdcd798eaf9a929832cb88304;
best8ddf376eaebb46f8b50386549da7d952c148ceaef703e52e98cd8f730a4878ec.
Exactsame model/optimizer/RNG; source/parent/finite/NAS/no-swap allverified.
Local candidate proof:
.runtime/appearance-round-001/learner-preparation-001/candidate-verification.json.
Trainobjective.00706356; oldvalidation.00988666; newappearanceMSE.0202138.
These losses are not navigation success evidence.

Independentgate passed and rootstandingconditionalacceptance applied.
96fresh pairedflights now running:48candidate+48originalparent,4workers,
1800sec cap, coordinator51014/tmuxv3-appearance-epoch001-comparison.
Output /Users/generator/ai/drone-material-train/.runtime/novel48-comparisons/v3-appearance-epoch001.
Read progress.json/log/processes. At496sec26/96 complete(13each), stillpartial.
Do NOTstarttraining/duplicateevaluation orsilentlyextendwallbudget.
Frozenplan2bb38a3571fb15cc81eb6d85c2ce2c749c15842edd96c50f605f341acae60396.
Launchhandoff .runtime/material-pilot-prep/v3-novel-development/comparison-launch-handoff.json.
Oncompleteverifyfull48perrole/NAS/source andpublishonlynewrun'snovel-development.json.
OldparentcachewasNOTreused, all960000developmentconsumed, no970finalopened.

HF uploadworker was rejected beforeexecution byautomaticapprovalreview for
missing evidence ofspecificrawpayloadauthorization. NoHFobjectsuploaded.
Root supplied actualuserquotes authorizing alltargetedtrainingdatasets in
theidentifiedprivate araysuter/Autopoilt-Drone bucket, plus100GBcap/singleiteration
constraint, to SAMEagent/SAMEreviewforreconsideration. Neverbypass viaotherpath.
Reconsideration SUCCEEDED withactualuserquotes onSAMEworker/action; uploadPID55532
launched,nice19/16MiBspayloadcap/noGPU. No userreconfirmationneeded.
NAS all996files rehashedverified; uploadstillinprogress, no completionclaim.

### Pilot now running, collection and feature gates complete

Live training runstudio-appearance-001 onStudioMPS source2dd4, coordinator46561,
learner46564. Oneepoch only,482updates,900sec cap; noepoch2authorized.
At00:37UTC261/482updates, no new swap. Read actualheartbeat/processes now,
do not treat these historicalPIDs/counts as current. Independentreviewer approved
smoke: exactNAS3+2vs5, initialoriginalparentparity0error, frozenweights/source
unchanged, finite/no-swap. Runtime learner-001/proof.json andsmoke/proof.json.

Collection complete435.45sec:40train+20val,18,737observations,16,183eligible;
2,554invalidteacher observations kept/masked. RawNAS5.44GB hashverified.
Featureencoding+NASverification87.35sec,290.56MB; maxliveparityerror5.01e-6,
zero new swap. See local material-cache-handoff/studio-encoding-receipt.json.

Dashboard nowPID48619 from2dd4 andnewrun atsame100.110.197.4:8765, read-only
Tailscale-only. Oldresultsnotcopied. It exposesglobal50epochceiling, notactive
blocktarget; the actual command stopsafter1. Do notmodifyrunning source tofixlabel.

memory_model freshV3noveldevelopmentregistration+CPUqualification COMPLETE:
48/48teacher success, identical48 geometry/appearance/initialRGB toconsumed
olddevelopment. Runtime material-train/.runtime/novel48-v3-development-001.
Fresh96flight comparison(candidate+originalparent)1800sec,max4workers prepared;
rootconditionalauthorization NOWgiven to memory_model: independentlyverify
actualepoch1complete/finite/NAS/source/checkpointhashes/no-new-swap/GPUidle,
latest/bestmodelidentity plusnewregistration/qualification, thenfreezeandlaunch.
Do notwaitnextheartbeatifallPASS. Failurestopswithreport. No modelpromotion
or additionaltrainingepochs implied. Publishcompleteverifiedresult tonewrun.
No finalgeometryopened. Do notreuseoldparentcacheundersilentlychangedloader.
audit_dataset nowpublishesONEcanonicalnewrawmaterialiteration directlyStudio
toexistingprivate HF, quota<=100GB, no duplicatefeatures/checkpoints, no deletion
ofoldreferenceddata; uploads MUSTNOTgate training/evaluation.

### Latest runtime pipeline state

Source pipeline committed at2dd4cff6c2fd9c37866cda0a05fb7c2a812b6e0d
(tree715989b157b7eee3c42b71686da70d1d3b7c82ab); root83combined tests passed.
Collector stays pinned1cc0f1f6 in /Users/generator/ai/drone-material-collect.
New learner/cache checkout /Users/generator/ai/drone-material-train stays2dd4.
No edits to either pinned source checkout.

Actual two-flight preflight passed21.51sec, one train+one validation, both
student successes; all15arrays/realRGB/labels/actions validated, no new swap.
Full reservation union1838seeds excludes840/940 pilot blocks. Runtime:
drone-material-collect/.runtime/material-pilot-001/preflight-001.
Raw manifests: drone-material-collect/datasets/material-pilot-001/
train/manifest.json and validation/manifest.json. Both collecting after preflight.

Standing root execution authorization and GPU ownership sequence:
1. sequence_data actualMPS feature probe PASSED2.68sec, errors3.58e-6/3.22e-6,
   no swap; verifiedNAScopies. GPUreleased tocollector. Proof at
   drone-material-train/.runtime/appearance-round-001/encoder-preflight-001/proof.json.
2. eval_audit full60 continuation LAUNCHED tmux drone-material-collection-001,
   remaining39train+19val, one worker,900sec overall collection cap/no retries.
   Runtime drone-material-collect/.runtime/material-pilot-001/collection-001.
   Root reviewedpreflight/probe. Preserve failures/partialstatus; NAS copies.
3. On full60verified+GPUrelease, sequence_data builds realRGB MPS caches
   with600sec helper cap, livefeatureparity, verifiedNAS backup.
4. temporal_training binds finalsidecar/proofhashes, then runs5update
   MPS/NASrestore/exact3+2vs5 smoke, freshoriginquotas. Root authorizedsmoke.
5. Root conditionally authorized freshoneepoch900sec pilot after ALLsmoke
   gates PASS and independent failure_code_review reads actualproof and confirms
   exactNASrestore3+2vs5, epoch0parentparity, finite/source/no-swap. SendPASS
   directlytemporal_training; no needwaitrootnextwake. Stoponanyfailure.
   No further epochs or promotion authorized without outcome review.
No overlapping GPUjobs; agents coordinate ownership. Never duplicate stages.

Runtime helper handoffs locally:
.runtime/material-cache-handoff/encode-material-pilot.py
.runtime/appearance-round-001/learner-preparation-001/HANDOFF.json
memory_model prepares explicitnewloader registered noveldevelopment comparison
on sameconsumed48descriptors, freshoriginalcontrols preferred; noGPUyet.
NewV3reader source checks are accepted; oldcanonicalregistration must not be
silentlyused withchangedsource. Final970 geometry remainsunopened.

### Live implementation handoff after user Continue

Collector-only source committed and published at1cc0f1f6ddc18c8f96893a8eedb1f16fdab8e01c
(tree6663c2db03e8355dd7d903c3f34a381ba2de83ce). eval_audit owns separate Studio
checkout drone-material-collect and a two-flight MPS preflight with source,
reservation, teacher and RGB/15-array checks. Do not duplicate its job. Full60
collection waits for root review of preflight; planned40train and20validation,
seeds840000..39/940000..19 require audited exclusion union. One worker,900sec
collection cap; incomplete manifests remain incomplete, never relabeled.

Root combined47tests passed; reviewer accepted collector and cache/sampler/trainer.
sequence_data finalizes full producer/cache integration and runtime encoding commands.
memory_model finalizes strictV3 evaluator reader/tests, noGPU. temporal_training
prepares runtime-only5update MPS/resume proof and fresh1epoch command, noGPU yet.
Commit final training source before new learner checkout; no edits to pinned jobs.
The GitHub transient update_ref error recovered; current branch head above.

### Current next step: training-only appearance pilot

The paired appearance diagnostic is COMPLETE, 12/12 once, in 81.21 seconds.
Original colors: 9 successes, 2 collisions, 1 boundary exit, zero timeouts.
Same layouts with shifted colors: 3 successes, 6 collisions, 3 boundary exits.
Seven original-only successes, one shifted-only, two both-success, two both-fail.
This supports appearance sensitivity on the twelve base/unreflected cases;
it does not isolate the memory-training regression or explain the entire48.
Studio source0015a5026960bd62af0e98a0d5036ef7c910ae65 remains unchanged.
Report SHA2566c48569ccb17b732b9a242e0d2a1f03985e502bcd84c023918c81316048e4521.
Runtime: /Users/generator/ai/drone-appearance-eval/.runtime/appearance-control-001/
Read exit-status.json/runtime-handoff.json, not the stale11/12 progress snapshot.
NAS recovery-round-002/appearance-control-001 contains verified report/provenance.
No swap growth; worker exited. No new training has started.

Root authorized a SMALL appearance-data pilot after this evidence. Active agents:
- eval_audit: versioned training-only material recipe/environment/collection,
  fresh disjoint training and validation geometry,20families, bounded pilot.
- sequence_data: actual changed RGB encoding and narrow explicit cache metadata
  compatibility; never relabel old features as color augmentation.
- temporal_training: implement minimal explicit old/new DAgger origin quotas
  in sampler/trainer, coordinated with sequence_data, plus tests; no GPU yet.
- failure_code_review: review new data/cache boundaries before deployment.

Do not duplicate these tasks. Code remains local until reviewed and committed
through GitHub plugin, then direct Studio deployment to a new pinned checkout.
Existing frozen caches cannot learn unseen pixel appearances by more epochs.
Preserve original-skill retention; new material values must not copy evaluation
palettes. All views of one geometry stay in one split. Do not train on960/970.
A new run/data identity is required. No gated architecture change in this first
appearance-only pilot; residual regression remains a separate hypothesis.
Selected pilot: fresh zero-residual head, same original parent/context128,
seed17; fresh optimizer/RNG/run identity. Sample .25 legacy parent anchors,
.25 actual-action retention, .25 old DAgger, .25 new appearance DAgger.
Fixed246325samples/482updates, batch512/LR1e-4, one bounded epoch with flight
checks before extension. New appearance targets use canonical teacher, never
distill parent failures on new colors. Architecture/gating unchanged.
GitHub source head still0015a502. Docs-only commit4112cd7c4f8d28c80ce724d1280e6ee51d96ee9d
(tree6801e80dc713374adc9476356dcbd2633212d71e) exists, but two update_ref calls
failed with transient GraphQL errors. Recheck actual head before publishing;
local handoff is newer than that orphan commit. No CLI push fallback.
Full novel results are verified on NAS and published separately to dashboard;
legacy40 remains unchanged. Completed proof:
.runtime/novel48-evaluation-prep/deployment-efd626b/completed/completion-handoff.json.

### Completed novel comparison and appearance diagnosis

The full comparison completed in 1,215 seconds with zero new swapouts. All three
roles completed 48 courses. Epoch 8: 0 successes, 20 collisions, 16 boundary exits,
12 timeouts. Epoch 3: 6 successes, 18 collisions, 10 boundary exits, 14 timeouts.
Original parent: 11 successes, 27 collisions, 10 boundary exits, zero timeouts.
The original remains selected. Do not launch unchanged epoch 9 training based
on falling training loss; closed-loop performance regressed.

The predeclared 12-course original-appearance control is now implemented and
reviewed with no material blockers. Root reran 52 focused tests successfully.
See APPEARANCE_CONTROL_DIAGNOSTIC.md. It uses identical base/unreflected layouts
with original seeded colors; completed shifted-parent outcomes are reused.
Run from a separate pinned checkout after complete benchmark verification,
strict MPS, maximum 600 seconds with a process watchdog. No final scenes open.
The diagnostic has not yet run at this source commit.
The root owns source/deployment; the memory_model agent verifies and publishes
the completed novel summary separately to the existing dashboard run.

The following launch details are history; the 144-flight job is complete.

### Active comparison and next wakeup

The first 144-flight comparison launched detached as coordinator PID 13971,
tmux `novel48-block004-008`. First complete MPS reports from all three roles
passed source/checkpoint/NAS verification. This verifies execution, not successful
navigation: the first course produced two collisions and one timeout.

- Evaluation output:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-comparisons/novel48-block-004-008`.
- Live progress: `progress.json` in that directory; wall cap 2,400 seconds.
- Coordinator log:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-orchestration/comparison.log`.
- Studio launch handoff:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-orchestration/launch-handoff.json`.
- Local handoff:
  `.runtime/novel48-evaluation-prep/deployment-efd626b/launch-handoff.json`, SHA256
  `804896d526a309e4962f8f62c7d4ed7211fb43b788c9476f34d3da9d54ad47fa`.
- Frozen selection plan SHA256:
  `9ffa4c15918e4d7cb4ff27805c0c7f906f5624f64394546ab09b2b776aba11ba`.

Epoch 8 latest is `cefe80fb47c38a3f223ac66da6b5d43305f29a6df007e7a45112cf81f88362e5`.
Validation best remains epoch 3, artifact
`1deb620afcb1e5f57cbc36cb8a79dc12fe69095a075b109bf9846635393edcf7`.
The full immutable paths and all epoch-4–8 proofs are in
`.runtime/retention-round-001/block-004-008-attempt002/handoff.json`.
At the end of this block the ordinary resumable `latest.pt` SHA was
`6df23f126de785b7d27bb8046ac9d833e15d030a4ea55fcb4d39f98d53c39519`.
Ordinary and immutable files can differ in bookkeeping bytes; verify exact
model/optimizer/RNG/identity/counters before resuming rather than requiring their
whole-file hashes to match.

On the next heartbeat, check actual processes and live progress first. If still
healthy, do not duplicate it or start training on the same GPU. On completion,
verify all 48 unique cases per role, merged reports and NAS copies, then publish
the separate `novel-development.json` to the current learner run directory while
preserving legacy `evaluation.json`. The coordinator writes the new summary in
its output directory; publication to the dashboard run is a distinct step.
On partial/failure, preserve reports, inspect the cause and list missing cases;
do not silently extend the cap or retry navigation failures until they succeed.
Then compare latest/best/parent across families and palettes before choosing
the next training block or targeted data intervention. No epoch 9 is running.

At a partial 29/144-flight check, all three policies struggled (latest 0/9,
validation-best 1/9, original 1/11). Counts are unmatched and incomplete; do not
use them as final scores or infer the cause yet. If this persists, continuing
unchanged training alone is not the only hypothesis. A separate appearance
diagnostic is being prepared locally by `eval_audit` and reviewed by
`failure_code_review`: predeclared development indices 0,4,8,...,44, identical
geometry/spawn/state/camera/dynamics, original seeded training appearance instead
of the shifted palette. Reuse the shifted original-parent controls from this
completed benchmark; after it ends and the diagnostic is reviewed, evaluate
12 additional original-parent controls. No diagnostic GPU work may overlap the
current comparison and no active source is modified. Treat this as a conditional
diagnostic, not a fresh test. Use its evidence to distinguish appearance from
layout deficits before choosing new training-only examples/augmentation.

## Scene splits and evidence

Keep the existing 40-course suite (650040–650079) as a retention/development
reference. Preserve the old unused final seeds 700120–700199.

An isolated new evaluation suite is being implemented with 48 development cases
and a separately reserved 48-case fresh confirmation set. Proposed seed blocks
960000–960047 and 970000–970047 require a full lineage/ledger overlap check before
use. New layouts, mirrors and color palettes use explicit versioned descriptors.
Keep physics, camera and student input/action contracts fixed initially. Do not
render or inspect the fresh confirmation scenes before freezing a candidate.
Expert geometry may validate task feasibility but must never enter student inputs.

Repeatedly evaluating the same 48 cases makes them development evidence. Never
train on them or quietly relabel them as untouched tests. Build additional
DAgger training scenes using separate seeds, targeting failure families and
near-goal recovery rather than copying evaluation layouts.

When development performance is strong and stable, freeze checkpoint and
settings before a fresh confirmation set. Compare the original parent on the
same scenes. If that set's failures guide further work, mark it consumed and
reserve a new set for subsequent confirmation. Fresh colors/layouts within
these procedural families are evidence of that kind of generalization, not
proof of arbitrary outdoor or real-flight capability.

## Decisions between blocks

Use actual successes, collisions, boundary exits, timeouts and family-level
retention alongside validation loss. A lower waypoint loss is not sufficient:
epoch 2 rescued a case that epoch 3 subsequently lost. Keep the original control
and prior candidates intact; distinguish the active experiment from a promoted
model and from the dashboard's most recently evaluated checkpoint.

Continue in five-epoch blocks when results justify it. Persistent regressions or
two blocks without improvement call for diagnosis and targeted training-only
DAgger/recovery supervision, not unlimited repetition of the same recipe.
Near-goal path consistency and the controller's 8 cm waypoint skip rule are
measured issues. Larger CNNs remain an untested hypothesis.

Keep each run bounded and retain the current trainer's 50-epoch ceiling until
reviewed explicitly; report any real limit instead of silently changing it.
No exact success count triggers automatic promotion. Strong results on fresh
sets warrant a summary and pause of the heartbeat; unresolved deficits warrant
an evidence-based next experiment or a clear user decision.

## Storage, dashboard and source

Checkpoint once per epoch to verified mounted NAS storage at
`/Volumes/ML_Checkpoints/drone-model`; preserve immutable versions and receipts.
Do not create a local directory pretending to be a missing NAS mount. The NAS
has a 2.5 TB allocation. Hugging Face is limited to 100 GB; publish canonical
iterations selectively and do not make uploads a prerequisite for GPU work.
Datasets/checkpoints download directly on Studio, never through the user's Mac.

The read-only dashboard is `http://100.110.197.4:8765/`, bound to Studio Tailscale.
Show complete normal evaluations with checkpoint and suite identity. Do not
replace full-suite scores with a selected diagnostic subset. Archive old exports.

Use the GitHub plugin for commits, pushes and PR changes. Source branch is
`dagger-recovery-round-002`, draft PR #2, stacked on `memory-context-audit`.
New scene evaluation code belongs in a separate checkout with explicit loader
and adaptation hashes; never weaken checkpoint/source checks to accept it.
Keep datasets, checkpoints, runtime artifacts, credentials and environments out
of Git. NAS history and the active Studio source must remain recoverable.

Currentlearnerbranch decision: temporal_training ownsminimalexplicitSIDECAR-schema dispatch in recovery_training; memory_model ownsreader conditionalnewsidecar/source-hashvalidation. Newadapter bysequence_data; oldcacheimplfilesunchanged, samearchitecture/sampler/objective/freshV3runidentity binding allnewrefs/source. NoGPUuntilnewsourcecommitted+reviewed.
