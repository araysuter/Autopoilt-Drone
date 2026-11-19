---
license: other
language:
- en
---
# Approved 363-route simulator dataset

This private dataset contains simulator-generated camera and control histories from 363 reviewed routes: 203 train, 140 validation, and 20 development. Route membership, review revision, training eligibility and original splits are retained in the catalog and per-split plans. The catalog retains prior-pilot eligibility flags as provenance; newly collected, qualified train flights use the train split for eligibility. Development data and teacher references are evaluation-only. Do not redistribute without permission; no public license is granted here.

RGB frames are generated in simulation and processed by the Stella VSLAM monocular visual-SLAM engine. The map is an egocentric, nonmetric landmark/trajectory raster; visual tracking can fail and scale is not guaranteed. These are real visual-SLAM outputs applied to simulated images, not physical drone flights or evidence of real-world navigation. Per-flight QA is stored separately from learner inputs. Consult each flight's tracking status and QA before using it, and do not use privileged simulation state or teacher references as model observations.

Policy images and rasters are 224 by 224 pixels. The synchronized native 448 by 448 simulator RGB frames are retained as packed JPEG bytes with per-frame offsets, so the visual-SLAM input can be reconstructed; camera calibration and SLAM pose/latency QA accompany each flight. Learner records contain timestamped RGB, a three-channel map raster, 13 state features, and normalized three-axis velocity/yaw actions bounded to [-1, 1]. Exact simulator/engine version, sensor configuration, scenario, seed, and provenance belong to the recorded collection manifest; no stronger hardware, safety, or deployment claim is made.

Accepted flights include normally SLAM-qualified flights and explicitly marked short cold-start recovery examples. The latter are limited to cross-track late corrections or near-goal overshoots with a smoothed path at most 1.15 m and at most 80 controls; they may contain no tracked frames. Their original tracking states and camera frames remain intact. The archive completion manifest reports each split's qualified-flight and cold-start counts, tracked frames, and total frames; it does not present cold starts as successful initialization.
