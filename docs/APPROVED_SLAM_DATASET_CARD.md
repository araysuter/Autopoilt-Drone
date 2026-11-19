---
license: other
language:
- en
---
# Approved 363-route simulator dataset

This private dataset contains camera and control histories for 363 approved simulator routes. The 203 training routes provide supervision. The 140 validation routes measure action error, and the 20 development layouts supply the environments for closed-loop evaluation. The catalog records the original splits, seeds, approval revisions and earlier eligibility flags. The new training flights use the training split's eligibility. Redistribution requires permission.

Each policy sample includes a 224×224 RGB frame, a 224×224 three-channel map, 13 mission and inertial features, and a normalized three-component velocity and yaw-rate command. The archive also holds the original 448×448 JPEGs and camera calibration. Byte offsets identify each exposure in its packed JPEG stream. Stella VSLAM processes these exposures in capture order at a target of 20 Hz. Its sparse monocular landmarks describe visual evidence in map-relative units. Empty regions can include unobserved space and surfaces with few visual features.

Flight QA records goal completion, obstacle clearance, timing, tracking state and estimated pose. Privileged simulator quantities in QA support analysis. The learner reads the explicitly identified policy observations and action labels. Map lineage identifies a fresh map after a tracking reset. Submission and completion timing record how closely each replay met its 20 Hz target.

A flight with sustained tracking meets the qualification criteria in its split manifest. A separate cold-start label applies to short cross-track or near-goal recoveries of at most 1.15 m and 80 controls. Other physically successful flights can carry a degraded-tracking label. All three groups preserve the observed tracking state, including zero rasters while the mapper is unavailable. The backup manifest reports each group's flight count and the number of tracked and total frames per split.
