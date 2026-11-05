# LeViT attitude dataset and model

The new simulator-only contract is `levit224-gru512-state13-prevaction4-attitude20hz-v1`.
The policy consumes 224px RGB, physical state13, previous normalized action4
and persistent GRU512 state. Each drone owns its recurrent state and resets it
at the beginning of a flight. Predictions arrive at 20 Hz. Each transition
runs twelve 240 Hz attitude-control/physics steps.

Outputs are target roll and pitch angles (bounded ±0.35 rad), yaw rate
(±1 rad/s), and collective body-z thrust as a fraction of simulated maximum
thrust. The simulator converts these into motor RPM using its attitude
stabilizer. This interface has no real-vehicle bridge.

The LeViT ImageNet classification heads are replaced with a spatial visual
projection, telemetry encoder, persistent GRU512 and four-output control head.
Total parameter count is 20,657,640. Small output-layer weights and a throttle
bias calibrated to hover (4/9 of maximum collective thrust for this simulator)
produce initial near-level hover commands. Other new layers use standard
random initialization. These initial weights require navigation training.

## Verified model preparation

On Studio PyTorch 2.8 MPS, the official pretrained LeViT backbone loaded,
forward inference and full-backbone backward passed with finite gradients,
and initial commands matched the expected hover baseline. The initialized
checkpoint was saved locally and verified against the mounted NAS copy at
`models/levit-attitude-001/initialized.pt` under the existing drone-model root.
Checkpoint SHA256 is
`dcb396d1a888726b15d06d88af7e71aadc682104c6b68ecbd971ecdb284b003f`.

A synthetic batch-four benchmark measured 7.46 ms per batch over 40 warm steps,
about 536 aggregate frame evaluations per second on the Studio. This excludes
video decoding and networking. Jetson performance and learned navigation
quality remain unmeasured. No new swap activity was observed during the probe.

A real 400-frame (20-second) training sequence also passed forward/backward
on Studio MPS with the vision backbone frozen. The memory recurrent weights
received finite nonzero gradients. This took 1.72 seconds in the single measured
probe and made zero optimizer updates. Its receipt is saved beside the initialized
checkpoint on the NAS.

## New demonstrations

The collector generates fresh expert flights with causal pre-transition
observations and the commands actually applied during the following 50 ms.
It stores losslessly compressed RGB, physical telemetry, previous actions,
normalized/physical targets, timestamps, terminal flags, physics tick counts,
and actual motor RPM for provenance. Privileged route geometry is confined
to the expert and does not enter policy inputs.

The first completed dataset contains 120 training flights (88,374 examples)
and 30 validation flights (22,282 examples) across 20 scene families, with
seed-disjoint episodes. All 150 expert demonstrations reached their destinations
without collision or boundary exit. Flights last 34.25–44.2 seconds. Raw
compressed dataset files total 3,192,273,894 bytes. These outcomes describe the
programmed expert; learned-policy flight performance still requires training. Successful
short flights remain usable. Longer flights support 20–30 second training
sequences. Failed demonstrations are retained for diagnosis and excluded
from the eligible imitation subset. Duration alone never proves memory use.

Training should use ordered sequences, masks for padding, explicit episode
resets, and separate validation flights. The model carries hidden state
without detaching it internally; a future trainer must make any truncated
backpropagation boundaries explicit. Default construction freezes the vision
backbone for initial head/memory training. `configure_backbone(trainable=True)`
enables full-model learning with fixed BatchNorm running statistics.

Publication uses `scripts/backup-levit-dataset.py`, versioned NAS directories,
and a new canonical `datasets/levit-attitude-v1/<manifest-sha>` bucket prefix.
See `levit-storage.md` for verification commands. Collection and publication
receipts are kept outside Git under `.runtime/levit-attitude-001` on the Studio.

## Completed publication

NAS and the private HF bucket both hold version
`aa0334bc640b932506515a9bbe33a4de3c2ae56be40fb8f55913654dc914a667`
at `datasets/levit-attitude-v1/<version>`. The archive version contains 171 objects
and 3,171,168,881 bytes. All 170 payloads were downloaded back from HF on the Studio,
SHA256-verified, and archive members checked before the completion marker.
NAS publication also verified payload checksums. The private bucket now uses
28,309,191,565 bytes of its 100 GB allowance. Earlier dataset versions are retained.

Collector source is `b87092905b8965c7092b4cc84fcea911d3a037d3`.
Publication source is `01bf27953934e83d767b25988468ab3e5d878839`.
Collection and publication completed. Navigation training has not started.
