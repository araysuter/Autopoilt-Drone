# Monocular Stella VSLAM

The simulator adapter uses [Stella VSLAM](https://github.com/stella-cv/stella_vslam/tree/e445b5452535e781fdf6777ec33a06f5f8f5e416), an OpenVSLAM fork, for visual tracking, sparse mapping, relocalization and loop closure. The bridge accepts ordered RGB images, capture timestamps and perspective camera calibration. The engine runs in its own headless process and its native libraries handle the computation on CPU. The simulator teacher and flight scoring can use simulator truth separately.

## Build and run

Build and install the pinned Stella revision with the FBoW backend following the [upstream installation guide](https://stella-cv.readthedocs.io/en/latest/installation.html). An FBoW ORB vocabulary is required. Set the prefix to include Stella and its native dependencies. Build from the repository root.

```sh
cmake -S native/stella_bridge -B /path/to/bridge-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH='/path/to/stella-install;/path/to/dependencies'
cmake --build /path/to/bridge-build --parallel 2
export STELLA_SLAM_BRIDGE=/path/to/bridge-build/drone-stella-bridge
export STELLA_SLAM_VOCABULARY=/path/to/orb_vocab.fbow
```

Feed each RGB frame once through `drone_nav.visual_slam.StellaVisualSlam.update` before consuming its result. Start a fresh instance per flight or clip. The result carries an explicit tracking status, count of associated landmarks and end-to-end bridge-plus-raster processing time. Initialize by giving the camera a textured view and sufficient translation to triangulate. Campaign collection gives Stella a fresh initialization anchor every two seconds until the first valid map, while retaining its upstream matching and triangulation thresholds. After initialization, Stella can attempt relocalization in the existing map. Loss yields a zero raster and absent pose. A startup error or timed-out bridge raises an exception.

## Recovery profiles

The bridge can allow Stella to attempt relocalization in the current map for a bounded interval after tracking loss. If enabled, after that interval it clears the old map and increments `VisualSlamFrame.map_lineage`. While lost or rebuilding, it returns an empty raster and no pose. A run of consecutive valid native tracking frames can be required before the bridge publishes a pose or raster. Consumers that store world coordinates must not combine poses across lineages because a rebuilt monocular map has an independent origin, orientation and scale.

Bridge protocol 2 carries the lineage and supports loss resets and confirmation. The Python adapter can also read protocol 1 when these recovery options are off. For replay experiments, record the exact bridge and vocabulary hashes, initialization anchor interval, loss timeout, confirmation frame count and upstream fixed-seed option. Fixed initialization seeds can reduce variance on a given stream and have different results across streams.

## Raster contract

The output is a binary `uint8[3,224,224]` raster. The camera occupies cell `(112,112)`, projected forward points appear above the center, and right is to the right. Its plane is defined by the current map’s initialization-anchor camera frame and fixed mount pitch. The projection approximates horizontal when the vehicle is level at that anchor. Reinitializing during a bank or climb can tilt the new map plane. Its fixed cell width of 0.04 is in Stella's monocular map units, whose scale depends on visual initialization. Channel order is:

1. Projected sparse landmarks in the current spanning map.
2. Projected keyframe poses in that map plus the current camera position.
3. Projected landmarks associated with the current RGB frame.

Values of 1 encode evidence. Empty cells can include surfaces lacking visual features, unobserved space, out-of-range evidence, and the absence of tracking. Any multi-frame pilot must keep the initialization and loss flags and measure both landmark coverage and processing latency. The mapper uses only frames submitted so far. Stella's asynchronous tracking, local mapping and loop closure can change the live map estimate over time.

## Video pilot

Install the optional dependency from `requirements-video.txt`. Pass lens intrinsics in pixels for the video sample's actual dimensions, with optional OpenCV distortion in `k1 k2 p1 p2 k3` order. A clip must have a constant frame rate. A live or variable-frame-rate caller should use acquisition timestamps directly.

```sh
python -m drone_nav.visual_slam_pilot front-camera.mp4 \
  --intrinsics 224 224 223.5 223.5 --camera-pitch-deg -20 --max-frames 300
```

The example calibration is specific to the simulator's 448×448, 90° SLAM input sampled from a single 640×640 render. The policy RGB is 224×224. Use a measured calibration for any physical camera. The pilot reports initialization duration, tracking fraction over all frames and since initialization, longest loss, landmark coverage, processing percentiles and end-to-end decoding plus mapping throughput. A 20 Hz flight has a 50 ms budget shared by all synchronous observation and policy work. Set `STELLA_SLAM_REPORT_FEATURES=1` to sample the native keypoint count and current-frame map associations every 20 frames on standard error.

## Camera, telemetry and radio

The approved-route collector uses one camera exposure for both network inputs. It sends the calibrated 448×448 JPEG decode to Stella and resizes the same image to 224×224 for the policy. The mapper, rasterizer and policy can run on the same computer. With that placement, the navigation pipeline requires zero RGB or map bytes over the base-station radio. Operator video, mission commands and telemetry have separate bandwidth budgets. The Studio measurements cover the simulator and its processor.

Stella can also process recorded monocular video with the same calibration and timestamp interface. A video-only clip provides observations for mapping. Supervised control training additionally needs time-aligned actions and the policy's telemetry. The simulator synthesizes measured specific force and body gyro rates, estimates roll and pitch causally, and supplies a mission target fixed in launch coordinates. Inspect the flight controller's sensor configuration and log timing when using recorded telemetry. Betaflight defines messages for raw IMU and attitude. [Betaflight MSP protocol](https://github.com/betaflight/betaflight/blob/master/src/main/msp/msp_protocol.h)

The alternative evaluated for hardware with synchronized camera and IMU data was ORB-SLAM3. Its visual-inertial mode adds calibration and synchronization requirements. A single calibrated RGB stream is sufficient for Stella's selected monocular mode and for reprocessing the archived simulator JPEGs. [ORB-SLAM3 paper](https://arxiv.org/abs/2007.11898) · [Stella overview](https://stella-cv.readthedocs.io/en/latest/overview.html)
