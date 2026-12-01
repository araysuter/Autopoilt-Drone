# Native Stella bridge on Apple Silicon

Install Xcode or the Apple command-line tools and Micromamba 2.10, then run:

```bash
bash native/stella_bridge/build-macos-arm64.sh /path/to/isolated/build-directory
```

The script installs the locked native dependencies in the build directory, compiles and installs the pinned g2o and Stella sources there, and checks the vocabulary's SHA-256 digest. The local Stella CMake patch selects the imported target exported by the locked yaml-cpp package. Use the export commands printed at the end to configure the Python runner. Keep the build directory at its original location because the Mach-O load paths refer to its dependency prefix.

Set `MICROMAMBA` to a binary path when it is outside `PATH`. Set `CMAKE_BUILD_PARALLEL_LEVEL` to adjust the number of build jobs. The produced bridge targets macOS 15 or later.

## Ubuntu simulator bridge

From the repository root, run `docker build -f native/stella_bridge/Dockerfile.linux -t drone-stella:epoch15 native/stella_bridge` on the Ubuntu benchmark machine. The Dockerfile reproduces the build recipe used for the December 1 evaluator. It uses Ubuntu 24.04, the pinned Stella commit, and the g2o release tag. Ubuntu package dependencies are resolved at build time. The tested historical image ID was `sha256:7e790cc184ccd7e420e983309cc44e7b9c69f5d9876a13cebb1809c080507289`. A rebuild can have a different digest. Preserve the actual image ID in every receipt and qualify rebuilt images against saved fixtures before comparing results. Provide the same external vocabulary as for the Studio bridge.

## Replay parity across machines

The Linux v1 variant uses a portable integer sampler and shuffle for Stella's RANSAC hypotheses. The fixed seed in the original configuration seeds the same Mersenne Twister sequence on each platform. The C++ standard libraries can turn those bits into different feature-match indices. The v1 patch defines both transformations explicitly. It preserves the camera, Stella mapping, map channels and policy interfaces. Build a separately tagged image from the pinned project image on the Ubuntu simulator host:

```bash
docker build --build-arg STELLA_BASE=drone-stella:epoch15 \
    -f native/stella_bridge/Dockerfile.portable-ransac \
    -t drone-stella:portable-ransac-v1 native/stella_bridge
export STELLA_RUNTIME_IMAGE="$(docker image inspect --format '{{.Id}}' drone-stella:portable-ransac-v1)"
```

Pass the absolute path to `native/stella_bridge/run-pinned-linux.sh` as the bridge when training or evaluating the new variant. The launcher takes the existing calibration and vocabulary arguments and runs the immutable local image. To reproduce the historical runtime, set the same variable to the original epoch-15 image ID. Record the image ID, camera fixture, host and launch condition with each comparison. Re-evaluate both the initializer and candidate on the same Ubuntu runtime when changing the image.

Use `experiments/reward100k/parity.py record` on each host to qualify the mapper and recurrent policy together. Use the identical decoded RGB448 sequence, RGB224/telemetry fixture, vocabulary and model bytes. The diagnostics in `experiments/reward100k/diagnostics/camera_bridge.py` and `replay_inputs.py` can produce these arrays during a fixed-action simulator replay. Copy the resulting fixtures to the second host before testing. All initialization and loss frames enter the comparison.

```bash
python experiments/reward100k/parity.py record \
    --frames camera448.npz --inputs fixed/inputs.npz --vocabulary orb_vocab.fbow \
    --bridge /absolute/path/to/bridge --checkpoint epoch-020.pt --device cpu \
    --runtime-id "$STELLA_RUNTIME_IMAGE" --out ubuntu-replay.json
python experiments/reward100k/parity.py compare studio-replay.json ubuntu-replay.json \
    --out host-comparison.json
```

On the Studio, pass its native bridge and identify the native library build with a content digest. A record covers its fixture only. Repeat on independent flights when qualifying a new runtime. Comparison requires a tracked, populated map, identical per-frame map hashes, tracking status and map lineage, and normalized action differences at most 0.00001. A mismatch returns exit code 1 and retains the first disagreement in each stream. Keep before/after scores on one host and image when the two runtimes do not qualify. Store camera arrays, replay receipts and model weights with the private experiment artifacts.
