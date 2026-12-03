# Flight deck

Select a course and press **Fly course** to launch the camera-guided simulator. Everyone connected to this server watches and controls the same flight. Selecting another course and pressing Fly restarts the simulator. Stop releases the current flight. The map and measured position are spectator instruments. The policy receives camera images, estimated depth and map, GPS and inertial telemetry. The server runs the simulator, Stella and PyTorch.

## Run on Apple Silicon

Install Python 3.10, Xcode command-line tools, CMake, Ninja and micromamba. Authenticate to Hugging Face with read access to the private model (an existing login or an HF_TOKEN environment variable). From the repository checkout run:

```sh
bash flight_demo/setup.sh
bash flight_demo/run.sh
```

Open http://127.0.0.1:8790. Setup downloads the pinned model release, verifies hashes, installs the simulator and builds the native SLAM bridge. An existing compatible bridge can be supplied via STELLA_SLAM_BRIDGE. For a private shared demo set DEMO_BIND to the server's Tailscale IPv4 address. Viewers need only a browser and access to that address. The Studio hosts all processing.

The model finished 40/52 development courses and 14/52 reserved courses. The course picker includes the 52 development layouts. Blue indicates the drone's field of view, orange the path and green the goal. Command output is body-frame velocity and yaw rate.
