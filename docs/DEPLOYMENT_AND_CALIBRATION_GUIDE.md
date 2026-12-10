# Go2 EDU Intelligent Tracking — Deployment, Calibration & Operations Guide

> **Scope**: WSL2 `Ubuntu-22.04` simulation setup, physical Go2 EDU deployment (`192.168.123.x` / CycloneDDS), Camera-LiDAR extrinsic & `Rx(π)` calibration, gesture controls, Web Dashboard usage, and Stage 7 tuning/troubleshooting.

---

## 1. WSL2 `Ubuntu-22.04` Simulation Setup

### 1.1 Host & Distro Prerequisites
- **WSL2 Distro**: All ROS 2 Humble, Gazebo Classic 11, CUDA, and Unitree SDK2 tooling lives inside `Ubuntu-22.04` (even if the default shell is Ubuntu 24.04).
- **Invoke from Ubuntu 24.04 / Windows**:
  ```bash
  wsl.exe -d Ubuntu-22.04 -e /bin/bash -lc "<cmd>" </dev/null
  ```
- **Native ext4 Build & Venv Paths**:
  - Build/install workspace: `~/go2_tracking_ws_build/{build,install}`
  - Python/CUDA venv: `~/go2_tracking_venv` (`--system-site-packages`, `numpy==1.26.4`)
  - Model weights: `~/go2_tracking_assets/{yolov8n.pt,yolov8n.onnx}`

### 1.2 Provisioning & Building
```bash
# 1. Create ~/go2_tracking_venv, install PyTorch cu121 / ultralytics / onnxruntime-gpu / mediapipe / fastapi,
#    and export yolov8n.pt + yolov8n.onnx
bash go2_intelligent_tracking/scripts/setup_env.sh

# 2. Build all packages with --symlink-install
bash go2_intelligent_tracking/scripts/build.sh
```

### 1.3 Running Simulation & Inspecting Key Launch Arguments
```bash
source go2_intelligent_tracking/scripts/env.sh sim
ros2 launch go2_bringup tracking_sim.launch.py --show-args
```

Key `tracking_sim.launch.py` arguments:
- `world`: `tracking_open` | `tracking_obstacles` | `tracking_dynamic`
- `headless`: `true` (fast CI/headless) | `false` (Gazebo GUI)
- `sim_mode`: `quadruped` (12-DOF CHAMP effort gait) | `kinematic` (fast planar move for rapid testing)
- `trajectory`: `straight` | `curve` | `stop_and_go` | `occlude_pillar` | `multi_target_cross`
- `planner_mode`: `v1_safety_zone` | `v2_dwa` *(default)* | `v3_mppi_nav2`
- `perception_backend`: `pytorch` *(default)* | `onnx` | `mock`
- `auto_lock_on_start`: `false` *(default)* | `true` (automatically locks primary detected person)
- `enable_gesture`, `enable_dashboard`, `enable_rviz`, `dashboard_port` (`8080`), `target_speed_mps` (`0.28`)
- `sim_camera_profile`: `standard` (1280×720 at 20 Hz) or `compact` (640×360 at 12 Hz).
- `perception_imgsz`: optional PyTorch inference size. The default uses the perception YAML.

Verify the full sensor & arbitration stack in a separate sourced terminal:
```bash
source go2_intelligent_tracking/scripts/env.sh sim
ros2 topic hz /camera/image_raw /lidar/points /scan /odom /perception/detections /perception/target /cmd_vel
ros2 run tf2_ros tf2_echo base_footprint camera_optical_frame
```

### 1.4 Same-host CPU simulation

On an Ubuntu 22.04 VM with no CUDA device, use a fresh Python environment with access to ROS system packages. The repeat tests were run with PyTorch 2.5.1 CPU, torchvision 0.20.1, NumPy 1.26.4, SciPy 1.15.3, and OpenCV 4.10.0.84. The CPU build needs Python 3.10 venv support, ROS 2 Humble and Gazebo Classic.

```bash
python3 -m venv --system-site-packages ~/go2_tracking_venv
py=~/go2_tracking_venv/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu'
"$py" -m pip install 'numpy==1.26.4' 'scipy==1.15.3' \
  'opencv-python==4.10.0.84' 'opencv-contrib-python==4.10.0.84' \
  'mediapipe==0.10.21' 'protobuf>=4.25.3,<5' \
  ultralytics lap filterpy fastapi 'uvicorn[standard]' httpx pytest
mkdir -p ~/go2_tracking_assets
(cd ~/go2_tracking_assets && "$py" -c 'from ultralytics import YOLO; YOLO("yolov8n.pt")')
bash scripts/build.sh
```

Use the VM's native Mesa renderer. The Fast DDS profile below uses a 32 MiB shared-memory segment and connects ROS processes on the same host. Set it in each simulation terminal that needs to join this session. [Fast DDS shared-memory transport](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/transport/shared_memory/shared_memory.html)

```bash
source scripts/env.sh sim
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/scripts/fastdds_sim_shm.xml"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
ros2 launch go2_bringup tracking_sim.launch.py \
  world:=tracking_open trajectory:=straight sim_mode:=kinematic planner_mode:=v2_dwa \
  sim_camera_profile:=compact perception_backend:=pytorch perception_device:=cpu \
  perception_imgsz:=320 auto_lock_on_start:=true enable_gesture:=false
```

Run the `1a` acceptance test with the same CPU settings.

```bash
GO2_E2E_SIM_MODE=kinematic GO2_E2E_CAMERA_PROFILE=compact \
GO2_E2E_PERCEPTION_DEVICE=cpu GO2_E2E_PERCEPTION_IMGSZ=320 \
  bash go2_tests/scripts/run_e2e_benchmarks.sh --scenario 1a \
    --output-dir "$(mktemp -d)"
```

Use a fresh terminal for hardware deployment so it loads the real-robot environment and middleware settings.

For the V2 dynamic crossing benchmark, use the standard camera with the CPU kinematic simulation. With no inference-size override, this combination uses 480-pixel inference and a 0.35 m moving-obstacle margin. The same settings apply when you explicitly select 480 pixels.

```bash
GO2_E2E_SIM_MODE=kinematic GO2_E2E_CAMERA_PROFILE=standard \
GO2_E2E_PERCEPTION_DEVICE=cpu GO2_E2E_PERCEPTION_IMGSZ= \
  bash go2_tests/scripts/run_e2e_benchmarks.sh --scenario 5 \
    --output-dir "$(mktemp -d)"
```

In the V2 kinematic dynamic world, the automatic timeout after losing a target
enters `PARKED`. It keeps checking the predicted paths of moving obstacles and
can make a short translation before an obstacle reaches the stopping point.
Manual stop, pause, and E-stop retain their stop behavior. Scenario 9 lets the
search time out, places the robot at the reproduced parking position, and
observes the scripted obstacles for another 34 simulated seconds.

```bash
GO2_E2E_PERCEPTION_DEVICE=cpu GO2_E2E_CAMERA_PROFILE=standard \
GO2_E2E_PERCEPTION_IMGSZ= GO2_E2E_ENABLE_RVIZ=true \
  bash go2_tests/scripts/run_e2e_benchmarks.sh --scenario 9 \
    --output-dir "$(mktemp -d)"
```

### 1.5 CHAMP quadruped simulation and CPU tests

For `sim_mode:=quadruped`, install `ros-humble-gazebo-ros2-control`, `ros-humble-joint-trajectory-controller`, and `ros-humble-joint-state-broadcaster`. Build the ROS 2 CHAMP `champ_base` package and its dependencies in a separate colcon workspace. The VMware validation used CHAMP revision `049b33c` on the `ros2` branch, including its recursive submodules. Source the CHAMP workspace before sourcing this project's `scripts/env.sh`. [CHAMP ROS 2 source](https://github.com/chvmp/champ/tree/049b33ccaf77847bbea168cbb0a11c260ce119cd)

For open-scene stop-and-go following, set `quadruped_tuning:=true` to load [CHAMP tracking parameters](../go2_control/config/control_params_quadruped.yaml) on top of the common controller configuration. The wider deadzones and lower forward feedforward reduce repeated gait corrections when the target stops. For obstacle scenes, use the default `quadruped_tuning:=false`, standard camera profile, and 640-pixel detector input.

To repeat the CHAMP stop-and-go benchmark, source the CHAMP workspace and the simulation environment.

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/scripts/fastdds_sim_shm.xml"
GO2_E2E_SIM_MODE=quadruped GO2_E2E_QUADRUPED_TUNING=true \
GO2_E2E_CAMERA_PROFILE=compact GO2_E2E_PERCEPTION_DEVICE=cpu \
GO2_E2E_PERCEPTION_IMGSZ=320 \
  bash go2_tests/scripts/run_e2e_benchmarks.sh --scenario 1b \
    --output-dir "$(mktemp -d)"
```

Use `bash go2_tests/scripts/run_all_unit_tests.sh --cpu` on systems without CUDA. This mode runs the suite with CUDA-specific tests deselected and still fails on any other skipped test.

---

## 2. Physical Go2 EDU Real-Robot Deployment Checklist

For offline validation, run `bash go2_tests/scripts/run_e2e_benchmarks.sh --scenario 8b --output-dir "$(mktemp -d)"`. The dry-run launch uses a mock camera, stationary odometry, and a locked motion backend. Dry-run sensor mode needs no Unitree message package and does not subscribe to live robot sensor topics. For live telemetry, source the Unitree ROS 2 workspace through `UNITREE_ROS2_INSTALL` before launching.

### 2.1 Ethernet, DDS & Kernel Network Setup
1. Connect the host/laptop wired NIC (`eth0` or equivalent `192.168.123.x/24`) directly to the Go2 EDU onboard computer (`192.168.123.161` / `.18`).
2. Verify multicast & UDP socket buffers (for `15 Hz` Unitree L1 PointCloud2 & CycloneDDS discovery):
   ```bash
   sudo ip route replace 224.0.0.0/4 dev eth0
   sudo sysctl -w net.core.rmem_max=16777216 net.core.rmem_default=2097152 \
     net.core.wmem_max=16777216 net.core.netdev_max_backlog=10000
   ```
3. Source real-robot middleware environment (`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_LOCALHOST_ONLY=0`, `ROS_DOMAIN_ID=0`):
   ```bash
   source go2_intelligent_tracking/scripts/env.sh real
   ```

### 2.2 Staged Pre-Flight Verification (Mandatory Before Floor Motion)
1. **Stage A — Read-Only Sensor & Perception Preflight (`allow_hardware_tx:=false`)**:
   ```bash
   ros2 launch go2_bringup tracking_real.launch.py \
     net_iface:=eth0 domain_id:=0 allow_hardware_tx:=false dry_run:=false \
     camera_capture_mode:=auto perception_backend:=pytorch
   ```
   Confirm:
   - `/camera/image_raw` & `/camera/camera_info` streaming (`1280x720`, `frame_id=camera_optical_frame`).
   - `/lidar/points` (`utlidar_lidar`), `/scan` (`base_footprint`), `/imu/data` (`imu_link`), `/odom` (`odom -> base_footprint -> base`).
   - `/driver/sport_status` confirms `"allow_hardware_tx": false`.
   - Test `/safety/estop` (`engage=true` -> `/safety/status` shows `estop_active=true`, `risk_level=3`, zero `/cmd_vel`).
2. **Stage B — Suspended Stand Motion Test (`allow_hardware_tx:=true`)**:
   - Place the Go2 EDU on a test stand with legs clear of the floor.
   - Launch with `allow_hardware_tx:=true` (keeps conservative real bounds: `vx∈[-0.20,0.30]`, `|vy|≤0.15`, `|wz|≤0.50` in `go2_driver/config/driver_real.yaml` and `go2_control/config/control_params_real.yaml`).
   - Trigger `/behavior/set_target_lock` and verify gentle leg stepping responds to target motion, immediately halts (`StopMove 1003`) when `/safety/estop` is engaged or an obstacle enters `< 0.46 m` in front of L1.
3. **Stage C — Floor Trials**:
   - Keep `enable_dashboard:=true` (auxiliary E-stop button + live obstacle rings) and physical Unitree remote controller ready to damp/E-stop at all times.

---

## 3. Camera-LiDAR Calibration & Unitree L1 `Rx(π)` Verification

### 3.1 Unitree L1 Chin-Mount Orientation (`Rx(π)` & Calibrated RPY)
The Unitree L1 on Go2 EDU is physically mounted inverted under the chin (`radar_joint` `xyz=[0.28945, 0.0, -0.046825]`, `rpy=[0, 2.8782, 0]`).
- **Simulation (`go2_description`)**: `lidar_joint` applies `Rx(π)` (`rpy=[π, 0, 0]`) on top of `radar`, producing upright `PointCloud2` in `utlidar_lidar` (composed `rpy=[0.0, 0.263393, π]`).
- **Physical Driver (`go2_driver/config/driver_real.yaml`)**:
  - Default `apply_rx_pi_inversion: true` transforms raw `/utlidar/cloud` points `(x, y, z) -> (x, -y, -z)` into the URDF `utlidar_lidar` frame.
  - For unit-specific floor/wall calibration, set `use_calibrated_mount_rpy: true` and update `lidar_mount_rpy: [roll, pitch, yaw]` (radians).
- **Verification**:
  1. Launch RViz (`enable_rviz:=true`) or echo `tf2_echo base_footprint utlidar_lidar`.
  2. Confirm floor points lie near `z ≈ 0.0 m` in `base_footprint`, left-hand obstacles appear at `+Y` (`bearing > 0`), and turning clockwise rotates wall clusters counter-clockwise without left-right mirroring.

### 3.2 Camera Intrinsics & Extrinsic Projection Verification
- **Intrinsics**: Calibrate your physical camera (`1280x720`) using `camera_calibration` and point `go2_camera_driver_node` `intrinsics_file` to your YAML (or edit `go2_driver/config/camera_intrinsics.yaml`).
- **Extrinsics**: `front_camera_joint` defaults to `xyz=[0.32715, -0.00003, 0.04297]`, `rpy=[0.0, -0.24, 0.0]` (`camera_link -> camera_optical_frame` `rpy=[-π/2, 0, -π/2]`).
- **Verification**: In RViz2, overlay `/camera/image_raw` + `/fusion/projected_markers` (`go2_fusion`). When standing a person `2.0 m` straight ahead, `/perception/target` should report `distance ≈ 2.0 m`, `bearing ≈ 0.0 rad`, `distance_valid=true`, and projected LiDAR points should sit centered inside the person bounding box.

---

## 4. Hand-Gesture Controls (`go2_interaction`)

Configured in `go2_interaction/config/interaction_params.yaml` (`hold_sec=1.0`, `cooldown_sec=1.5`, `flicker_grace_sec=0.25`):

| Hand Gesture | `GestureCommand.gesture_code` | Behavior / Action |
| :--- | :--- | :--- |
| **Thumb Up** (upward orientation) | `GESTURE_START_RESUME (1)` | Start or resume target tracking (`STATE_TRACKING`). |
| **Open Palm** (5 fingers) | `GESTURE_PAUSE (2)` | Pause following and hold position (`STATE_PAUSED`). |
| **Fist** (0 fingers) | `GESTURE_STOP (3)` | Stop tracking, unlock target, return to `STATE_IDLE`. |
| **Index Pointing** (1 finger) | `GESTURE_POINT_SELECT (4)` | Projects ray `(point_x_norm, point_y_norm)` to select/lock target at image location. |

- **Dispatch Architecture**: By default `auto_dispatch_services: false` because `go2_behavior` subscribes directly to `/perception/gesture`. Set `auto_dispatch_services: true` only when running `gesture_node` standalone against ROS 2 services without topic subscription.
- **Operator CLI Fallback**:
  ```bash
  ros2 run go2_interaction interactive_cli -- mode start
  ros2 run go2_interaction interactive_cli -- lock --id 1
  ros2 run go2_interaction interactive_cli -- estop --engage --reason "operator check"
  ```

---

## 5. Web Dashboard (`go2_dashboard`)

- **Access**: Automatically started when `enable_dashboard:=true` at `http://localhost:8080` (configurable via `dashboard_port:=8080`), or standalone:
  ```bash
  ros2 launch go2_dashboard dashboard.launch.py port:=8080 mock_mode:=false
  # UI preview without ROS 2 stack:
  ~/go2_tracking_venv/bin/python -s -m go2_dashboard.server --standalone-demo --port 18080
  ```
- **Panels & Endpoints**:
  - **Video Feed (`/api/video/mjpeg`, `/ws/video`)**: Live camera stream with interactive SVG detection overlays; click any bounding box or image coordinate to dispatch `POST /api/tracking/lock` (`/behavior/set_target_lock`).
  - **2D LiDAR & Odometry Map (`/ws/telemetry` @ `10 Hz`)**: Displays downsampled `180`-bin `/scan`, `/odom` trail, locked target marker, and safety rings (`0.28 m` omni, `0.46 m` stop, `0.90 m` slow).
  - **Velocity Chart & Metrics (`/dashboard/metrics`)**: Plots `cmd_vx/wz` vs `actual_vx/wz`, visual FPS, pipeline latency, and distance error.
  - **Controls & Auxiliary E-Stop (`POST /api/tracking/mode`, `POST /api/safety/estop`)**: Start/Pause/Resume/Stop/Unlock buttons and auxiliary software E-stop button (always keep physical E-stop/remote primary on real hardware).

---

## 6. Stage 7 Tuning & Troubleshooting Notes

### 6.1 Common Environment Pitfalls
- **`cv_bridge` `AttributeError: _ARRAY_API not found`**: Caused by `~/.local/lib/python3.10/site-packages/numpy` (`2.x`). Always source `go2_intelligent_tracking/scripts/env.sh` or set `PYTHONNOUSERSITE=1` (`python3 -s`).
- **`go2_interfaces` Field/Attribute Mismatch**: Never source `~/unitree_go2w_ws/go2w_driver_ws/install`; it contains a legacy `go2_interfaces` package that shadows `go2_intelligent_tracking/go2_interfaces`.
- **GStreamer Camera OpenCV Failure**: Pip `opencv-python` lacks GStreamer. `go2_camera_driver_node` automatically prepends `/usr/lib/python3/dist-packages` (`cv2 4.5.4` with `GStreamer: YES`), falling back to `VideoClient` / `mock` if UDP `230.1.1.1:1720` fails.
- **`colcon test` `anyio` Plugin Error**: System `pytest 6.2.5` conflicts with venv `anyio`. Pass `-p no:anyio` (already configured in `PYTEST_ADDOPTS` inside `run_all_unit_tests.sh` and package `pytest.ini`/`setup.cfg`).

### 6.2 Motion, Planner & Perception Tuning
- **Quadruped vs Kinematic Sim**: Use `sim_mode:=quadruped` for realistic CHAMP gait evaluation and `sim_mode:=kinematic` for rapid planner/ReID regression checks.
- **Planner Selection**:
  - `v2_dwa` *(default)*: Lowest latency (`20 Hz` C++ DWA) for real-time person following with static/dynamic evasion.
  - `v3_mppi_nav2`: Full Nav2 MPPI Omni + local costmap + `collision_monitor`; monitor CPU load on WSL2 when running concurrently with Gazebo + PyTorch.
- **Distance & Oscillation Tuning**: Adjust `d_ref` (`1.20 m`), `distance_deadzone_m` (`0.12 m`), `kp_dist`/`kd_dist`, and S-curve `max_accel_*`/`max_jerk_*` in `go2_control/config/control_params.yaml` (`control_params_real.yaml` for physical robot).
- **ReID & Occlusion Tuning**: Tune `reid_reacquire_thresh` (`0.72`), `occlusion_enter_sec` (`0.35 s`), `occlusion_predict_sec` (`1.50 s`), and `search_timeout_sec` (`8.00 s`) in `go2_behavior/config/behavior_params.yaml` and `go2_perception/config/perception_params.yaml`.

---

## 7. Quantitative Benchmark Summary (`go2_tests/results/`)

Recorded from the frozen workspace build and final QA pass (`go2_intelligent_tracking/go2_tests/results/benchmark_report.md` and `benchmark_report.json`):

- **Build & Unit Suite (`run_all_unit_tests.sh`)**: `14/14` packages built (`12.8 s`), **`136/136` checks passed** (`0` failures, `0` errors, `0` skipped).
- **Standalone GPU Perception (`1280x720`, RTX 4060)**: **`50.81 FPS`** (PyTorch `yolov8n.pt` + ByteTrack + ReID) / **`54.29 FPS`** (ONNX `yolov8n.onnx`).
- **Headless Gazebo E2E (`run_e2e_benchmarks.sh --scenario all`)**: **5/10 passed** (`~48 Hz` control loop, `30.4–49.6 ms` P2C latency, Gazebo camera-throttled `8.08–15.24 FPS`):
  - **Passed**: `1a_straight_tracking` (`derr=0.115 m`, `0` coll), `2_curve_tracking` (`tracked=99.9%`, `derr=0.126 m`, `0` coll), `7_fault_injection_safety` (`cmd_timeout`, `sensor_timeout`, `/safety/estop`), `8a_nav2_mppi_smoke` (`disp=3.17 m`, `tracked=99.8%`, `0` coll), `8b_real_hardware_dry_run` (`allow_hardware_tx=False`).
  - **Open Caveats & Hardware-Pending Items**: `5_dynamic_multi_target_reid` passed safety/identity checks (`0` coll, `0.105 m` min clr, `0` distractor switches, `0.221 m` target error) at `tracked=78.4%` (`<80%`); `3_static_obstacle_avoidance` showed DWA regression (`19` coll, `-0.012 m`, `38.4%`); `1b` (`stop_odom=0.145 m/s`), `4` (`wz=0.0215` tail), and `6` (`START_RESUME` gesture timing under full-stack CPU load) hit borderline thresholds. Physical Go2 EDU Ethernet, L1 calibration, and floor trials require on-robot verification (`allow_hardware_tx:=false` preflight before `true`).
