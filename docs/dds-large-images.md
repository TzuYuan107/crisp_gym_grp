# Large ROS 2 images over CycloneDDS (GoPro 1080p)

Log of the problem, decisions and checks behind `scripts/dds_buffers.sh`. The same file and
script are in two repos: `crisp_gym_grp` (`scripts/`) and `master_thesis_difussion_il` (repo root).
Keep both copies equal.

## Problem (2026-12-17)

`gopro_ros2.launch.xml` (usb_cam, Elgato HD60 X capture card) publishes `/gopro/image_raw` as
1920x1080 `rgb8` at 60 Hz, about 6.2 MB per frame. A subscriber in another process received
**1 frame in 6 s** (about 360 expected), with rmw_cyclonedds `invalid data size` errors. The
camera node was fine (47 % of one core). `umi_gopro_panda.yaml` (deploy) and
`gopro_panda_follower.yaml` (teleop-umi recording) both subscribe to that raw topic from another
process.

**Cause.** Linux caps a UDP socket's receive buffer at `net.core.rmem_max`, 212992 B (208 KB) by
default. Cyclone sends a 6 MB sample as many UDP packets. When the buffer overflows, one packet is
lost and the whole frame is dropped.

**Fix** (ROS 2 docs, "DDS tuning", Cyclone DDS section). It has two parts, and `dds_buffers.sh`
handles both:

| Part | What | Scope | How |
|---|---|---|---|
| 1 | Raise the kernel limit `net.core.rmem_max` | Once per machine; survives reboots and workspace switches | `sudo bash scripts/dds_buffers.sh install`: writes `/etc/sysctl.d/10-cyclone-max.conf` and applies it now (`sysctl -p`). You run this by hand. |
| 2 | Ask Cyclone for at least 10 MB: `<Internal><SocketReceiveBufferSize min="10MB"/></Internal>` in `CYCLONEDDS_URI` | Every terminal | Automatic: `scripts/set_env.sh` (pixi activation) and `FastUMI_Data/ros2_env.sh` source `dds_buffers.sh`. It sets the option only if part 1 is done, otherwise it prints a warning. |

`bash scripts/dds_buffers.sh` (no argument) shows the status of both parts.

## Before/after test

Paths below are relative to your checkouts (on the dev PC: `~/Desktop/code/teleop_setup/` and
`~/Desktop/code/umi_setup/`). The GoPro must be on and its HDMI signal reaching the capture card.

**Step 0: open two terminals.**

```bash
# Terminal A: GoPro publisher (system ROS Humble)
cd master_thesis_difussion_il/src
source FastUMI_Data/ros2_env.sh
ros2 launch FastUMI_Data/launch/gopro_ros2.launch.xml

# Terminal B: subscriber side, the deploy_umi.sh environment
cd crisp_gym_grp
pixi shell -e jazzy-policy
```

**Step 1: before.** Without part 1, both terminals print `[dds_buffers] WARNING ...` when opened.
In terminal B:

```bash
bash scripts/dds_buffers.sh
#   kernel net.core.rmem_max : 212992 B (need >= 10485760)
#   persistent setting       : missing (/etc/sysctl.d/10-cyclone-max.conf)
#   CYCLONEDDS_URI           : <unset>
#   status                   : TOO SMALL -> sudo bash .../dds_buffers.sh install

ros2 topic hz /gopro/image_raw     # big images: no rate printed = frames dropped (Ctrl-C to stop)
ros2 topic hz /gopro/camera_info   # small topic: about 60 Hz, for comparison
```

`Failed to parse type hash` warnings are harmless: the GoPro node runs Humble, pixi runs Jazzy.

**Step 2: apply part 1** (in any terminal; needs your password):

```bash
sudo bash scripts/dds_buffers.sh install
#   net.core.rmem_max = 2147483647
#   [dds_buffers] done: /etc/sysctl.d/10-cyclone-max.conf. ...
```

**Step 3: reopen both terminals.** Running shells keep the old environment, so part 2 is only
applied in new ones. Terminal A: Ctrl-C the launch, close it, open a new terminal and repeat step 0.
Terminal B: `exit`, then `pixi shell -e jazzy-policy` again. No warning is printed now.

**Step 4: after.** In terminal B:

```bash
bash scripts/dds_buffers.sh
#   kernel net.core.rmem_max : 2147483647 B (need >= 10485760)
#   persistent setting       : /etc/sysctl.d/10-cyclone-max.conf
#   CYCLONEDDS_URI           : <CycloneDDS><Domain><Internal><SocketReceiveBufferSize min="10MB"/>...
#   status                   : ok

ros2 topic hz /gopro/image_raw     # close to 60 Hz (the Python tool may read a bit lower)
```

**Step 5: switch back to the "before" state** (for another comparison):

```bash
sudo rm /etc/sysctl.d/10-cyclone-max.conf && sudo sysctl -w net.core.rmem_max=212992
```

Then reopen both terminals again (step 3). This matters: a terminal opened while the limit was
large still has the 10 MB request in `CYCLONEDDS_URI`, and new ROS nodes started from it now fail
with `failed to increase socket receive buffer size` / `failed to create domain`. New terminals
print the warning again and leave Cyclone alone, and `bash scripts/dds_buffers.sh` ends with
`TOO SMALL`. To turn the fix back on, repeat steps 2 and 3.

## Decisions

| # | Decision | Why |
|---|---|---|
| D1 | Apply part 2 from the workspace env scripts (pixi activation `scripts/set_env.sh`), not `~/.bashrc`. | User choice. In git, so other machines (robot/lab PC) get it too. |
| D2 | Workspaces: crisp_gym_grp, crisp_gym_ITR, universal_manipulation_interface, plus `FastUMI_Data/ros2_env.sh` for the plain system-ROS terminal that runs the GoPro launch. | User choice. |
| D3 | If the kernel limit is below 10 MB: do **not** set the Cyclone option, print a warning with the fix command. | User choice. With `min="10MB"` above the kernel limit Cyclone refuses to create the domain, so every ROS node (robot too) would fail to start. |
| D4 | One script per repo with three modes: `source` (apply), `sudo bash … install` (kernel setting), `bash …` (status). | The user asked for a script that tells them what to do; one file keeps the copies down to one per repo. |
| D5 | Cyclone setting given inline in `CYCLONEDDS_URI`, appended after a comma to any existing value; skipped if the value already has `SocketReceiveBufferSize`. | No extra XML file or path to resolve. Keeps a robot network config (e.g. crisp_py's `cyclone_config.xml`) working; sourcing twice adds nothing. |
| D6 | Kernel value `2147483647`, threshold 10 MB (inclusive). | Value from the ROS 2 docs; it is only a ceiling, each socket asks for its own size. Linux doubles the granted size, so 10 MB is a conservative check. |
| D7 | `DDS_RMEM_MAX` replaces the kernel value. | Tests only: no root or sysctl change needed. |

## Checks

Against system ROS Humble's rmw_cyclonedds_cpp, kernel limit still 208 KB:

- `CYCLONEDDS_URI='<CycloneDDS>…min="10MB"…</CycloneDDS>'`: node creation fails with
  `failed to increase socket receive buffer size to at least 10485760 bytes, current is 425984 bytes`
  and `rmw_create_node: failed to create domain` (confirms D3).
- `file://net.xml,<CycloneDDS>…min="100kB"…</CycloneDDS>,<tracing fragment>`: the node starts and
  the config trace lists settings from all three sources (confirms D5's comma list and inline XML).

Baseline before the kernel change, subscribing from crisp_gym_grp's pixi `jazzy-policy` env (the
`deploy_umi.sh` environment) to the GoPro node on system Humble:

- `/gopro/image_raw`: 0 frames in 6 s; `ros2 topic hz` printed no rate in 10 s.
- `/gopro/camera_info` (small): 361 messages in 6 s, 59.9 Hz. Humble publisher to Jazzy subscriber
  works (its `Failed to parse type hash` warnings are harmless); only the large images are lost.

After `install` (2026-12-17), same measurement from a fresh pixi `jazzy-policy` env (so with the
10 MB setting from `set_env.sh`):

- `/gopro/image_raw`: 360 frames in 6 s, 59.9 Hz; `ros2 topic hz`: average 59.96 Hz
  (min 0.012 s, max 0.020 s, window 542). Fixed.
- The GoPro launch had been started without `CYCLONEDDS_URI` (not via `ros2_env.sh`) and this still
  worked: the receive buffer that matters is the subscriber's. `ros2_env.sh` is still the easy way
  to get the domain ID and RMW right in that terminal.

Unit tests: `crisp_gym_grp/tests/test_dds_buffers.py` (unittest, pixi `jazzy-lerobot`) and
`master_thesis_difussion_il/src/FastUMI_Data/tests/test_dds_buffers.py` (pytest or unittest).

## Known limits

- `pixi shell` shows the warning; `pixi run` hides output from activation scripts, so there the
  warning is not visible. The setting itself is still applied when the kernel limit is large enough.
- Measured on one PC with publisher and subscriber on the same machine. If frames are lost later
  (other machine, over the network), the next settings from the ROS 2 docs are
  `net.ipv4.ipfrag_time=3` and `net.ipv4.ipfrag_high_thresh=134217728`.
