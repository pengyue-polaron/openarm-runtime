# Example Station Configurations

This directory provides clean, hardware-agnostic templates for adapting **OpenArm Runtime** to your own OpenArm v1.0 / v1.1 workstation.

| File | Purpose | Reference station file |
|---|---|---|
| [`station.example.toml`](station.example.toml) | CAN FD endpoints, cameras, optional HKVL-75B F/T sensor, optional scale, IPC & Web UI ports | [`configs/system/openarm.toml`](../system/openarm.toml) |
| [`collection.example.toml`](collection.example.toml) | Synchronized 30 Hz LeRobot v3.0/v2.1 dataset collection contract | [`configs/collection/default.toml`](../collection/default.toml) |

## Adapting to Your Station

1. **Copy the templates** to `configs/system/` and `configs/collection/` (or edit the reference `openarm.toml` directly on a single-station host).
2. **Bind USB CAN adapters by physical port**: Run `udevadm info -q path -n /sys/class/net/can0` (or inspect `/sys/class/net/can*/device`) to fill in each adapter's `parentdev` so CAN buses never swap after reboot.
3. **Configure cameras**: Replace `<REALSENSE_SERIAL>` and `video_index` values with your attached RealSense D405 / D455 (or V4L2 UVC) cameras.
4. **Toggle F/T sensor & payload compensation**:
   - With the [Hangkai HKVL-75B wrist kit](../../hardware/openarm_ft_sensor/README.md) installed, set `[ft_sensor].enabled = true` and point `port` to your stable `/dev/serial/by-id/...` USB–RS-485 adapter.
   - Without an F/T sensor, set `[ft_sensor].enabled = false`—this automatically disables both FT recording and right-arm 340 g KDL payload compensation.
5. **Match desk & gripper calibration**: Update `poses.desk_*` and `gripper_map` in [`configs/openarm/calibrated_openarm_params.json`](../openarm/calibrated_openarm_params.json) and [`configs/sim/station_layout.json`](../sim/station_layout.json) to match your physical desk and J8 hard stops. See [`docs/DYNAMICS_AND_CALIBRATION.md`](../../docs/DYNAMICS_AND_CALIBRATION.md).
