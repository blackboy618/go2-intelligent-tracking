"""Pure safety arbitration logic for Go2 EDU intelligent tracking.

Implements E-stop latch with fresh-command release requirement, 200 ms command
watchdog, 500 ms /scan freshness watchdog, directional hysteresis slowdown/stop
cones, omnidirectional emergency stop, LiDAR fusion fallback awareness, and
strict NaN/Inf rejection.
"""
from dataclasses import dataclass
import math
from typing import Sequence, Tuple

RISK_NORMAL = 0
RISK_SLOWDOWN = 1
RISK_STOP = 2
RISK_ESTOP = 3


@dataclass
class SafetyConfig:
    cmd_timeout_sec: float = 0.20
    require_scan: bool = True
    sensor_timeout_sec: float = 0.50
    scan_noise_floor_m: float = 0.14

    front_cone_half_rad: float = math.radians(25.0)
    rear_cone_half_rad: float = math.radians(25.0)
    side_cone_half_rad: float = math.radians(25.0)

    stop_distance_m: float = 0.46
    stop_release_distance_m: float = 0.56
    slowdown_distance_m: float = 0.90
    slowdown_release_distance_m: float = 1.02
    omni_stop_distance_m: float = 0.28
    omni_stop_release_distance_m: float = 0.34
    side_stop_distance_m: float = 0.36
    side_stop_release_distance_m: float = 0.46
    min_slowdown_scale: float = 0.30
    fusion_fallback_speed_scale: float = 0.50
    max_reported_distance_m: float = 30.0
    deadband_eps: float = 0.005

    vx_min: float = -0.25
    vx_max: float = 0.42
    vy_max: float = 0.20
    wz_max: float = 0.75
    max_accel_vx: float = 1.50
    max_accel_vy: float = 1.20
    max_accel_wz: float = 2.50


@dataclass
class ScanMetrics:
    front_min_m: float = math.inf
    rear_min_m: float = math.inf
    left_min_m: float = math.inf
    right_min_m: float = math.inf
    omni_min_m: float = math.inf
    valid: bool = False


@dataclass
class SafetyDecision:
    vx: float
    vy: float
    wz: float
    estop_active: bool
    safe_to_move: bool
    risk_level: int
    min_obstacle_distance: float
    speed_scale: float
    cmd_timeout: bool
    sensor_timeout: bool
    lidar_fusion_fallback: bool
    active_reason: str


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def is_finite_twist(
    vx: float,
    vy: float,
    wz: float,
    vz: float = 0.0,
    wx: float = 0.0,
    wy: float = 0.0,
) -> bool:
    return all(math.isfinite(val) for val in (vx, vy, vz, wx, wy, wz))


def _sanitize_clamp(val: float, low: float, high: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(low, min(high, float(val)))


def _slew_limit(current: float, target: float, max_accel: float, dt: float) -> float:
    if dt <= 0.0 or not math.isfinite(dt):
        return target
    max_delta = max(0.0, max_accel) * dt
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + math.copysign(max_delta, delta)


def _update_hysteresis_latch(
    latched: bool, dist_m: float, trigger_m: float, release_m: float
) -> bool:
    if not math.isfinite(dist_m):
        return False
    if latched:
        return dist_m < release_m
    return dist_m < trigger_m


def compute_scan_metrics(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    cfg: SafetyConfig,
    *,
    angle_max: float | None = None,
) -> ScanMetrics:
    """Compute directional and omnidirectional minimum valid ranges from a LaserScan."""
    metrics = ScanMetrics()
    if not ranges or not all(math.isfinite(v) for v in (angle_min, angle_increment, range_min, range_max)):
        return metrics
    if abs(angle_increment) < 1e-9 or not 0.0 <= range_min < range_max:
        return metrics
    expected_end = angle_min + (len(ranges) - 1) * angle_increment
    if angle_max is not None and not math.isclose(angle_max, expected_end, abs_tol=1e-5):
        return metrics

    floor_m = max(cfg.scan_noise_floor_m, range_min)

    for i, r in enumerate(ranges):
        # The scan projector uses +inf for a ray with no return.
        if r == math.inf:
            continue
        if not (r > 0.0 and range_min <= r <= range_max):
            return ScanMetrics()
        if r < floor_m or r >= range_max:
            continue
        ang = _wrap_angle(angle_min + i * angle_increment)
        if r < metrics.omni_min_m:
            metrics.omni_min_m = r
        if abs(ang) <= cfg.front_cone_half_rad and r < metrics.front_min_m:
            metrics.front_min_m = r
        if abs(ang) >= (math.pi - cfg.rear_cone_half_rad) and r < metrics.rear_min_m:
            metrics.rear_min_m = r
        if abs(ang - 0.5 * math.pi) <= cfg.side_cone_half_rad and r < metrics.left_min_m:
            metrics.left_min_m = r
        if abs(ang + 0.5 * math.pi) <= cfg.side_cone_half_rad and r < metrics.right_min_m:
            metrics.right_min_m = r

    metrics.valid = True
    return metrics


class SafetySupervisorLogic:
    """Stateful safety supervisor enforcing E-stop, watchdogs, scan hysteresis, and NaN rejection."""

    def __init__(self, cfg: SafetyConfig):
        self._cfg = cfg
        self._front_stopped = False
        self._rear_stopped = False
        self._left_stopped = False
        self._right_stopped = False
        self._omni_stopped = False
        self._slowdown_active = False

        self._estop_active = False
        self._estop_reason = ''
        self._estop_release_mono = -1.0
        self._await_fresh_cmd_after_estop = False

        self._has_cmd = False
        self._last_cmd = (0.0, 0.0, 0.0)
        self._last_cmd_mono = 0.0
        self._invalid_cmd_rejected = False

        self._prev_out = (0.0, 0.0, 0.0)

    @property
    def estop_active(self) -> bool:
        return self._estop_active

    @property
    def await_fresh_cmd_after_estop(self) -> bool:
        return self._await_fresh_cmd_after_estop

    def reset_velocity(self) -> None:
        self._prev_out = (0.0, 0.0, 0.0)

    def engage_estop(self, reason: str = 'MANUAL_ESTOP') -> None:
        clean_reason = reason.strip() if reason else 'MANUAL_ESTOP'
        self._estop_active = True
        self._estop_reason = clean_reason or 'MANUAL_ESTOP'
        self._await_fresh_cmd_after_estop = True
        self._last_cmd = (0.0, 0.0, 0.0)
        self.reset_velocity()

    def release_estop(self, now_mono: float) -> None:
        self._estop_active = False
        self._estop_reason = ''
        self._estop_release_mono = now_mono
        self._await_fresh_cmd_after_estop = True
        self._last_cmd = (0.0, 0.0, 0.0)
        self._has_cmd = False
        self.reset_velocity()

    def on_command_received(
        self,
        now_mono: float,
        vx: float,
        vy: float,
        wz: float,
        vz: float = 0.0,
        wx: float = 0.0,
        wy: float = 0.0,
    ) -> bool:
        """Validate and latch incoming Twist; rejects non-finite messages completely."""
        if not is_finite_twist(vx, vy, wz, vz=vz, wx=wx, wy=wy):
            self._invalid_cmd_rejected = True
            self._last_cmd = (0.0, 0.0, 0.0)
            self.reset_velocity()
            return False

        self._invalid_cmd_rejected = False
        self._last_cmd = (float(vx), float(vy), float(wz))
        self._last_cmd_mono = now_mono
        self._has_cmd = True

        if (
            not self._estop_active
            and self._await_fresh_cmd_after_estop
            and now_mono > self._estop_release_mono
        ):
            self._await_fresh_cmd_after_estop = False
        return True

    def _select_relevant_range(self, vx: float, vy: float, metrics: ScanMetrics) -> float:
        candidates = []
        if vx > self._cfg.deadband_eps:
            candidates.append(metrics.front_min_m)
        elif vx < -self._cfg.deadband_eps:
            candidates.append(metrics.rear_min_m)
        if vy > self._cfg.deadband_eps:
            candidates.append(metrics.left_min_m)
        elif vy < -self._cfg.deadband_eps:
            candidates.append(metrics.right_min_m)
        if not candidates:
            return math.inf
        return min(candidates)

    def _reported_min_distance(self, metrics: ScanMetrics, has_scan: bool) -> float:
        if not has_scan or not math.isfinite(metrics.omni_min_m):
            return self._cfg.max_reported_distance_m
        return max(0.0, min(self._cfg.max_reported_distance_m, metrics.omni_min_m))

    def _update_scan_latches(self, metrics: ScanMetrics) -> None:
        self._front_stopped = _update_hysteresis_latch(
            self._front_stopped,
            metrics.front_min_m,
            self._cfg.stop_distance_m,
            self._cfg.stop_release_distance_m,
        )
        self._rear_stopped = _update_hysteresis_latch(
            self._rear_stopped,
            metrics.rear_min_m,
            self._cfg.stop_distance_m,
            self._cfg.stop_release_distance_m,
        )
        self._left_stopped = _update_hysteresis_latch(
            self._left_stopped,
            metrics.left_min_m,
            self._cfg.side_stop_distance_m,
            self._cfg.side_stop_release_distance_m,
        )
        self._right_stopped = _update_hysteresis_latch(
            self._right_stopped,
            metrics.right_min_m,
            self._cfg.side_stop_distance_m,
            self._cfg.side_stop_release_distance_m,
        )
        self._omni_stopped = _update_hysteresis_latch(
            self._omni_stopped,
            metrics.omni_min_m,
            self._cfg.omni_stop_distance_m,
            self._cfg.omni_stop_release_distance_m,
        )

    def evaluate(
        self,
        now_mono: float,
        dt: float,
        scan_age_sec: float,
        has_scan: bool,
        metrics: ScanMetrics,
        fusion_fallback: bool = False,
    ) -> SafetyDecision:
        min_obs_dist = self._reported_min_distance(metrics, has_scan)
        sensor_fresh = has_scan and scan_age_sec <= self._cfg.sensor_timeout_sec
        sensor_usable = sensor_fresh and metrics.valid
        sensor_timed_out = self._cfg.require_scan and not sensor_usable

        cmd_age_sec = (now_mono - self._last_cmd_mono) if self._has_cmd else 999.0
        cmd_timed_out = (
            (not self._has_cmd)
            or (cmd_age_sec > self._cfg.cmd_timeout_sec)
            or self._await_fresh_cmd_after_estop
            or self._invalid_cmd_rejected
        )

        # Update obstacle hysteresis whenever a fresh scan is present.
        if sensor_usable:
            self._update_scan_latches(metrics)
        elif not has_scan and not self._cfg.require_scan:
            self._front_stopped = False
            self._rear_stopped = False
            self._left_stopped = False
            self._right_stopped = False
            self._omni_stopped = False

        # 1. Software E-stop latch has absolute priority.
        if self._estop_active:
            self.reset_velocity()
            return SafetyDecision(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                estop_active=True,
                safe_to_move=False,
                risk_level=RISK_ESTOP,
                min_obstacle_distance=min_obs_dist,
                speed_scale=0.0,
                cmd_timeout=cmd_timed_out,
                sensor_timeout=sensor_timed_out,
                lidar_fusion_fallback=fusion_fallback,
                active_reason=f'ESTOP:{self._estop_reason}',
            )

        # 2. Require a fresh, usable scan when the watchdog is enabled.
        if sensor_timed_out:
            self.reset_velocity()
            return SafetyDecision(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                estop_active=False,
                safe_to_move=False,
                risk_level=RISK_STOP,
                min_obstacle_distance=min_obs_dist,
                speed_scale=0.0,
                cmd_timeout=cmd_timed_out,
                sensor_timeout=True,
                lidar_fusion_fallback=fusion_fallback,
                active_reason='SENSOR_INVALID_SCAN' if sensor_fresh else f'SENSOR_TIMEOUT({scan_age_sec:.2f}s)',
            )

        # 3. Omnidirectional inner bumper stop (0.28 m / release 0.34 m).
        if self._omni_stopped:
            self.reset_velocity()
            return SafetyDecision(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                estop_active=False,
                safe_to_move=False,
                risk_level=RISK_STOP,
                min_obstacle_distance=min_obs_dist,
                speed_scale=0.0,
                cmd_timeout=cmd_timed_out,
                sensor_timeout=False,
                lidar_fusion_fallback=fusion_fallback,
                active_reason=f'OMNI_STOP({metrics.omni_min_m:.2f}m)',
            )

        # 4. 200 ms command watchdog / NaN rejection / post-E-stop fresh-cmd gate.
        if cmd_timed_out:
            self.reset_velocity()
            if self._invalid_cmd_rejected:
                reason = 'INVALID_CMD_NAN'
            elif self._await_fresh_cmd_after_estop:
                reason = 'AWAIT_FRESH_CMD_AFTER_ESTOP'
            else:
                reason = 'CMD_TIMEOUT'

            idle_risk = (
                RISK_SLOWDOWN
                if (fusion_fallback or (has_scan and metrics.omni_min_m < self._cfg.slowdown_distance_m))
                else RISK_NORMAL
            )
            return SafetyDecision(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                estop_active=False,
                safe_to_move=True,
                risk_level=idle_risk,
                min_obstacle_distance=min_obs_dist,
                speed_scale=0.0,
                cmd_timeout=True,
                sensor_timeout=False,
                lidar_fusion_fallback=fusion_fallback,
                active_reason=reason,
            )

        # 5. Active command processing: bounds, directional stop cones, slowdown, slew.
        raw_vx, raw_vy, raw_wz = self._last_cmd
        vx_tgt = _sanitize_clamp(raw_vx, self._cfg.vx_min, self._cfg.vx_max)
        vy_tgt = _sanitize_clamp(raw_vy, -self._cfg.vy_max, self._cfg.vy_max)
        wz_tgt = _sanitize_clamp(raw_wz, -self._cfg.wz_max, self._cfg.wz_max)

        rel_range = self._select_relevant_range(vx_tgt, vy_tgt, metrics)

        vx_blocked = False
        vy_blocked = False
        if vx_tgt > self._cfg.deadband_eps and self._front_stopped:
            vx_tgt = 0.0
            vx_blocked = True
        elif vx_tgt < -self._cfg.deadband_eps and self._rear_stopped:
            vx_tgt = 0.0
            vx_blocked = True

        if vy_tgt > self._cfg.deadband_eps and self._left_stopped:
            vy_tgt = 0.0
            vy_blocked = True
        elif vy_tgt < -self._cfg.deadband_eps and self._right_stopped:
            vy_tgt = 0.0
            vy_blocked = True

        blocked_motion = vx_blocked or vy_blocked

        if self._slowdown_active:
            if rel_range >= self._cfg.slowdown_release_distance_m:
                self._slowdown_active = False
        else:
            if rel_range < self._cfg.slowdown_distance_m:
                self._slowdown_active = True

        speed_scale = 1.0
        risk_level = RISK_NORMAL
        safe_to_move = True
        reason = 'OK'

        if blocked_motion:
            risk_level = RISK_STOP
            safe_to_move = False
            speed_scale = 0.0
            reason = f'DIRECTION_BLOCKED({rel_range:.2f}m)'
        elif self._slowdown_active and math.isfinite(rel_range):
            risk_level = RISK_SLOWDOWN
            denom = max(1e-4, self._cfg.slowdown_distance_m - self._cfg.stop_distance_m)
            frac = max(0.0, min(1.0, (rel_range - self._cfg.stop_distance_m) / denom))
            speed_scale = (
                self._cfg.min_slowdown_scale
                + (1.0 - self._cfg.min_slowdown_scale) * frac
            )
            long_range = (
                metrics.front_min_m
                if vx_tgt > self._cfg.deadband_eps
                else (metrics.rear_min_m if vx_tgt < -self._cfg.deadband_eps else math.inf)
            )
            lat_range = (
                metrics.left_min_m
                if vy_tgt > self._cfg.deadband_eps
                else (metrics.right_min_m if vy_tgt < -self._cfg.deadband_eps else math.inf)
            )
            if long_range < self._cfg.slowdown_release_distance_m:
                vx_tgt *= speed_scale
            if lat_range < self._cfg.slowdown_release_distance_m:
                vy_tgt *= speed_scale
            reason = f'SLOWDOWN({rel_range:.2f}m,scale={speed_scale:.2f})'

        if fusion_fallback:
            fb_scale = max(0.0, min(1.0, self._cfg.fusion_fallback_speed_scale))
            if vx_tgt > 0.0:
                vx_tgt *= fb_scale
            speed_scale = min(speed_scale, fb_scale)
            if risk_level < RISK_SLOWDOWN:
                risk_level = RISK_SLOWDOWN
            reason = 'FUSION_FALLBACK' if reason == 'OK' else f'{reason}+FUSION_FALLBACK'

        vx_out = 0.0 if vx_blocked else _slew_limit(
            self._prev_out[0], vx_tgt, self._cfg.max_accel_vx, dt
        )
        vy_out = 0.0 if vy_blocked else _slew_limit(
            self._prev_out[1], vy_tgt, self._cfg.max_accel_vy, dt
        )
        wz_out = _slew_limit(self._prev_out[2], wz_tgt, self._cfg.max_accel_wz, dt)

        vx_out = _sanitize_clamp(vx_out, self._cfg.vx_min, self._cfg.vx_max)
        vy_out = _sanitize_clamp(vy_out, -self._cfg.vy_max, self._cfg.vy_max)
        wz_out = _sanitize_clamp(wz_out, -self._cfg.wz_max, self._cfg.wz_max)

        self._prev_out = (vx_out, vy_out, wz_out)
        return SafetyDecision(
            vx=vx_out,
            vy=vy_out,
            wz=wz_out,
            estop_active=False,
            safe_to_move=safe_to_move,
            risk_level=risk_level,
            min_obstacle_distance=min_obs_dist,
            speed_scale=speed_scale,
            cmd_timeout=False,
            sensor_timeout=False,
            lidar_fusion_fallback=fusion_fallback,
            active_reason=reason,
        )
