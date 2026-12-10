"""Behavior Tree & FSM supervisor for Go2 EDU intelligent target tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Set, Tuple

from .bt_core import Action, Blackboard, Condition, Fallback, NodeStatus, Sequence
from .kalman_predictor import KalmanTargetPredictor, OdomPose
from .reid_matcher import (
    LockedSignature,
    ReIDMatchConfig,
    STATUS_LOST,
    STATUS_OCCLUDED,
    STATUS_TRACKING,
    TargetRecord,
    build_locked_signature,
    reacquire_target_by_reid,
    resolve_target_cartesian,
    select_primary_target,
    select_target_by_id,
    select_target_by_point,
)

STATE_IDLE = 0
STATE_TRACKING = 1
STATE_OCCLUDED_PREDICT = 2
STATE_SEARCHING = 3
STATE_PAUSED = 4
STATE_ESTOP = 5
STATE_FAULT = 6
STATE_PARKED = 7

STATE_NAMES: Dict[int, str] = {
    STATE_IDLE: 'IDLE',
    STATE_TRACKING: 'TRACKING',
    STATE_OCCLUDED_PREDICT: 'OCCLUDED_PREDICT',
    STATE_SEARCHING: 'SEARCHING',
    STATE_PAUSED: 'PAUSED',
    STATE_ESTOP: 'ESTOP',
    STATE_FAULT: 'FAULT',
    STATE_PARKED: 'PARKED',
}

GESTURE_NONE = 0
GESTURE_START_RESUME = 1
GESTURE_PAUSE = 2
GESTURE_STOP = 3
GESTURE_POINT_SELECT = 4


@dataclass
class GestureRecord:
    """Lightweight representation of go2_interfaces/GestureCommand."""

    gesture_name: str = ''
    gesture_code: int = GESTURE_NONE
    finger_count: int = 0
    confidence: float = 0.0
    hold_duration: float = 0.0
    triggered: bool = False
    point_x_norm: float = 0.0
    point_y_norm: float = 0.0
    timestamp: float = 0.0


@dataclass
class SafetyRecord:
    """Lightweight representation of go2_interfaces/SafetyStatus."""

    estop_active: bool = False
    safe_to_move: bool = True
    risk_level: int = 0
    min_obstacle_distance: float = 10.0
    speed_scale: float = 1.0
    cmd_timeout: bool = False
    sensor_timeout: bool = False
    lidar_fusion_fallback: bool = False
    active_reason: str = ''
    timestamp: float = 0.0
    received: bool = False


@dataclass
class BehaviorConfig:
    """Runtime parameters governing FSM/BT timeouts, ReID, and Kalman prediction."""

    tick_hz: float = 20.0
    default_target_class: str = 'person'
    auto_lock_on_start: bool = False
    detection_stale_sec: float = 0.50
    occlusion_enter_sec: float = 0.35
    occlusion_predict_sec: float = 1.50
    search_timeout_sec: float = 8.00
    search_sweep_half_sec: float = 4.00
    search_default_bearing_rad: float = 0.55
    clear_lock_on_search_timeout: bool = True
    park_after_search_timeout: bool = False
    clear_lock_on_estop: bool = True
    require_safety_status: bool = False
    safety_stale_sec: float = 1.00
    safety_hold_timeout_sec: float = 8.00
    reid_switch_min_missing_sec: float = 0.25
    distractor_memory_sec: float = 12.00
    point_select_starts_tracking: bool = True
    kalman_process_noise_pos: float = 0.08
    kalman_process_noise_vel: float = 0.60
    kalman_measurement_noise_pos: float = 0.12
    kalman_vel_decay_per_sec: float = 0.85
    kalman_max_speed_mps: float = 2.50
    kalman_min_predict_dist_m: float = 0.35
    kalman_max_predict_dist_m: float = 8.00
    reid: ReIDMatchConfig = field(default_factory=ReIDMatchConfig)


@dataclass
class BehaviorTickOutput:
    """Snapshot published on /behavior/state and /behavior/predicted_target."""

    state: int
    state_name: str
    locked_target_id: int
    target_class: str
    target_distance: float
    target_bearing: float
    state_elapsed_sec: float
    status_reason: str
    predicted_target: Optional[TargetRecord] = None


class BehaviorSupervisor:
    """Behavior Tree supervisor managing tracking, occlusion prediction, and search."""

    def __init__(self, config: Optional[BehaviorConfig] = None) -> None:
        self.cfg = config or BehaviorConfig()
        self._kalman = KalmanTargetPredictor(
            process_noise_pos=self.cfg.kalman_process_noise_pos,
            process_noise_vel=self.cfg.kalman_process_noise_vel,
            measurement_noise_pos=self.cfg.kalman_measurement_noise_pos,
            vel_decay_per_sec=self.cfg.kalman_vel_decay_per_sec,
            max_speed_mps=self.cfg.kalman_max_speed_mps,
            min_predict_dist_m=self.cfg.kalman_min_predict_dist_m,
            max_predict_dist_m=self.cfg.kalman_max_predict_dist_m,
        )

        self._state: int = STATE_IDLE
        self._state_enter_time: float = 0.0
        self._state_initialized: bool = False
        self._status_reason: str = 'Waiting for target lock or start command'

        self._locked_target_id: int = -1
        self._locked_class: str = self.cfg.default_target_class
        self._signature: Optional[LockedSignature] = None
        self._auto_lock_armed: bool = bool(self.cfg.auto_lock_on_start)
        self._auto_lock_pending: bool = False

        self._last_seen_time: float = 0.0
        self._last_distance: float = 0.0
        self._last_bearing: float = 0.0
        self._search_sign: float = 1.0
        self._search_bearing_mag: float = self.cfg.search_default_bearing_rad
        self._manual_search: bool = False
        self._explicit_lost_seen: bool = False

        self._detections: List[TargetRecord] = []
        self._detections_time: float = -1e9
        self._fused_by_id: Dict[int, TargetRecord] = {}
        self._odom: OdomPose = OdomPose()
        self._safety: SafetyRecord = SafetyRecord()

        self._fault_active: bool = False
        self._fault_reason: str = ''
        self._pending_stop: bool = False
        self._pending_pause: bool = False
        self._pending_reason: str = ''
        self._safety_hold_active: bool = False
        self._safety_hold_start_time: float = 0.0
        self._distractor_ids: Dict[int, float] = {}
        self._last_gesture_stamp: float = -1.0

        self._bb = Blackboard()
        self._bt_root = self._build_behavior_tree()

    def _build_behavior_tree(self) -> Fallback:
        return Fallback(
            'RootPrioritySelector',
            [
                Sequence(
                    'EstopBranch',
                    [
                        Condition('IsEstopActive', lambda bb: self._is_estop_active(bb.get('now'))),
                        Action('EnterEstop', lambda bb: self._act_estop(bb.get('now'))),
                    ],
                ),
                Sequence(
                    'FaultBranch',
                    [
                        Condition('IsFaultActive', lambda _: self._fault_active),
                        Action('HoldFault', lambda bb: self._act_fault(bb.get('now'))),
                    ],
                ),
                Sequence(
                    'StopBranch',
                    [
                        Condition('HasStopRequest', lambda _: self._pending_stop),
                        Action('StopAndUnlock', lambda bb: self._act_stop(bb.get('now'))),
                    ],
                ),
                Sequence(
                    'PauseBranch',
                    [
                        Condition(
                            'IsPausedOrPauseRequested',
                            lambda _: self._pending_pause or (
                                self._state == STATE_PAUSED and not self._safety_hold_active
                            ),
                        ),
                        Action('HoldPaused', lambda bb: self._act_paused(bb.get('now'))),
                    ],
                ),
                Sequence(
                    'ActiveGoalBranch',
                    [
                        Condition('HasActiveGoal', lambda bb: self._prepare_active_goal(bb.get('now'))),
                        Fallback(
                            'TrackOrRecoverSelector',
                            [
                                Action('TrackVisibleTarget', lambda bb: self._act_track(bb.get('now'))),
                                Action('OccludedPredict', lambda bb: self._act_occluded_predict(bb.get('now'))),
                                Action('SearchTarget', lambda bb: self._act_search(bb.get('now'))),
                                Action('SafetyHoldWait', lambda bb: self._act_safety_hold(bb.get('now'))),
                                Action('SearchTimeout', lambda bb: self._act_search_timeout(bb.get('now'))),
                            ],
                        ),
                    ],
                ),
                Action('IdleAction', lambda bb: self._act_idle(bb.get('now'))),
            ],
        )

    def update_image_size(self, width: float, height: float) -> None:
        """Update image dimensions used for normalized point selection."""
        if width > 0.0 and height > 0.0:
            self.cfg.reid.image_width = float(width)
            self.cfg.reid.image_height = float(height)

    def on_odom(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        vx: float,
        vy: float,
        wz: float,
        now: float,
    ) -> None:
        """Update latest robot odometry pose and twist."""
        self._odom = OdomPose(
            x=float(x),
            y=float(y),
            z=float(z),
            yaw=float(yaw),
            vx=float(vx),
            vy=float(vy),
            wz=float(wz),
            timestamp=float(now),
            valid=True,
        )

    def on_safety_status(self, safety: SafetyRecord, now: float) -> None:
        """Update latest safety supervisor status."""
        safety.timestamp = float(now) if safety.timestamp <= 0.0 else float(safety.timestamp)
        safety.received = True
        self._safety = safety

    def on_detections(self, targets: List[TargetRecord], now: float) -> None:
        """Store latest detection array and check explicit STATUS_LOST for locked ID."""
        self._detections = list(targets)
        self._detections_time = float(now)
        self._explicit_lost_seen = False
        if self._locked_target_id >= 0:
            for t in self._detections:
                if t.target_id == self._locked_target_id and t.tracking_status == STATUS_LOST:
                    self._explicit_lost_seen = True
                    break

    def on_fused_target(self, target: TargetRecord, now: float) -> None:
        """Cache fused 3D target observation by target_id."""
        target.timestamp = float(now) if target.timestamp <= 0.0 else float(target.timestamp)
        if target.target_id >= 0:
            self._fused_by_id[target.target_id] = target
            if target.target_id == self._locked_target_id and target.tracking_status == STATUS_LOST:
                self._explicit_lost_seen = True

    def on_gesture(self, gesture: GestureRecord, now: float) -> None:
        """Process an incoming GestureCommand message (acting only on triggered events)."""
        if not gesture.triggered:
            return
        if gesture.timestamp > 0.0 and abs(gesture.timestamp - self._last_gesture_stamp) <= 1e-6:
            return
        self._last_gesture_stamp = float(gesture.timestamp) if gesture.timestamp > 0.0 else float(now)

        code = gesture.gesture_code
        if code == GESTURE_STOP:
            if not self._is_estop_active(now) and not self._fault_active:
                self._pending_stop = True
                self._pending_pause = False
                self._pending_reason = 'Gesture STOP received'
        elif code == GESTURE_PAUSE:
            if not self._is_estop_active(now) and not self._fault_active:
                self._pending_pause = True
                self._pending_stop = False
                self._safety_hold_active = False
                self._pending_reason = 'Gesture PAUSE received'
        elif code == GESTURE_START_RESUME:
            self._handle_start_or_resume(now, source='Gesture START/RESUME')
        elif code == GESTURE_POINT_SELECT:
            if self._is_estop_active(now) or self._fault_active:
                return
            candidates = self._get_fresh_candidates(now)
            matched = select_target_by_point(
                candidates,
                gesture.point_x_norm,
                gesture.point_y_norm,
                target_class='',
                cfg=self.cfg.reid,
            )
            if matched is not None:
                self._latch_target(matched, now, candidates=candidates)
                if self.cfg.point_select_starts_tracking:
                    self._pending_pause = False
                    self._pending_stop = False
                    self._safety_hold_active = False
                    self._transition(
                        STATE_TRACKING,
                        now,
                        f'Gesture POINT_SELECT locked target id={matched.target_id}',
                    )

    def handle_set_target_lock(
        self,
        lock: bool,
        target_id: int,
        target_class: str,
        norm_x: float,
        norm_y: float,
        now: float,
    ) -> Tuple[bool, int, str]:
        """Handle /behavior/set_target_lock service request."""
        if not lock:
            self._unlock_target()
            self._auto_lock_armed = False
            self._auto_lock_pending = False
            self._pending_pause = False
            if self._state not in (STATE_ESTOP, STATE_FAULT):
                self._transition(STATE_IDLE, now, 'Target unlocked via service')
            return (True, -1, 'Target unlocked')

        if self._is_estop_active(now):
            return (False, self._locked_target_id, 'Rejected: E-Stop active')
        if self._fault_active:
            return (False, self._locked_target_id, 'Rejected: Fault active')

        candidates = self._get_fresh_candidates(now)
        desired_class = target_class.strip() or self.cfg.default_target_class
        matched: Optional[TargetRecord] = None

        if target_id > 0:
            matched = select_target_by_id(candidates, target_id, min_conf=0.0)
            if matched is None:
                return (False, self._locked_target_id, f'Target id={target_id} not found in current detections')
        elif self._is_point_specified(norm_x, norm_y):
            matched = select_target_by_point(
                candidates,
                norm_x,
                norm_y,
                target_class=target_class.strip(),
                cfg=self.cfg.reid,
            )
            if matched is None:
                return (
                    False,
                    self._locked_target_id,
                    f'No target found near point ({norm_x:.2f}, {norm_y:.2f})',
                )
        else:
            matched = select_primary_target(
                candidates,
                target_class=desired_class,
                min_conf=self.cfg.reid.min_track_confidence,
            )
            if matched is None:
                return (False, self._locked_target_id, f'No visible target of class "{desired_class}"')

        self._latch_target(matched, now, candidates=candidates)
        self._pending_pause = False
        self._pending_stop = False
        self._safety_hold_active = False
        self._transition(STATE_TRACKING, now, f'Locked target id={matched.target_id} ({matched.class_name})')
        return (True, matched.target_id, f'Locked target id={matched.target_id}')

    def handle_set_tracking_mode(self, command: str, now: float) -> Tuple[bool, int, str]:
        """Handle /behavior/set_tracking_mode service request."""
        cmd = command.strip().lower()
        if cmd == 'fault':
            self._fault_active = True
            self._fault_reason = 'Fault triggered via service'
            self._transition(STATE_FAULT, now, self._fault_reason)
            return (True, self._state, self._fault_reason)

        if cmd == 'reset':
            self._fault_active = False
            self._fault_reason = ''
            self._unlock_target()
            self._pending_pause = False
            self._pending_stop = False
            self._auto_lock_pending = False
            self._auto_lock_armed = bool(self.cfg.auto_lock_on_start)
            if self._is_estop_active(now):
                self._transition(STATE_ESTOP, now, 'E-Stop active after reset')
                return (True, self._state, 'Cleared fault; E-Stop still active')
            self._transition(STATE_IDLE, now, 'Reset to IDLE')
            return (True, self._state, 'Behavior reset to IDLE')

        if self._is_estop_active(now):
            self._transition(STATE_ESTOP, now, self._safety.active_reason or 'Safety E-Stop active')
            return (False, self._state, f'Rejected "{cmd}": Safety E-Stop active')
        if self._fault_active:
            return (False, self._state, f'Rejected "{cmd}": Fault active (use reset)')

        if cmd in ('start', 'resume'):
            ok, msg = self._handle_start_or_resume(now, source=f'Service {cmd}')
            return (ok, self._state, msg)
        if cmd == 'pause':
            self._pending_pause = True
            self._pending_stop = False
            self._safety_hold_active = False
            self._pending_reason = 'Paused via service'
            self._transition(STATE_PAUSED, now, self._pending_reason)
            return (True, self._state, 'Tracking paused')
        if cmd in ('stop', 'idle'):
            self._pending_stop = True
            self._pending_pause = False
            self._pending_reason = f'Stopped via service ({cmd})'
            self._act_stop(now)
            return (True, self._state, 'Tracking stopped and unlocked')
        if cmd == 'search':
            if not self._safe_to_search(now):
                return (False, self._state, 'Rejected "search": safety blocks motion')
            self._pending_pause = False
            self._pending_stop = False
            self._auto_lock_pending = (self._locked_target_id < 0)
            self._manual_search = True
            self._prepare_search_direction()
            self._transition(STATE_SEARCHING, now, 'Manual search started via service')
            return (True, self._state, 'Searching for target')

        return (False, self._state, f'Unsupported tracking mode command: "{command}"')

    def tick(self, now: float) -> BehaviorTickOutput:
        """Advance Behavior Tree & FSM by one tick and return published state."""
        now = float(now)
        if not self._state_initialized:
            self._state_initialized = True
            self._state_enter_time = now

        self._bb.set('now', now)
        self._bb.set('matched_target', None)
        self._bb.set('predicted_target', None)

        self._bt_root.tick(self._bb)

        elapsed = max(0.0, now - self._state_enter_time)
        return BehaviorTickOutput(
            state=self._state,
            state_name=STATE_NAMES[self._state],
            locked_target_id=self._locked_target_id,
            target_class=self._locked_class if self._locked_target_id >= 0 else '',
            target_distance=float(self._last_distance if self._state in (STATE_TRACKING, STATE_OCCLUDED_PREDICT) else 0.0),
            target_bearing=float(self._current_output_bearing(now)),
            state_elapsed_sec=float(elapsed),
            status_reason=self._status_reason,
            predicted_target=self._bb.get('predicted_target'),
        )

    def _current_output_bearing(self, now: float) -> float:
        if self._state == STATE_SEARCHING:
            t_search = max(0.0, now - self._state_enter_time)
            sign = self._search_sign
            if self.cfg.search_sweep_half_sec > 0.0 and t_search >= self.cfg.search_sweep_half_sec:
                sign = -self._search_sign
            return sign * self._search_bearing_mag
        if self._state in (STATE_TRACKING, STATE_OCCLUDED_PREDICT):
            return self._last_bearing
        return 0.0

    def _handle_start_or_resume(self, now: float, source: str) -> Tuple[bool, str]:
        if self._is_estop_active(now):
            return (False, f'{source} rejected: E-Stop active')
        if self._fault_active:
            return (False, f'{source} rejected: Fault active')

        self._pending_pause = False
        self._pending_stop = False
        self._safety_hold_active = False
        self._auto_lock_armed = True
        candidates = self._get_fresh_candidates(now)

        if self._locked_target_id >= 0:
            matched = self._find_locked_or_reid(candidates, now)
            if matched is not None:
                self._update_from_observation(matched, now)
                self._transition(STATE_TRACKING, now, f'{source}: tracking locked id={self._locked_target_id}')
                return (True, f'Tracking target id={self._locked_target_id}')
            self._manual_search = True
            if self._safe_to_search(now):
                self._prepare_search_direction()
                self._transition(STATE_SEARCHING, now, f'{source}: locked target absent, searching')
                return (True, 'Locked target absent; searching')
            self._act_safety_hold(now)
            return (True, 'Locked target absent; paused search waiting on safety')

        primary = select_primary_target(
            candidates,
            target_class=self.cfg.default_target_class,
            min_conf=self.cfg.reid.min_track_confidence,
        )
        if primary is not None:
            self._latch_target(primary, now, candidates=candidates)
            self._transition(STATE_TRACKING, now, f'{source}: auto-locked id={primary.target_id}')
            return (True, f'Auto-locked target id={primary.target_id}')

        if self._safe_to_search(now):
            self._auto_lock_pending = True
            self._manual_search = True
            self._prepare_search_direction()
            self._transition(STATE_SEARCHING, now, f'{source}: scanning for "{self.cfg.default_target_class}"')
            return (True, f'Searching for "{self.cfg.default_target_class}"')

        self._transition(STATE_IDLE, now, f'{source}: no target visible and safety blocks search')
        return (False, 'No target visible and safety blocks search')

    def _is_estop_active(self, now: float) -> bool:
        return bool(self._safety.received and self._safety.estop_active)

    def _safe_to_search(self, now: float) -> bool:
        if self._is_estop_active(now):
            return False
        if self.cfg.require_safety_status:
            if not self._safety.received:
                return False
            if (now - self._safety.timestamp) > self.cfg.safety_stale_sec:
                return False
            return bool(self._safety.safe_to_move)
        if self._safety.received:
            return bool(self._safety.safe_to_move)
        return True

    def _act_estop(self, now: float) -> NodeStatus:
        self._pending_pause = False
        self._pending_stop = False
        self._safety_hold_active = False
        self._auto_lock_armed = False
        self._auto_lock_pending = False
        if self.cfg.clear_lock_on_estop:
            self._unlock_target()
        reason = self._safety.active_reason or 'Safety E-Stop active'
        self._transition(STATE_ESTOP, now, reason)
        return NodeStatus.RUNNING

    def _act_fault(self, now: float) -> NodeStatus:
        self._safety_hold_active = False
        self._transition(STATE_FAULT, now, self._fault_reason or 'Supervisor fault')
        return NodeStatus.RUNNING

    def _act_stop(self, now: float) -> NodeStatus:
        reason = self._pending_reason or 'Stopped and unlocked'
        self._pending_stop = False
        self._pending_pause = False
        self._safety_hold_active = False
        self._auto_lock_armed = False
        self._auto_lock_pending = False
        self._unlock_target()
        self._transition(STATE_IDLE, now, reason)
        return NodeStatus.SUCCESS

    def _act_paused(self, now: float) -> NodeStatus:
        reason = self._pending_reason if self._pending_pause else self._status_reason
        self._pending_pause = False
        self._safety_hold_active = False
        if self._state != STATE_PAUSED:
            self._transition(STATE_PAUSED, now, reason or 'Tracking paused')
        return NodeStatus.RUNNING

    def _prepare_active_goal(self, now: float) -> bool:
        if self._state == STATE_ESTOP:
            self._auto_lock_armed = False
            self._auto_lock_pending = False
            if self.cfg.clear_lock_on_estop:
                self._unlock_target()
            else:
                self._pending_pause = True
                self._transition(STATE_PAUSED, now, 'E-Stop released; paused until resume')
                return False
            self._transition(STATE_IDLE, now, 'E-Stop released; waiting in IDLE for start/resume')
            return False

        candidates = self._get_fresh_candidates(now)

        if self._locked_target_id < 0 and self._auto_lock_armed and not self._auto_lock_pending:
            primary = select_primary_target(
                candidates,
                target_class=self.cfg.default_target_class,
                min_conf=self.cfg.reid.min_track_confidence,
            )
            if primary is not None:
                self._latch_target(primary, now, candidates=candidates)
                self._bb.set('matched_target', primary)
                return True

        if self._locked_target_id >= 0:
            matched = self._find_locked_or_reid(candidates, now)
            self._bb.set('matched_target', matched)
            return True

        if self._auto_lock_pending:
            primary = select_primary_target(
                candidates,
                target_class=self.cfg.default_target_class,
                min_conf=self.cfg.reid.min_track_confidence,
            )
            if primary is not None:
                self._latch_target(primary, now, candidates=candidates)
                self._bb.set('matched_target', primary)
            return True

        return False

    def _act_track(self, now: float) -> NodeStatus:
        matched: Optional[TargetRecord] = self._bb.get('matched_target')
        if matched is not None:
            reid_switched = (matched.target_id != self._locked_target_id)
            self._safety_hold_active = False
            self._update_from_observation(matched, now)
            reason = (
                f'Re-acquired via ReID -> id={matched.target_id} (sim={matched.reid_similarity:.2f})'
                if reid_switched
                else f'Tracking target id={matched.target_id}'
            )
            self._transition(STATE_TRACKING, now, reason)
            return NodeStatus.RUNNING

        if self._locked_target_id >= 0 and not self._explicit_lost_seen:
            missing_sec = max(0.0, now - self._last_seen_time)
            if self._state == STATE_TRACKING and missing_sec <= self.cfg.occlusion_enter_sec:
                return NodeStatus.RUNNING

        return NodeStatus.FAILURE

    def _act_occluded_predict(self, now: float) -> NodeStatus:
        if self._locked_target_id < 0:
            return NodeStatus.FAILURE

        if self._state != STATE_OCCLUDED_PREDICT:
            if self._state == STATE_SEARCHING or self._safety_hold_active:
                return NodeStatus.FAILURE
            self._transition(
                STATE_OCCLUDED_PREDICT,
                now,
                f'Target id={self._locked_target_id} occluded; predicting trajectory',
            )

        occluded_elapsed = max(0.0, now - self._state_enter_time)
        if occluded_elapsed >= self.cfg.occlusion_predict_sec:
            return NodeStatus.FAILURE

        pos, vel, dist, bearing, dist_valid = self._kalman.predict(now, self._odom, decay_velocity=True)
        self._last_distance = dist
        self._last_bearing = bearing
        self._bb.set(
            'predicted_target',
            TargetRecord(
                target_id=self._locked_target_id,
                class_name=self._locked_class,
                confidence=0.5,
                distance=dist,
                bearing=bearing,
                velocity=vel,
                position_3d=pos,
                distance_valid=dist_valid,
                tracking_status=STATUS_OCCLUDED,
                reid_similarity=self._signature.reid_similarity if self._signature else 0.0,
                timestamp=now,
            ),
        )
        return NodeStatus.RUNNING

    def _act_search(self, now: float) -> NodeStatus:
        if not self._safe_to_search(now):
            return NodeStatus.FAILURE

        self._safety_hold_active = False
        if self._state != STATE_SEARCHING:
            self._prepare_search_direction()
            self._transition(
                STATE_SEARCHING,
                now,
                f'Searching toward bearing {self._search_sign * self._search_bearing_mag:+.2f} rad',
            )

        if (now - self._state_enter_time) >= self.cfg.search_timeout_sec:
            return NodeStatus.FAILURE

        return NodeStatus.RUNNING

    def _act_safety_hold(self, now: float) -> NodeStatus:
        if self._safe_to_search(now) or self._is_estop_active(now):
            self._safety_hold_active = False
            return NodeStatus.FAILURE

        if not self._safety_hold_active:
            self._safety_hold_active = True
            self._safety_hold_start_time = float(now)

        elapsed = max(0.0, now - self._safety_hold_start_time)
        if elapsed >= self.cfg.safety_hold_timeout_sec:
            self._safety_hold_active = False
            return NodeStatus.FAILURE

        safety_reason = self._safety.active_reason or 'RISK_STOP'
        self._transition(
            STATE_PAUSED,
            now,
            f'Paused search: waiting on safety ({safety_reason})',
        )
        return NodeStatus.RUNNING

    def _act_search_timeout(self, now: float) -> NodeStatus:
        search_timed_out = self._safe_to_search(now)
        park = (
            search_timed_out
            and self._state == STATE_SEARCHING
            and self._locked_target_id >= 0
            and not self._manual_search
            and self.cfg.clear_lock_on_search_timeout
            and self.cfg.park_after_search_timeout
        )
        reason = (
            'Search timeout expired; stopped safely'
            if search_timed_out
            else 'Search blocked by safety timeout; stopped in IDLE'
        )
        self._safety_hold_active = False
        self._auto_lock_pending = False
        self._auto_lock_armed = False
        if self.cfg.clear_lock_on_search_timeout:
            self._unlock_target()
        if park:
            self._transition(STATE_PARKED, now, 'Search timeout expired; parking after target loss')
        else:
            self._transition(STATE_IDLE, now, reason)
        return NodeStatus.SUCCESS

    def _act_idle(self, now: float) -> NodeStatus:
        if self._state not in (STATE_IDLE, STATE_PARKED):
            self._transition(STATE_IDLE, now, 'Idle')
        return NodeStatus.SUCCESS

    def _get_fresh_candidates(self, now: float) -> List[TargetRecord]:
        merged: Dict[int, TargetRecord] = {}
        if (now - self._detections_time) <= self.cfg.detection_stale_sec:
            for det in self._detections:
                fused = self._fused_by_id.get(det.target_id)
                if fused is not None and (now - fused.timestamp) <= self.cfg.detection_stale_sec and fused.distance_valid:
                    merged[det.target_id] = TargetRecord(
                        target_id=det.target_id,
                        class_name=det.class_name or fused.class_name,
                        confidence=max(det.confidence, fused.confidence),
                        bbox=det.bbox,
                        center_x=det.center_x,
                        center_y=det.center_y,
                        distance=fused.distance,
                        bearing=fused.bearing,
                        velocity=fused.velocity,
                        position_3d=fused.position_3d,
                        distance_valid=True,
                        tracking_status=det.tracking_status if det.tracking_status != 0 else fused.tracking_status,
                        reid_similarity=det.reid_similarity if det.reid_similarity > 0.0 else fused.reid_similarity,
                        timestamp=max(det.timestamp, fused.timestamp),
                    )
                else:
                    merged[det.target_id] = det

        for tid, fused in list(self._fused_by_id.items()):
            if (now - fused.timestamp) > self.cfg.detection_stale_sec:
                continue
            if tid not in merged:
                merged[tid] = fused

        return list(merged.values())

    def _find_locked_or_reid(
        self, candidates: List[TargetRecord], now: float
    ) -> Optional[TargetRecord]:
        direct = select_target_by_id(
            candidates,
            self._locked_target_id,
            min_conf=self.cfg.reid.min_track_confidence,
        )
        if direct is not None:
            self._record_co_observed_distractors(candidates, direct.target_id, now)
            return direct

        missing_sec = max(0.0, now - self._last_seen_time)
        if (
            self._state == STATE_TRACKING
            and missing_sec < self.cfg.reid_switch_min_missing_sec
            and not self._explicit_lost_seen
        ):
            return None

        excluded = self._active_distractor_ids(now)
        pred_odom = self._kalman.get_odom_position()
        return reacquire_target_by_reid(
            candidates,
            signature=self._signature,
            pred_odom_pos=pred_odom,
            pred_bearing=self._last_bearing,
            missing_sec=missing_sec,
            odom=self._odom,
            cfg=self.cfg.reid,
            excluded_ids=excluded,
        )

    def _record_co_observed_distractors(
        self, candidates: List[TargetRecord], locked_id: int, now: float
    ) -> None:
        cutoff = float(now) - self.cfg.distractor_memory_sec
        self._distractor_ids = {
            tid: ts for tid, ts in self._distractor_ids.items() if ts >= cutoff and tid != locked_id
        }
        for det in candidates:
            if det.target_id >= 0 and det.target_id != locked_id and det.confidence >= self.cfg.reid.min_track_confidence:
                self._distractor_ids[det.target_id] = float(now)

    def _active_distractor_ids(self, now: float) -> Set[int]:
        cutoff = float(now) - self.cfg.distractor_memory_sec
        return {
            tid for tid, ts in self._distractor_ids.items()
            if ts >= cutoff and tid != self._locked_target_id
        }

    def _latch_target(
        self,
        target: TargetRecord,
        now: float,
        candidates: Optional[List[TargetRecord]] = None,
    ) -> None:
        self._locked_target_id = int(target.target_id)
        self._locked_class = target.class_name or self.cfg.default_target_class
        self._auto_lock_pending = False
        self._safety_hold_active = False
        self._distractor_ids.clear()
        if candidates is not None:
            self._record_co_observed_distractors(candidates, self._locked_target_id, now)
        self._kalman.reset()
        self._update_from_observation(target, now)

    def _update_from_observation(self, target: TargetRecord, now: float) -> None:
        self._manual_search = False
        self._locked_target_id = int(target.target_id)
        if target.class_name:
            self._locked_class = target.class_name
        self._signature = build_locked_signature(
            target, self.cfg.reid.image_width, self.cfg.reid.image_height
        )
        px, py, pz, dist, bearing = resolve_target_cartesian(target)
        self._kalman.update(
            now=now,
            odom=self._odom,
            px=px,
            py=py,
            pz=pz,
            distance=dist,
            bearing=bearing,
            distance_valid=target.distance_valid,
            vel_base=target.velocity,
        )
        self._last_seen_time = float(now)
        self._last_bearing = float(bearing)
        if target.distance_valid and dist > 0.0:
            self._last_distance = float(dist)
        self._explicit_lost_seen = False

    def _unlock_target(self) -> None:
        self._manual_search = False
        self._locked_target_id = -1
        self._signature = None
        self._distractor_ids.clear()
        self._kalman.reset()
        self._last_distance = 0.0
        self._last_bearing = 0.0
        self._explicit_lost_seen = False

    def _prepare_search_direction(self) -> None:
        self._search_sign = 1.0 if self._last_bearing >= 0.0 else -1.0
        self._search_bearing_mag = max(
            0.35,
            min(1.50, abs(self._last_bearing) if abs(self._last_bearing) > 0.05 else self.cfg.search_default_bearing_rad),
        )

    def _transition(self, new_state: int, now: float, reason: str) -> None:
        if new_state != self._state:
            self._state = new_state
            self._state_enter_time = float(now)
        self._status_reason = reason

    @staticmethod
    def _is_point_specified(norm_x: float, norm_y: float) -> bool:
        if not (0.0 <= norm_x <= 1.0 and 0.0 <= norm_y <= 1.0):
            return False
        return (norm_x > 0.0) or (norm_y > 0.0)
