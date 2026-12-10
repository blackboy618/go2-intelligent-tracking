import math

from go2_behavior.behavior_logic import (
    BehaviorConfig,
    BehaviorSupervisor,
    GESTURE_PAUSE,
    GESTURE_POINT_SELECT,
    GESTURE_START_RESUME,
    GESTURE_STOP,
    GestureRecord,
    STATE_ESTOP,
    STATE_FAULT,
    STATE_IDLE,
    STATE_OCCLUDED_PREDICT,
    STATE_PARKED,
    STATE_PAUSED,
    STATE_SEARCHING,
    STATE_TRACKING,
    SafetyRecord,
)
from go2_behavior.reid_matcher import STATUS_LOST, STATUS_OCCLUDED, STATUS_TRACKING, TargetRecord


def _person(
    tid: int,
    dist: float = 2.0,
    bearing: float = 0.0,
    reid: float = 0.90,
    bbox=(560.0, 140.0, 720.0, 580.0),
    status: int = STATUS_TRACKING,
    vx: float = 0.0,
    now: float = 0.0,
) -> TargetRecord:
    px = dist * math.cos(bearing)
    py = dist * math.sin(bearing)
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    return TargetRecord(
        target_id=tid,
        class_name='person',
        confidence=0.90,
        bbox=bbox,
        center_x=cx,
        center_y=cy,
        distance=dist,
        bearing=bearing,
        velocity=(vx, 0.0, 0.0),
        position_3d=(px, py, 0.0),
        distance_valid=True,
        tracking_status=status,
        reid_similarity=reid,
        timestamp=now,
    )


def test_auto_lock_on_start_and_occlusion_reid_reacquire():
    cfg = BehaviorConfig(auto_lock_on_start=True, occlusion_enter_sec=0.35, occlusion_predict_sec=1.5)
    sup = BehaviorSupervisor(cfg)

    # Initially IDLE with no targets
    out = sup.tick(0.0)
    assert out.state == STATE_IDLE

    # Primary person arrives -> auto-locks & enters TRACKING
    sup.on_detections([_person(7, dist=2.2, bearing=0.25, vx=0.5, now=0.1)], now=0.1)
    out = sup.tick(0.1)
    assert out.state == STATE_TRACKING
    assert out.locked_target_id == 7

    # Brief 0.20s dropout (< 0.35s) remains TRACKING
    sup.on_detections([], now=0.30)
    out = sup.tick(0.30)
    assert out.state == STATE_TRACKING

    # Dropout exceeds 0.35s -> enters OCCLUDED_PREDICT with bounded predicted target
    out = sup.tick(0.50)
    assert out.state == STATE_OCCLUDED_PREDICT
    assert out.predicted_target is not None
    assert out.predicted_target.tracking_status == STATUS_OCCLUDED
    assert out.predicted_target.target_id == 7
    assert out.predicted_target.distance_valid is True
    assert 2.0 < out.predicted_target.distance < 4.0

    # Target reappears at t=0.90 with a NEW ByteTrack ID=14 (ReID=0.86) alongside distractor ID=99 (ReID=0.30)
    sup.on_detections(
        [
            _person(99, dist=2.3, bearing=0.20, reid=0.30, now=0.90),
            _person(14, dist=2.5, bearing=0.26, reid=0.86, now=0.90),
        ],
        now=0.90,
    )
    out = sup.tick(0.90)
    assert out.state == STATE_TRACKING
    assert out.locked_target_id == 14


def test_occlusion_to_search_and_safe_timeout_to_idle():
    cfg = BehaviorConfig(
        occlusion_enter_sec=0.35,
        occlusion_predict_sec=1.50,
        search_timeout_sec=8.00,
        search_sweep_half_sec=4.00,
    )
    sup = BehaviorSupervisor(cfg)
    sup.on_safety_status(SafetyRecord(estop_active=False, safe_to_move=True), now=0.0)
    sup.on_detections([_person(3, dist=2.0, bearing=-0.45, now=0.0)], now=0.0)
    ok, tid, _ = sup.handle_set_target_lock(True, 3, '', 0.0, 0.0, now=0.0)
    assert ok and tid == 3
    assert sup.tick(0.0).state == STATE_TRACKING

    # Explicit STATUS_LOST triggers OCCLUDED_PREDICT
    sup.on_detections([_person(3, status=STATUS_LOST, now=0.2)], now=0.2)
    assert sup.tick(0.2).state == STATE_OCCLUDED_PREDICT

    # After 1.5s occlusion prediction -> enters SEARCHING toward last known bearing (-0.45)
    out = sup.tick(1.75)
    assert out.state == STATE_SEARCHING
    assert out.target_bearing < 0.0

    # Past half sweep (4.0s into search), sweeps opposite direction (+bearing)
    out_flip = sup.tick(6.00)
    assert out_flip.state == STATE_SEARCHING
    assert out_flip.target_bearing > 0.0

    # After 8.0s search timeout -> transitions safely to IDLE and unlocks
    out_end = sup.tick(9.80)
    assert out_end.state == STATE_IDLE
    assert out_end.locked_target_id == -1


def test_safety_blocks_search_when_unsafe():
    cfg = BehaviorConfig(
        park_after_search_timeout=True,
        occlusion_enter_sec=0.30,
        occlusion_predict_sec=1.0,
        safety_hold_timeout_sec=3.0,
    )
    sup = BehaviorSupervisor(cfg)
    sup.on_safety_status(SafetyRecord(estop_active=False, safe_to_move=True), now=0.0)
    sup.on_detections([_person(5, now=0.0)], now=0.0)
    sup.handle_set_target_lock(True, 5, '', 0.0, 0.0, now=0.0)
    assert sup.tick(0.0).state == STATE_TRACKING

    # Target occluded + transient RISK_STOP (safe_to_move=False)
    sup.on_detections([], now=0.4)
    assert sup.tick(0.4).state == STATE_OCCLUDED_PREDICT
    sup.on_safety_status(
        SafetyRecord(estop_active=False, safe_to_move=False, risk_level=2, active_reason='DIRECTION_BLOCKED'),
        now=1.45,
    )
    # Must hold in PAUSED (paused search) preserving locked_target_id instead of aborting to IDLE
    out = sup.tick(1.50)
    assert out.state == STATE_PAUSED
    assert out.locked_target_id == 5

    # When transient RISK_STOP clears -> resumes SEARCHING with lock preserved
    sup.on_safety_status(SafetyRecord(estop_active=False, safe_to_move=True, risk_level=0), now=2.10)
    out_resume = sup.tick(2.10)
    assert out_resume.state == STATE_SEARCHING
    assert out_resume.locked_target_id == 5

    # Persistent unsafe block exceeding safety_hold_timeout_sec safely falls back to IDLE
    sup.on_safety_status(
        SafetyRecord(estop_active=False, safe_to_move=False, risk_level=2, active_reason='WALL_BLOCKED'),
        now=2.30,
    )
    assert sup.tick(2.30).state == STATE_PAUSED
    out_timeout = sup.tick(5.40)
    assert out_timeout.state == STATE_IDLE
    assert out_timeout.locked_target_id == -1


def _searching_supervisor() -> BehaviorSupervisor:
    cfg = BehaviorConfig(
        auto_lock_on_start=True,
        occlusion_predict_sec=0.1,
        search_timeout_sec=0.5,
        park_after_search_timeout=True,
    )
    sup = BehaviorSupervisor(cfg)
    sup.on_detections([_person(5, now=0.1)], now=0.1)
    assert sup.tick(0.1).state == STATE_TRACKING
    sup.on_detections([], now=0.5)
    assert sup.tick(0.5).state == STATE_OCCLUDED_PREDICT
    assert sup.tick(0.7).state == STATE_SEARCHING
    return sup


def test_autonomous_search_timeout_parks_until_explicit_resume():
    sup = _searching_supervisor()
    out = sup.tick(1.3)
    assert out.state == STATE_PARKED
    assert out.state_name == 'PARKED'
    assert out.locked_target_id == -1
    assert out.predicted_target is None

    sup.on_detections([_person(9, now=1.4)], now=1.4)
    out = sup.tick(1.4)
    assert out.state_name == 'PARKED'
    assert out.locked_target_id == -1

    ok, state, _ = sup.handle_set_tracking_mode('resume', now=1.5)
    assert ok and state == STATE_TRACKING
    assert sup.tick(1.5).locked_target_id == 9


def test_manual_search_timeout_does_not_park_even_with_a_lock():
    sup = _searching_supervisor()
    ok, state, _ = sup.handle_set_tracking_mode('search', now=0.8)
    assert ok and state == STATE_SEARCHING
    out = sup.tick(1.3)
    assert out.state == STATE_IDLE
    assert out.locked_target_id == -1


def test_search_timeout_with_preserved_lock_does_not_park():
    sup = _searching_supervisor()
    sup.cfg.clear_lock_on_search_timeout = False
    out = sup.tick(1.3)
    assert out.state == STATE_IDLE
    assert out.locked_target_id == 5


def test_parked_yields_to_operator_and_safety_states():
    for command, expected in (('stop', STATE_IDLE), ('pause', STATE_PAUSED), ('fault', STATE_FAULT)):
        sup = _searching_supervisor()
        assert sup.tick(1.3).state_name == 'PARKED'
        assert sup.handle_set_tracking_mode(command, now=1.4)[:2] == (True, expected)
        assert sup.tick(1.4).state == expected

    sup = _searching_supervisor()
    assert sup.tick(1.3).state_name == 'PARKED'
    sup.handle_set_target_lock(False, -1, '', 0.0, 0.0, now=1.4)
    assert sup.tick(1.4).state == STATE_IDLE

    sup = _searching_supervisor()
    assert sup.tick(1.3).state_name == 'PARKED'
    sup.on_safety_status(SafetyRecord(estop_active=True, safe_to_move=False), now=1.4)
    assert sup.tick(1.4).state == STATE_ESTOP
    sup.on_safety_status(SafetyRecord(estop_active=False, safe_to_move=True), now=1.5)
    assert sup.tick(1.5).state == STATE_IDLE


def test_crossing_concurrent_distractor_cannot_hijack_locked_target():
    cfg = BehaviorConfig(
        occlusion_enter_sec=0.35,
        occlusion_predict_sec=1.50,
        reid_switch_min_missing_sec=0.25,
    )
    sup = BehaviorSupervisor(cfg)
    p1 = _person(1, dist=2.2, bearing=0.05, reid=0.95, now=0.0)
    p2 = _person(2, dist=2.0, bearing=0.35, reid=0.82, now=0.0)
    sup.on_detections([p1, p2], now=0.0)
    ok, tid, _ = sup.handle_set_target_lock(True, 1, 'person', 0.0, 0.0, now=0.0)
    assert ok and tid == 1
    assert sup.tick(0.0).state == STATE_TRACKING

    # Distractor id=2 crosses directly in front of id=1 at bearing=0.08 with high visual sim=0.85!
    # id=1 is hidden for 0.6s -> must NEVER switch locked_target_id onto co-observed distractor id=2!
    for dt in (0.10, 0.25, 0.45, 0.70):
        p2_cross = _person(2, dist=1.8, bearing=0.08, reid=0.85, now=dt)
        sup.on_detections([p2_cross], now=dt)
        out = sup.tick(dt)
        assert out.locked_target_id == 1

    assert out.state == STATE_OCCLUDED_PREDICT

    # Once id=1 re-emerges (either as id=1 or as a brand new ByteTrack id=3 with ReID>=0.72), recovers cleanly
    p1_re = _person(3, dist=2.4, bearing=-0.05, reid=0.88, now=0.95)
    p2_away = _person(2, dist=1.9, bearing=-0.45, reid=0.80, now=0.95)
    sup.on_detections([p2_away, p1_re], now=0.95)
    out_rec = sup.tick(0.95)
    assert out_rec.state == STATE_TRACKING
    assert out_rec.locked_target_id == 3


def test_gesture_transitions_and_estop_preemption():
    sup = BehaviorSupervisor(BehaviorConfig(auto_lock_on_start=False))
    p_left = _person(10, dist=2.0, bearing=0.4, bbox=(120.0, 140.0, 320.0, 580.0), now=0.0)
    p_right = _person(20, dist=2.0, bearing=-0.4, bbox=(900.0, 140.0, 1100.0, 580.0), now=0.0)
    sup.on_detections([p_left, p_right], now=0.0)

    # Untriggered gesture must NOT change state
    sup.on_gesture(
        GestureRecord(gesture_code=GESTURE_POINT_SELECT, triggered=False, point_x_norm=0.78, point_y_norm=0.5),
        now=0.1,
    )
    assert sup.tick(0.1).state == STATE_IDLE

    # Triggered POINT_SELECT on right target (1000/1280 = 0.781) -> locks id=20 & TRACKING
    sup.on_gesture(
        GestureRecord(gesture_code=GESTURE_POINT_SELECT, triggered=True, point_x_norm=0.78, point_y_norm=0.5, timestamp=0.2),
        now=0.2,
    )
    out = sup.tick(0.2)
    assert out.state == STATE_TRACKING
    assert out.locked_target_id == 20

    # GESTURE_PAUSE -> PAUSED while preserving locked_target_id
    sup.on_gesture(GestureRecord(gesture_code=GESTURE_PAUSE, triggered=True, timestamp=0.5), now=0.5)
    out = sup.tick(0.5)
    assert out.state == STATE_PAUSED
    assert out.locked_target_id == 20

    # Target disappears while paused; GESTURE_START_RESUME -> enters SEARCHING
    sup.on_detections([], now=1.0)
    sup.on_gesture(GestureRecord(gesture_code=GESTURE_START_RESUME, triggered=True, timestamp=1.0), now=1.0)
    out = sup.tick(1.0)
    assert out.state == STATE_SEARCHING
    assert out.locked_target_id == 20

    # Target reappears -> back to TRACKING
    sup.on_detections([_person(20, now=1.2)], now=1.2)
    assert sup.tick(1.2).state == STATE_TRACKING

    # E-Stop preempts everything
    sup.on_safety_status(SafetyRecord(estop_active=True, safe_to_move=False, active_reason='Operator E-Stop'), now=1.5)
    out = sup.tick(1.5)
    assert out.state == STATE_ESTOP

    # Start/resume rejected during E-Stop
    ok, _, _ = sup.handle_set_tracking_mode('resume', now=1.6)
    assert ok is False
    assert sup.tick(1.6).state == STATE_ESTOP

    # Releasing E-Stop transitions safely to IDLE (never auto-lunges into TRACKING)
    sup.on_safety_status(SafetyRecord(estop_active=False, safe_to_move=True), now=2.0)
    out = sup.tick(2.0)
    assert out.state == STATE_IDLE
    assert sup.tick(2.1).state == STATE_IDLE

    # Lock again and verify GESTURE_STOP -> IDLE + unlock
    sup.on_detections([_person(20, now=2.2)], now=2.2)
    sup.handle_set_target_lock(True, 20, '', 0.0, 0.0, now=2.2)
    assert sup.tick(2.2).state == STATE_TRACKING
    sup.on_gesture(GestureRecord(gesture_code=GESTURE_STOP, triggered=True, timestamp=2.5), now=2.5)
    out = sup.tick(2.5)
    assert out.state == STATE_IDLE
    assert out.locked_target_id == -1


def test_tracking_mode_services_and_occluded_status_trigger():
    sup = BehaviorSupervisor(BehaviorConfig(occlusion_enter_sec=0.30))
    sup.on_detections([_person(4, now=0.0)], now=0.0)

    ok, state, _ = sup.handle_set_tracking_mode('start', now=0.0)
    assert ok and state == STATE_TRACKING

    # STATUS_OCCLUDED does not refresh last_seen_time, so after 0.30s enters OCCLUDED_PREDICT
    sup.on_detections([_person(4, status=STATUS_OCCLUDED, now=0.35)], now=0.35)
    assert sup.tick(0.35).state == STATE_OCCLUDED_PREDICT

    # Fault & reset
    ok, state, _ = sup.handle_set_tracking_mode('fault', now=0.5)
    assert ok and state == STATE_FAULT
    ok_start, _, _ = sup.handle_set_tracking_mode('start', now=0.6)
    assert not ok_start
    ok_reset, state, _ = sup.handle_set_tracking_mode('reset', now=0.7)
    assert ok_reset and state == STATE_IDLE
