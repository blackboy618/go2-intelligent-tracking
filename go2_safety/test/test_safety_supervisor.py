import math

from go2_safety.safety_logic import (
    RISK_ESTOP,
    RISK_NORMAL,
    RISK_SLOWDOWN,
    RISK_STOP,
    SafetyConfig,
    SafetySupervisorLogic,
    ScanMetrics,
    compute_scan_metrics,
)


def _make_cfg(**overrides) -> SafetyConfig:
    cfg = SafetyConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_200ms_command_watchdog_zeros_output():
    cfg = _make_cfg(require_scan=False)
    sup = SafetySupervisorLogic(cfg)
    metrics = ScanMetrics()

    # Receive valid command at t=1.0
    assert sup.on_command_received(1.00, 0.30, 0.0, 0.20) is True
    dec_ok = sup.evaluate(
        now_mono=1.10, dt=0.02, scan_age_sec=999.0, has_scan=False, metrics=metrics
    )
    assert dec_ok.cmd_timeout is False
    assert dec_ok.vx > 0.0

    # At t=1.25 (age 0.25s > 0.20s watchdog) -> immediate zero output & cmd_timeout=True
    dec_to = sup.evaluate(
        now_mono=1.25, dt=0.02, scan_age_sec=999.0, has_scan=False, metrics=metrics
    )
    assert dec_to.cmd_timeout is True
    assert (dec_to.vx, dec_to.vy, dec_to.wz) == (0.0, 0.0, 0.0)
    assert dec_to.active_reason == 'CMD_TIMEOUT'


def test_500ms_scan_timeout_and_optional_sensor_free_mode():
    cfg = _make_cfg(require_scan=True)
    sup = SafetySupervisorLogic(cfg)
    metrics = ScanMetrics(front_min_m=3.0, omni_min_m=3.0, valid=True)
    sup.on_command_received(1.00, 0.35, 0.0, 0.0)

    # Fresh scan (<= 0.50s) permits movement
    dec_ok = sup.evaluate(
        now_mono=1.02, dt=0.5, scan_age_sec=0.45, has_scan=True, metrics=metrics
    )
    assert dec_ok.sensor_timeout is False
    assert dec_ok.safe_to_move is True
    assert math.isclose(dec_ok.vx, 0.35, abs_tol=1e-6)

    # Stale scan (> 0.50s) forces immediate zero stop
    dec_stale = sup.evaluate(
        now_mono=1.04, dt=0.02, scan_age_sec=0.52, has_scan=True, metrics=metrics
    )
    assert dec_stale.sensor_timeout is True
    assert dec_stale.safe_to_move is False
    assert dec_stale.risk_level == RISK_STOP
    assert (dec_stale.vx, dec_stale.vy, dec_stale.wz) == (0.0, 0.0, 0.0)

    # Sensor-free Stage 1/3 unit mode (require_scan=False) allows valid commands without /scan
    sup_no_scan = SafetySupervisorLogic(_make_cfg(require_scan=False))
    sup_no_scan.on_command_received(2.00, 0.25, 0.0, 0.15)
    dec_free = sup_no_scan.evaluate(
        now_mono=2.02, dt=0.5, scan_age_sec=999.0, has_scan=False, metrics=ScanMetrics()
    )
    assert dec_free.sensor_timeout is False
    assert dec_free.safe_to_move is True
    assert math.isclose(dec_free.vx, 0.25, abs_tol=1e-6)


def test_malformed_scan_stops_and_valid_no_return_scan_recovers():
    cfg = _make_cfg()
    sup = SafetySupervisorLogic(cfg)
    assert sup.on_command_received(1.0, 0.30, 0.10, 0.20)

    def evaluate_scan(ranges, angle_increment=0.1):
        metrics = compute_scan_metrics(ranges, 0.0, angle_increment, 0.15, 15.0, cfg)
        return sup.evaluate(
            now_mono=1.05, dt=0.02, scan_age_sec=0.0, has_scan=True, metrics=metrics
        )

    assert evaluate_scan([math.inf] * 36).vx > 0.0
    assert not compute_scan_metrics([math.inf], 0.0, 0.1, 0.15, 15.0, cfg, angle_max=3.5).valid
    for ranges, angle_increment in (
        ([], 0.1),
        ([math.nan] * 36, 0.1),
        ([math.inf] + [math.nan] * 35, 0.1),
        ([0.0] * 36, 0.1),
        ([3.0] * 36, 0.0),
    ):
        decision = evaluate_scan(ranges, angle_increment)
        assert not decision.safe_to_move
        assert (decision.vx, decision.vy, decision.wz) == (0.0, 0.0, 0.0)

    assert evaluate_scan([math.inf] * 36).vx > 0.0


def test_directional_hysteresis_slowdown_stop_and_omni_stop():
    cfg = _make_cfg()
    sup = SafetySupervisorLogic(cfg)
    t = 1.0

    def step(vx_cmd, vy_cmd, wz_cmd, metrics):
        nonlocal t
        t += 0.5
        sup.on_command_received(t, vx_cmd, vy_cmd, wz_cmd)
        return sup.evaluate(
            now_mono=t + 0.01, dt=0.5, scan_age_sec=0.05, has_scan=True, metrics=metrics
        )

    # 1. Clear -> RISK_NORMAL
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=1.50, omni_min_m=1.50, valid=True))
    assert dec.risk_level == RISK_NORMAL
    assert math.isclose(dec.vx, 0.40, abs_tol=1e-6)

    # 2. Enter slowdown (< 0.90m) -> RISK_SLOWDOWN
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=0.75, omni_min_m=0.75, valid=True))
    assert dec.risk_level == RISK_SLOWDOWN
    assert 0.0 < dec.vx < 0.40
    assert dec.safe_to_move is True

    # 3. Hysteresis hold inside [0.90, 1.02) stays in RISK_SLOWDOWN
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=0.95, omni_min_m=0.95, valid=True))
    assert dec.risk_level == RISK_SLOWDOWN

    # 4. Enter stop (< 0.46m) -> RISK_STOP
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=0.42, omni_min_m=0.42, valid=True))
    assert dec.risk_level == RISK_STOP
    assert dec.safe_to_move is False
    assert dec.vx == 0.0

    # 5. Hysteresis hold inside [0.46, 0.56) remains stopped
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=0.52, omni_min_m=0.52, valid=True))
    assert dec.risk_level == RISK_STOP
    assert dec.vx == 0.0

    # 6. Clear beyond 1.02m returns to RISK_NORMAL
    dec = step(0.40, 0.0, 0.0, ScanMetrics(front_min_m=1.10, omni_min_m=1.10, valid=True))
    assert dec.risk_level == RISK_NORMAL
    assert math.isclose(dec.vx, 0.40, abs_tol=1e-6)

    # 7. Omni stop (< 0.28m anywhere in 360 deg, e.g. diagonal 45 deg) stops all axes
    ranges = [3.0] * 360
    ranges[225] = 0.25  # +45 deg when angle_min=-pi, step=1deg -> index 225
    omni_metrics = compute_scan_metrics(
        ranges, -math.pi, 2.0 * math.pi / 360.0, 0.15, 15.0, cfg
    )
    assert omni_metrics.omni_min_m < 0.28
    dec_omni = step(0.30, 0.10, 0.40, omni_metrics)
    assert dec_omni.risk_level == RISK_STOP
    assert dec_omni.safe_to_move is False
    assert (dec_omni.vx, dec_omni.vy, dec_omni.wz) == (0.0, 0.0, 0.0)


def test_estop_latch_and_release_requires_fresh_command():
    cfg = _make_cfg(require_scan=False)
    sup = SafetySupervisorLogic(cfg)
    metrics = ScanMetrics()

    # Running normally
    sup.on_command_received(1.00, 0.30, 0.0, 0.10)
    dec = sup.evaluate(1.02, 0.5, 999.0, False, metrics)
    assert dec.vx > 0.0

    # Engage E-stop -> immediate RISK_ESTOP and zero output
    sup.engage_estop('OPERATOR_BUTTON')
    dec_es = sup.evaluate(1.04, 0.02, 999.0, False, metrics)
    assert dec_es.estop_active is True
    assert dec_es.safe_to_move is False
    assert dec_es.risk_level == RISK_ESTOP
    assert (dec_es.vx, dec_es.vy, dec_es.wz) == (0.0, 0.0, 0.0)

    # Commands arriving while E-stop is active stay blocked
    sup.on_command_received(1.06, 0.35, 0.0, 0.0)
    dec_still = sup.evaluate(1.08, 0.02, 999.0, False, metrics)
    assert dec_still.estop_active is True
    assert (dec_still.vx, dec_still.vy, dec_still.wz) == (0.0, 0.0, 0.0)

    # Release E-stop at t=1.10 -> MUST remain zero until a brand-new command arrives after 1.10
    sup.release_estop(1.10)
    dec_rel = sup.evaluate(1.12, 0.02, 999.0, False, metrics)
    assert dec_rel.estop_active is False
    assert dec_rel.cmd_timeout is True
    assert (dec_rel.vx, dec_rel.vy, dec_rel.wz) == (0.0, 0.0, 0.0)
    assert dec_rel.active_reason == 'AWAIT_FRESH_CMD_AFTER_ESTOP'

    # Brand-new command after release unlocks motion
    sup.on_command_received(1.15, 0.28, 0.0, 0.0)
    dec_resumed = sup.evaluate(1.17, 0.5, 999.0, False, metrics)
    assert dec_resumed.estop_active is False
    assert dec_resumed.cmd_timeout is False
    assert math.isclose(dec_resumed.vx, 0.28, abs_tol=1e-6)


def test_nan_inf_rejection_and_fusion_fallback_flag():
    cfg = _make_cfg(require_scan=False)
    sup = SafetySupervisorLogic(cfg)
    metrics = ScanMetrics()

    # Valid command first
    assert sup.on_command_received(1.00, 0.30, 0.0, 0.0) is True
    dec = sup.evaluate(1.02, 0.5, 999.0, False, metrics, fusion_fallback=True)
    assert dec.lidar_fusion_fallback is True
    assert dec.risk_level == RISK_SLOWDOWN
    assert math.isclose(dec.vx, 0.15, abs_tol=1e-6)

    # Inject NaN/Inf -> rejected completely, output forced to 0.0
    assert sup.on_command_received(1.05, math.nan, 0.0, 0.0) is False
    dec_nan = sup.evaluate(1.06, 0.02, 999.0, False, metrics)
    assert dec_nan.cmd_timeout is True
    assert dec_nan.active_reason == 'INVALID_CMD_NAN'
    assert (dec_nan.vx, dec_nan.vy, dec_nan.wz) == (0.0, 0.0, 0.0)

    assert sup.on_command_received(1.08, 0.20, 0.0, math.inf) is False
    dec_inf = sup.evaluate(1.09, 0.02, 999.0, False, metrics)
    assert (dec_inf.vx, dec_inf.vy, dec_inf.wz) == (0.0, 0.0, 0.0)
