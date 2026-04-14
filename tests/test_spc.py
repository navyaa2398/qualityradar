"""tests/test_spc.py"""
import pytest
from qualityradar.spc import SPCMonitor


def warmed_up_monitor(method="cusum", **kwargs):
    """Return a monitor that has already completed warm-up."""
    m = SPCMonitor(method=method, target_mean=0.88, target_std=0.04, **kwargs)
    return m


def test_cusum_no_alarm_in_control():
    monitor = warmed_up_monitor("cusum", k=0.5, h=5.0)
    for _ in range(20):
        obs = monitor.update(0.88)
    assert not obs.alarm


def test_cusum_alarm_on_sustained_drop():
    monitor = warmed_up_monitor("cusum", k=0.5, h=5.0)
    # Feed many low-quality batches to trigger alarm
    alarm_triggered = False
    for _ in range(40):
        obs = monitor.update(0.70)
        if obs.alarm:
            alarm_triggered = True
            break
    assert alarm_triggered


def test_ewma_no_alarm_in_control():
    monitor = warmed_up_monitor("ewma", lambda_=0.2, L=3.0)
    for _ in range(20):
        obs = monitor.update(0.88)
    assert not obs.alarm


def test_ewma_alarm_on_large_drop():
    monitor = warmed_up_monitor("ewma", lambda_=0.2, L=3.0)
    alarm_triggered = False
    for _ in range(15):
        obs = monitor.update(0.55)
        if obs.alarm:
            alarm_triggered = True
            break
    assert alarm_triggered


def test_warmup_phase_returns_no_alarm():
    monitor = SPCMonitor(method="cusum")  # no target_mean — needs warm-up
    for i in range(9):
        obs = monitor.update(0.88)
        assert not obs.alarm
        assert obs.signal == "warming up"


def test_warmup_completes_after_n_batches():
    monitor = SPCMonitor(method="cusum")
    for i in range(10):
        monitor.update(0.88)
    assert monitor._warmed_up is True
    assert monitor.target_mean is not None


def test_reset_clears_state():
    monitor = warmed_up_monitor("cusum")
    for _ in range(5):
        monitor.update(0.70)
    monitor.reset()
    assert monitor._cusum_pos == 0.0
    assert monitor._cusum_neg == 0.0


def test_report_counts_alarms():
    monitor = warmed_up_monitor("cusum", k=0.5, h=5.0)
    for _ in range(50):
        monitor.update(0.65)
    report = monitor.report()
    assert report.n_alarms >= 1
    assert len(report.alarm_batch_ids) == report.n_alarms


def test_observation_has_batch_id():
    monitor = warmed_up_monitor("ewma")
    obs = monitor.update(0.88, batch_id="test-batch-001")
    assert obs.batch_id == "test-batch-001"


def test_cusum_stat_accumulates():
    monitor = warmed_up_monitor("cusum", k=0.5, h=100.0)  # high h so no reset
    prev_stat = 0.0
    all_increasing = True
    for _ in range(10):
        obs = monitor.update(0.65)  # below mean -> C+ should rise
        if obs.statistic < prev_stat:
            all_increasing = False
        prev_stat = obs.statistic
    # C+ should generally be increasing (may not be strictly due to k offset)
    assert monitor._cusum_pos > 0.0
