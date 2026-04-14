"""
examples/detect_drift.py

Simulate an annotation quality stream and detect drift using SPC.
Demonstrates both CUSUM and EWMA monitors side by side.

Usage:
    python examples/detect_drift.py
"""

import random
from qualityradar.spc import SPCMonitor

rng = random.Random(0)

print("=" * 60)
print("QualityRadar — SPC Drift Detection Demo")
print("=" * 60)

for method in ["cusum", "ewma"]:
    print(f"\n--- {method.upper()} Monitor ---")
    monitor = SPCMonitor(
        method=method,
        target_mean=0.88,
        target_std=0.04,
        k=0.5,
        h=5.0,
        lambda_=0.2,
        L=3.0,
    )

    print(f"{'Batch':<10} {'Quality':<10} {'Statistic':<12} {'Alarm'}")
    print("-" * 45)

    for batch_num in range(1, 41):
        # Inject drift at batch 25: quality drops from 0.88 to 0.74
        if batch_num < 25:
            quality = rng.gauss(0.88, 0.03)
        else:
            quality = rng.gauss(0.74, 0.03)

        quality = round(max(0.5, min(1.0, quality)), 4)
        obs = monitor.update(quality, batch_id=f"batch-{batch_num:03d}")

        alarm_marker = " <-- ALARM" if obs.alarm else ""
        print(f"  batch-{batch_num:03d}  {obs.value:.4f}    {obs.statistic:.4f}      {obs.alarm}{alarm_marker}")

        if obs.alarm and obs.signal:
            print(f"           Signal: {obs.signal}")

    report = monitor.report()
    print(f"\n  {report.summary()}")
    rng = random.Random(0)  # reset rng for fair comparison
