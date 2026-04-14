# QualityRadar: Statistical Auditing and Annotation Quality Monitoring System

QualityRadar is a real-time annotation quality monitoring system built on a Spark-based statistical auditing pipeline. It tracks per-annotator performance, detects systematic drift using Statistical Process Control (SPC), surfaces distribution shifts in incoming annotation batches, and provides a live Plotly Dash dashboard.

---

## Features

- Real-time annotation quality dashboard (Plotly Dash)
- Per-annotator F1, precision, recall, and consistency tracking
- Stratified sampling engine for audit queue generation
- Statistical Process Control: CUSUM and EWMA control charts for drift detection
- Meta-audit module: calibrated annotator confidence scores, dynamic task routing
- Automated SLA breach alerting with configurable thresholds
- Disagreement heatmaps across annotator pairs and task categories
- PostgreSQL-backed audit trail with full annotation history
- Spark-based pipeline for processing millions of annotations at scale

---

## Project Structure

```
qualityradar/
├── qualityradar/
│   ├── __init__.py
│   ├── sampler.py            # Stratified sampling for audit queue generation
│   ├── spc.py                # Statistical Process Control (CUSUM, EWMA)
│   ├── annotator_metrics.py  # Per-annotator F1, precision, recall, kappa
│   ├── meta_audit.py         # Meta-audit: auditor accuracy, task routing
│   ├── alerting.py           # SLA breach detection and alert dispatch
│   └── store.py              # PostgreSQL-backed annotation store
├── dashboard/
│   ├── app.py                # Plotly Dash application entry point
│   ├── layouts.py            # Page layouts and component structure
│   └── callbacks.py          # Dash callback definitions
├── pipeline/
│   ├── spark_pipeline.py     # PySpark batch auditing pipeline
│   └── batch_runner.py       # Orchestration and scheduling
├── tests/
│   ├── test_spc.py
│   ├── test_annotator_metrics.py
│   ├── test_meta_audit.py
│   ├── test_sampler.py
│   └── fixtures/
│       ├── sample_annotations.json
│       └── gold_labels.json
├── examples/
│   ├── run_audit.py
│   ├── detect_drift.py
│   └── route_tasks.py
├── configs/
│   └── qualityradar_config.yaml
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/avaibhav/qualityradar.git
cd qualityradar
pip install -e .
```

### Run the Dashboard

```bash
python dashboard/app.py
# Open http://localhost:8050
```

### Run an Audit

```python
from qualityradar.annotator_metrics import AnnotatorMetrics
from qualityradar.spc import SPCMonitor

metrics = AnnotatorMetrics(gold_label_path="data/gold_labels.json")
report = metrics.evaluate_batch(annotations)

monitor = SPCMonitor(method="cusum", threshold=5.0)
for batch in incoming_batches:
    result = monitor.update(batch.quality_score)
    if result.alarm:
        print(f"Drift detected in batch {batch.id}: {result.signal}")
```

### Run the Spark Pipeline

```bash
spark-submit pipeline/spark_pipeline.py \
    --input s3://annotations/incoming/ \
    --gold s3://annotations/gold/ \
    --output s3://annotations/audit_results/
```

---

## SPC Methods

QualityRadar implements two industrial-grade SPC control charts:

### CUSUM (Cumulative Sum)
Detects small, sustained shifts in quality metrics. Best for catching gradual annotator drift.

```python
monitor = SPCMonitor(method="cusum", k=0.5, h=5.0)
# k = reference value (half the shift to detect)
# h = decision interval (alarm threshold)
```

### EWMA (Exponentially Weighted Moving Average)
Weights recent observations more heavily. Best for detecting sudden quality drops.

```python
monitor = SPCMonitor(method="ewma", lambda_=0.2, L=3.0)
# lambda_ = smoothing parameter (0 = ignore new data, 1 = ignore history)
# L = control limit multiplier (typically 3.0 for 3-sigma)
```

---

## Meta-Audit and Task Routing

```python
from qualityradar.meta_audit import MetaAuditor

auditor = MetaAuditor(gold_label_path="data/gold_labels.json")
scores = auditor.score_annotators(annotation_records)

# Route high-ambiguity tasks to best annotators
routing = auditor.route_tasks(tasks, annotators=scores, strategy="top_k", k=3)
```

---

## Alerting

```python
from qualityradar.alerting import AlertManager

manager = AlertManager(
    sla_threshold=0.85,        # minimum acceptable F1
    channels=["slack", "email"],
    slack_webhook_url="https://hooks.slack.com/...",
)
manager.check_and_alert(annotator_metrics)
```

---

## Running Tests

```bash
pytest tests/ -v --cov=qualityradar --cov-report=term-missing
```

---

## License

MIT
