"""
dashboard/callbacks.py

Dash callback definitions for QualityRadar dashboard.
Callbacks refresh metrics, charts, and alert log on an interval timer.
"""

from __future__ import annotations

import json
import random
from datetime import datetime

import plotly.graph_objects as go
import plotly.express as px
from dash import Input, Output, html
import dash_bootstrap_components as dbc


# ── Simulated data source ─────────────────────────────────────────────────────
# Replace with real DB/API queries in production (qualityradar.store or REST API)

ANNOTATORS = ["ann_alice", "ann_bob", "ann_carol", "ann_dave", "ann_eve"]
_history: dict[str, list[float]] = {a: [] for a in ANNOTATORS}
_spc_values: list[float] = []
_batch_ids: list[str] = []
_alerts: list[str] = []
_rng = random.Random(42)


def _simulate_batch():
    batch_num = len(_spc_values) + 1
    batch_id = f"batch-{batch_num:04d}"
    batch_quality = _rng.gauss(0.88, 0.04)
    # Inject drift every 20 batches
    if batch_num % 20 == 0:
        batch_quality -= 0.12
    _spc_values.append(round(max(0.5, min(1.0, batch_quality)), 4))
    _batch_ids.append(batch_id)

    for ann in ANNOTATORS:
        f1 = _rng.gauss(0.87, 0.05)
        _history[ann].append(round(max(0.5, min(1.0, f1)), 4))

    # Alert if quality drops
    if batch_quality < 0.80:
        _alerts.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] WARNING batch {batch_id}: quality={batch_quality:.3f} < 0.80 SLA")

    return batch_id


def register_callbacks(app):

    @app.callback(
        Output("metrics-store", "data"),
        Input("refresh-interval", "n_intervals"),
    )
    def refresh_data(n):
        _simulate_batch()
        return json.dumps({
            "spc_values": _spc_values[-50:],
            "batch_ids": _batch_ids[-50:],
            "history": {a: _history[a][-20:] for a in ANNOTATORS},
            "alerts": _alerts[:20],
        })

    @app.callback(
        Output("team-f1-display", "children"),
        Output("team-kappa-display", "children"),
        Output("n-annotations", "children"),
        Output("n-alarms-display", "children"),
        Output("last-updated", "children"),
        Input("metrics-store", "data"),
    )
    def update_kpis(data_json):
        if not data_json:
            return "--", "--", "--", "--", ""
        d = json.loads(data_json)
        f1s = [v[-1] for v in d["history"].values() if v]
        team_f1 = sum(f1s) / max(len(f1s), 1)
        alarms = sum(1 for v in d["spc_values"] if v < 0.80)
        n_ann = len(d["spc_values"]) * len(ANNOTATORS) * 20
        updated = f"Last updated: {datetime.now().strftime('%H:%M:%S')}"
        return f"{team_f1:.3f}", f"{team_f1*0.92:.3f}", f"{n_ann:,}", str(alarms), updated

    @app.callback(
        Output("spc-chart", "figure"),
        Input("metrics-store", "data"),
    )
    def update_spc_chart(data_json):
        if not data_json:
            return go.Figure()
        d = json.loads(data_json)
        values = d["spc_values"]
        batch_ids = d["batch_ids"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=batch_ids, y=values, mode="lines+markers",
            line={"color": "#3b82f6", "width": 2},
            marker={"size": 5, "color": ["#ef4444" if v < 0.80 else "#3b82f6" for v in values]},
            name="Batch Quality",
        ))
        fig.add_hline(y=0.85, line_dash="dot", line_color="#22c55e", annotation_text="SLA (0.85)")
        fig.add_hline(y=0.80, line_dash="dot", line_color="#ef4444", annotation_text="Critical (0.80)")
        fig.update_layout(
            plot_bgcolor="#0f172a", paper_bgcolor="#1e293b",
            font={"color": "#94a3b8", "size": 11},
            margin={"l": 40, "r": 20, "t": 10, "b": 40},
            xaxis={"showgrid": False, "tickangle": -30},
            yaxis={"showgrid": True, "gridcolor": "#334155", "range": [0.5, 1.0]},
        )
        return fig

    @app.callback(
        Output("leaderboard-table", "children"),
        Input("metrics-store", "data"),
    )
    def update_leaderboard(data_json):
        if not data_json:
            return []
        d = json.loads(data_json)
        rows = []
        sorted_anns = sorted(
            ANNOTATORS,
            key=lambda a: d["history"][a][-1] if d["history"][a] else 0,
            reverse=True,
        )
        for i, ann in enumerate(sorted_anns):
            hist = d["history"][ann]
            f1 = hist[-1] if hist else 0
            trend = "+" if len(hist) > 1 and hist[-1] > hist[-2] else "-"
            color = "#22c55e" if f1 >= 0.85 else "#ef4444"
            rows.append(html.Div([
                html.Span(f"{i+1}. {ann}", style={"color": "#e2e8f0", "fontSize": "13px"}),
                html.Span(f" {f1:.3f} {trend}", style={"color": color, "fontSize": "13px", "float": "right"}),
            ], style={"padding": "6px 0", "borderBottom": "1px solid #334155"}))
        return rows

    @app.callback(
        Output("disagreement-heatmap", "figure"),
        Input("metrics-store", "data"),
    )
    def update_heatmap(data_json):
        if not data_json:
            return go.Figure()
        import random as rnd
        rnd.seed(len(_spc_values))
        n = len(ANNOTATORS)
        z = [[round(rnd.gauss(0.15, 0.05), 3) if i != j else 0 for j in range(n)] for i in range(n)]
        fig = go.Figure(go.Heatmap(
            z=z, x=ANNOTATORS, y=ANNOTATORS,
            colorscale="RdYlGn_r",
            zmin=0, zmax=0.4,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
        ))
        fig.update_layout(
            plot_bgcolor="#0f172a", paper_bgcolor="#1e293b",
            font={"color": "#94a3b8", "size": 10},
            margin={"l": 80, "r": 20, "t": 10, "b": 60},
        )
        return fig

    @app.callback(
        Output("f1-trend-chart", "figure"),
        Input("metrics-store", "data"),
    )
    def update_f1_trend(data_json):
        if not data_json:
            return go.Figure()
        d = json.loads(data_json)
        fig = go.Figure()
        colors = ["#3b82f6", "#22c55e", "#f59e0b", "#a855f7", "#ef4444"]
        for ann, color in zip(ANNOTATORS, colors):
            hist = d["history"][ann]
            fig.add_trace(go.Scatter(
                y=hist, mode="lines",
                name=ann, line={"color": color, "width": 2},
            ))
        fig.add_hline(y=0.85, line_dash="dot", line_color="#475569")
        fig.update_layout(
            plot_bgcolor="#0f172a", paper_bgcolor="#1e293b",
            font={"color": "#94a3b8", "size": 11},
            margin={"l": 40, "r": 20, "t": 10, "b": 40},
            xaxis={"showgrid": False},
            yaxis={"showgrid": True, "gridcolor": "#334155", "range": [0.5, 1.0]},
            legend={"font": {"size": 10}},
        )
        return fig

    @app.callback(
        Output("alert-log", "children"),
        Input("metrics-store", "data"),
    )
    def update_alert_log(data_json):
        if not data_json or not _alerts:
            return html.P("No alerts.", style={"color": "#64748b", "fontSize": "13px"})
        return [
            html.Div(
                alert,
                style={"color": "#fca5a5" if "WARNING" in alert else "#94a3b8",
                       "fontSize": "12px", "fontFamily": "monospace", "padding": "3px 0"},
            )
            for alert in _alerts[:15]
        ]
