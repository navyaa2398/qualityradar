"""
dashboard/layouts.py

Page layout definitions for the QualityRadar Dash dashboard.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc


def build_layout():
    return dbc.Container(
        fluid=True,
        style={"backgroundColor": "#0f172a", "minHeight": "100vh", "padding": "24px"},
        children=[

            # Header
            dbc.Row([
                dbc.Col([
                    html.H2(
                        "QualityRadar",
                        style={"color": "#f1f5f9", "fontWeight": "700", "marginBottom": "4px"}
                    ),
                    html.P(
                        "Annotation Quality Monitoring Dashboard",
                        style={"color": "#94a3b8", "marginBottom": "0"}
                    ),
                ], width=8),
                dbc.Col([
                    html.Div(
                        id="last-updated",
                        style={"color": "#64748b", "textAlign": "right", "paddingTop": "12px"}
                    ),
                ], width=4),
            ], style={"marginBottom": "24px"}),

            # KPI cards row
            dbc.Row([
                dbc.Col(_kpi_card("team-f1-display",    "Team F1",         "#22c55e"), width=3),
                dbc.Col(_kpi_card("team-kappa-display",  "Team Kappa",      "#3b82f6"), width=3),
                dbc.Col(_kpi_card("n-annotations",       "Annotations",     "#a855f7"), width=3),
                dbc.Col(_kpi_card("n-alarms-display",    "SPC Alarms",      "#ef4444"), width=3),
            ], style={"marginBottom": "24px"}),

            # SPC chart + annotator leaderboard
            dbc.Row([
                dbc.Col([
                    _panel("SPC Quality Control Chart", dcc.Graph(id="spc-chart", style={"height": "300px"})),
                ], width=8),
                dbc.Col([
                    _panel("Annotator Leaderboard", html.Div(id="leaderboard-table")),
                ], width=4),
            ], style={"marginBottom": "24px"}),

            # Disagreement heatmap + difficulty histogram
            dbc.Row([
                dbc.Col([
                    _panel("Annotator Disagreement Heatmap",
                           dcc.Graph(id="disagreement-heatmap", style={"height": "320px"})),
                ], width=6),
                dbc.Col([
                    _panel("Per-Annotator F1 Over Time",
                           dcc.Graph(id="f1-trend-chart", style={"height": "320px"})),
                ], width=6),
            ], style={"marginBottom": "24px"}),

            # Alert log
            dbc.Row([
                dbc.Col([
                    _panel("Alert Log", html.Div(id="alert-log", style={"maxHeight": "200px", "overflowY": "auto"})),
                ], width=12),
            ]),

            # Auto-refresh interval
            dcc.Interval(id="refresh-interval", interval=15_000, n_intervals=0),
            dcc.Store(id="metrics-store"),
        ]
    )


def _kpi_card(component_id: str, label: str, color: str):
    return dbc.Card(
        dbc.CardBody([
            html.P(label, style={"color": "#94a3b8", "fontSize": "12px", "marginBottom": "4px"}),
            html.H3(id=component_id, children="--", style={"color": color, "fontWeight": "700"}),
        ]),
        style={"backgroundColor": "#1e293b", "border": f"1px solid {color}22"},
    )


def _panel(title: str, content):
    return dbc.Card(
        dbc.CardBody([
            html.P(title, style={"color": "#94a3b8", "fontSize": "13px",
                                  "fontWeight": "600", "marginBottom": "12px"}),
            content,
        ]),
        style={"backgroundColor": "#1e293b", "border": "1px solid #334155"},
    )
