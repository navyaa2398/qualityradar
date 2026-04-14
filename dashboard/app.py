"""
dashboard/app.py

QualityRadar real-time monitoring dashboard powered by Plotly Dash.

Usage:
    python dashboard/app.py
    # Open http://localhost:8050
"""

import dash
from dashboard.layouts import build_layout
from dashboard.callbacks import register_callbacks

app = dash.Dash(
    __name__,
    title="QualityRadar",
    update_title=None,
    suppress_callback_exceptions=True,
)

app.layout = build_layout()
register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
