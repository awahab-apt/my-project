"""Build the self-contained HTML dashboard.

Every chart is rendered from the artefacts the pipeline actually produced — no
placeholder numbers. The output is a single file with Plotly.js inlined, so it
opens offline by double-clicking and can be emailed as-is.
"""
from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import load_config
from ..data.classes import CROP_OF, CROP_NAMES, CROP_TO_DISPLAY, CLASS_NAMES, PRETTY_NAMES
from ..utils import get_logger, read_json, setup_logging

log = get_logger("adr.dashboard")

PLOTLY_JS = None


def _plotly_js() -> str:
    global PLOTLY_JS
    if PLOTLY_JS is None:
        from plotly.offline import get_plotlyjs

        PLOTLY_JS = get_plotlyjs()
    return PLOTLY_JS


def _fig_html(fig, div_id: str) -> str:
    import plotly.io as pio

    return pio.to_html(
        fig, full_html=False, include_plotlyjs=False,
        div_id=div_id, config={"displayModeBar": False, "responsive": True},
    )


def _kpi(label: str, value: Any, sub: str = "") -> str:
    return f"""
    <div class="kpi">
      <div class="kpi-label">{html.escape(str(label))}</div>
      <div class="kpi-value">{html.escape(str(value))}</div>
      <div class="kpi-sub">{html.escape(str(sub))}</div>
    </div>"""


def _table(df: pd.DataFrame, columns: list[str] | None = None, limit: int = 25) -> str:
    if df.empty:
        return '<p class="muted">No rows.</p>'
    view = df[columns] if columns else df
    view = view.head(limit)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in view.columns)
    rows = []
    for _, r in view.iterrows():
        cells = "".join(f"<td>{html.escape(_fmt(v))}</td>" for v in r.values)
        rows.append(f"<tr>{cells}</tr>")
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1 else f"{v:,.2f}"
    return str(v)


def build(cfg, out_path: Path) -> Path:
    import plotly.graph_objects as go

    vision = read_json(cfg.paths.artifacts / "vision_metrics.json")
    hazard = read_json(cfg.paths.artifacts / "hazard_metrics.json")
    plotdata = np.load(cfg.paths.artifacts / "plotdata" / "vision_predictions.npz")

    y_test = plotdata["y_test"]
    cal_probs = plotdata["cal_probs"]
    raw_probs = plotdata["raw_probs"]

    # ------------------------------------------------------------- KPI strip
    test = vision["test"]
    clean = vision["leakage_audited"]
    kpis = "".join([
        _kpi("38-class accuracy", f"{test['accuracy_38class']:.1%}",
             f"leakage-audited {clean['accuracy_38class']:.1%}"),
        _kpi("Macro F1", f"{test['macro_f1_38class']:.3f}", "across 38 classes"),
        _kpi("Crop accuracy", f"{test['accuracy_14crop']:.1%}", "14 crop species"),
        _kpi("Disease AUC", f"{test['auc_diseased_binary']:.3f}", "healthy vs diseased"),
        _kpi("Calibration ECE", f"{test['expected_calibration_error']:.3f}",
             f"after T={vision['temperature']:.2f} scaling"),
        _kpi("Hazard alerts", hazard.get("forecast_alerts", 0),
             "live 14-day forecast"),
    ])

    # ------------------------------------------------- per-crop accuracy chart
    from ..models.vision import crop_probabilities

    crop_probs = crop_probabilities(cal_probs)
    crop_pred_names = np.array([CROP_TO_DISPLAY[CROP_NAMES[i]] for i in crop_probs.argmax(axis=1)])
    y_crop_name = np.array([CROP_TO_DISPLAY[CROP_OF[CLASS_NAMES[i]]] for i in y_test])
    crop_rows = []
    for crop in sorted(set(y_crop_name)):
        mask = y_crop_name == crop
        crop_rows.append({
            "crop": crop,
            "accuracy": float((crop_pred_names[mask] == crop).mean()),
            "n": int(mask.sum()),
        })
    crop_df = pd.DataFrame(crop_rows).sort_values("accuracy")
    fig_crop = go.Figure(go.Bar(
        x=crop_df["accuracy"], y=crop_df["crop"], orientation="h",
        marker_color=crop_df["accuracy"].map(
            lambda a: "#16a34a" if a >= 0.9 else ("#eab308" if a >= 0.7 else "#dc2626")),
        text=crop_df["accuracy"].map(lambda a: f"{a:.1%}"),
        textposition="outside", hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig_crop.update_layout(
        title="Crop identification accuracy (14 species)",
        xaxis_title="accuracy", yaxis_title="", template="plotly_white",
        height=460, margin=dict(l=10, r=40, t=50, b=40),
    )

    # ------------------------------------------------------- confusion matrix
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_test, cal_probs.argmax(axis=1)):
        cm[t, p] += 1
    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=[PRETTY_NAMES.get(c, c)[:26] for c in CLASS_NAMES],
        y=[PRETTY_NAMES.get(c, c)[:26] for c in CLASS_NAMES],
        colorscale="Blues", colorbar=dict(title="images"),
        hovertemplate="true=%{y}<br>pred=%{x}<br>count=%{z}<extra></extra>",
    ))
    fig_cm.update_layout(
        title="Confusion matrix — 38-class test set", template="plotly_white",
        height=680, margin=dict(l=210, r=20, t=50, b=180),
        xaxis=dict(tickangle=-60, tickfont=dict(size=8)),
        yaxis=dict(tickfont=dict(size=8), autorange="reversed"),
    )

    # ------------------------------------------------------ calibration curve
    def reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = 12) -> tuple[list, list]:
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
        acc = (pred == y).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if m.sum() > 20:
                xs.append(float(conf[m].mean()))
                ys.append(float(acc[m].mean()))
        return xs, ys

    rx, ry = reliability(raw_probs, y_test)
    cx, cy = reliability(cal_probs, y_test)
    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                                 line=dict(dash="dash", color="#94a3b8")))
    fig_cal.add_trace(go.Scatter(x=rx, y=ry, mode="lines+markers", name="before scaling",
                                 line=dict(color="#dc2626")))
    fig_cal.add_trace(go.Scatter(x=cx, y=cy, mode="lines+markers", name="after temperature scaling",
                                 line=dict(color="#16a34a")))
    fig_cal.update_layout(
        title="Probability calibration on the test set",
        xaxis_title="mean predicted confidence", yaxis_title="observed accuracy",
        template="plotly_white", height=420, margin=dict(l=50, r=20, t=50, b=50),
    )

    # --------------------------------------------------------- feature import.
    imp = pd.DataFrame(vision["explanations"]["permutation_importance_top"][:15])
    fig_imp = go.Figure(go.Bar(
        x=imp["importance_mean"], y=imp["feature"], orientation="h",
        marker_color="#0f766e", hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig_imp.update_layout(
        title="Top features by permutation importance (macro-F1)",
        xaxis_title="importance", template="plotly_white", height=460,
        margin=dict(l=10, r=20, t=50, b=40),
    )

    # --------------------------------------------------- hazard seasonality map
    risk_path = cfg.paths.data_processed / "risk_archive.csv.gz"
    season_note = ""
    if risk_path.exists():
        risk = pd.read_csv(risk_path)
        risk["date"] = pd.to_datetime(risk["date"])
        risk["month"] = risk["date"].dt.month
        piv = risk.pivot_table(index="region", columns="month", values="risk_score", aggfunc="mean")
        fig_season = go.Figure(go.Heatmap(
            z=piv.values, x=[f"M{int(m)}" for m in piv.columns], y=list(piv.index),
            colorscale="YlOrRd", colorbar=dict(title="mean risk"),
            hovertemplate="region=%{y} month=%{x}<br>risk=%{z:.1f}<extra></extra>",
        ))
        fig_season.update_layout(
            title="Mean disease-pressure index by region and month (2015-2025 archive)",
            template="plotly_white", height=520, margin=dict(l=120, r=20, t=50, b=40),
        )
        season_html = _fig_html(fig_season, "fig-season")
    else:
        season_html = '<p class="muted">Archive risk index not built yet.</p>'
        season_note = "missing risk_archive.csv.gz"

    # ------------------------------------------------------------- alert tables
    forecast_path = cfg.paths.artifacts / "forecast_alerts.csv"
    archive_path = cfg.paths.artifacts / "archive_alerts.csv"
    forecast = pd.read_csv(forecast_path) if forecast_path.exists() else pd.DataFrame()
    archive = pd.read_csv(archive_path) if archive_path.exists() else pd.DataFrame()

    if not forecast.empty:
        forecast = forecast.sort_values("risk_score", ascending=False)
        fcols = ["date", "region", "country", "crop", "disease_label", "risk_score", "alert_level"]
        fcols = [c for c in fcols if c in forecast.columns]
        forecast_table = _table(forecast, fcols, limit=40)
        forecast_note = (
            f"{len(forecast)} alerts above threshold from the live Open-Meteo "
            f"{cfg.risk.forecast_horizon_days}-day forecast across "
            f"{forecast['region'].nunique()} agro-regions."
        )
    else:
        forecast_table = '<p class="muted">No forecast alerts generated.</p>'
        forecast_note = "no live forecast alerts"

    if not archive.empty:
        archive = archive.sort_values("risk_score", ascending=False)
        acols = ["date", "region", "crop", "disease_label", "risk_score", "alert_level"]
        acols = [c for c in acols if c in archive.columns]
        archive_table = _table(archive, acols, limit=20)
    else:
        archive_table = '<p class="muted">No archive alerts.</p>'

    # ------------------------------------------------------------- leaderboard
    lb = pd.DataFrame(vision["leaderboard"])
    lb_cols = ["name", "family", "val_macro_f1", "val_accuracy", "val_log_loss", "val_ece", "fit_seconds"]
    lb_cols = [c for c in lb_cols if c in lb.columns]
    leaderboard_table = _table(lb, lb_cols, limit=20)

    per_class = pd.DataFrame([
        {"class": k, "f1": v["f1"], "support": v["support"]}
        for k, v in vision["per_class"].items()
    ]).sort_values("f1")
    per_class_table = _table(per_class, ["class", "f1", "support"], limit=40)

    baseline = vision["baselines"]
    baseline_rows = pd.DataFrame([
        {"model": "majority class", "metric": "accuracy",
         "value": baseline["majority_class_baseline_accuracy"]},
        {"model": "uniform probability", "metric": "macro F1",
         "value": baseline["uniform_probability_macro_f1"]},
        {"model": vision["best_model"], "metric": "accuracy",
         "value": baseline["selected_model_accuracy"]},
        {"model": vision["best_model"], "metric": "macro F1",
         "value": baseline["selected_model_macro_f1"]},
    ])
    baseline_table = _table(baseline_rows, ["model", "metric", "value"], limit=10)

    generated = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    body = f"""
<header class="hero">
  <div class="hero-inner">
    <h1>Agri Outbreak Radar</h1>
    <p class="tagline">Leaf-disease triage from PlantVillage imagery, and climate-driven
       scouting priority for 14 agro-regions — every number below was produced by the
       pipeline in this repository.</p>
    <p class="meta">Generated {generated} · model <code>{vision['best_model']}</code> ·
       {vision['temperature']:.2f} temperature scaling ·
       {hazard['n_regions']} regions · {len(y_test):,} test images</p>
  </div>
</header>

<section class="kpis">{kpis}</section>

<section class="card">
  <h2>1 · Triage model</h2>
  <div class="grid-2">
    {_fig_html(fig_crop, "fig-crop")}
    {_fig_html(fig_cal, "fig-cal")}
  </div>
  <h3>Model selection — validation macro-F1</h3>
  {leaderboard_table}
  <h3>Performance against trivial baselines</h3>
  {baseline_table}
  <p class="note">Lift is measured against a majority-class classifier and a uniform-probability
     predictor on the same test split. The leakage-audited column re-scores the test set with
     near-duplicate images removed so the headline number cannot be inflated.</p>
</section>

<section class="card">
  <h2>2 · Explainability</h2>
  {_fig_html(fig_imp, "fig-imp")}
  <p class="note">Permutation importance on the held-out validation split, measured as
     macro-F1 degradation when a feature is shuffled.</p>
</section>

<section class="card">
  <h2>3 · Climate hazard layer</h2>
  {season_html}
  <h3>Live 14-day forecast alerts</h3>
  <p class="note">{forecast_note}</p>
  {forecast_table}
  <h3>Highest archive alerts (2015-2025)</h3>
  {archive_table}
  <p class="note">The hazard index is an agronomic prior evaluated on real Open-Meteo weather.
     It is <strong>not</strong> validated against observed outbreak incidence — no field-incidence
     dataset exists in this build. Treat it as scouting priority, not as a loss forecast.</p>
</section>

<section class="card">
  <h2>4 · Per-class detail</h2>
  {_fig_html(fig_cm, "fig-cm")}
  {per_class_table}
</section>

<footer>
  <p>Agri Outbreak Radar · vision module trained on PlantVillage (Hugging Face mirror
     <code>GVJahnavi/PlantVillage_dataset</code>) · weather from Open-Meteo ·
     source repository: <code>agri-disease-radar/</code></p>
</footer>
"""

    css = """
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f8fafc;--card:#fff;--accent:#0f766e}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
 font-size:15px;line-height:1.55}
.hero{background:linear-gradient(135deg,#0f172a,#0f766e);color:#fff;padding:38px 24px}
.hero-inner{max-width:1180px;margin:0 auto}
.hero h1{margin:0 0 6px;font-size:30px;letter-spacing:-.4px}
.tagline{margin:0 0 10px;opacity:.9;max-width:820px}
.meta{opacity:.75;font-size:13px;margin:0}
code{background:rgba(255,255,255,.15);padding:1px 5px;border-radius:4px;font-size:12px}
.kpis{max-width:1180px;margin:-22px auto 26px;padding:0 24px;display:grid;
 grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;
 box-shadow:0 1px 3px rgba(15,23,42,.06)}
.kpi-label{font-size:11.5px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.kpi-value{font-size:26px;font-weight:680;margin:5px 0 2px;letter-spacing:-.6px}
.kpi-sub{font-size:12px;color:var(--muted)}
.card{max-width:1180px;margin:0 auto 26px;padding:24px;background:var(--card);
 border:1px solid var(--line);border-radius:14px;box-shadow:0 1px 3px rgba(15,23,42,.05)}
.card h2{margin:0 0 6px;font-size:20px;letter-spacing:-.3px}
.card h3{margin:26px 0 8px;font-size:15px;color:#334155}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:900px){.grid-2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 4px}
th{text-align:left;padding:7px 10px;border-bottom:2px solid var(--line);font-size:11.5px;
 text-transform:uppercase;letter-spacing:.4px;color:var(--muted)}
td{padding:6px 10px;border-bottom:1px solid #f1f5f9}
tbody tr:hover{background:#f8fafc}
.note{font-size:12.5px;color:var(--muted);margin:8px 0 0}
.muted{color:var(--muted)}
footer{max-width:1180px;margin:0 auto;padding:0 24px 40px;color:var(--muted);font-size:12.5px}
footer code{background:#e2e8f0;color:#0f172a}
"""

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agri Outbreak Radar — Dashboard</title>
<style>{css}</style></head>
<body>{body}
<script>{_plotly_js()}</script>
</body></html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    log.info("Dashboard written: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the HTML dashboard")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(logfile=cfg.paths.logs / "dashboard.log")
    out = Path(args.out) if args.out else (cfg.paths.reports / "dashboard.html")
    build(cfg, out)


if __name__ == "__main__":
    main()
