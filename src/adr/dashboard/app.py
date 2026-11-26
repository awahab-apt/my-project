"""Streamlit dashboard — the live counterpart to the static HTML report.

Run with:  streamlit run src/adr/dashboard/app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adr.config import load_config  # noqa: E402
from adr.data.classes import CROP_OF, CLASS_NAMES, PRETTY_NAMES  # noqa: E402
from adr.data.store import Store  # noqa: E402
from adr.features.image_features import ImageFeatureExtractor  # noqa: E402
from adr.models.registry import load_model  # noqa: E402
from adr.utils import read_json  # noqa: E402

st.set_page_config(page_title="Agri Outbreak Radar", page_icon="🌾", layout="wide")

cfg = load_config()


@st.cache_resource
def load_bundle():
    path = Path(cfg.paths.models) / "vision_model.joblib"
    if not path.exists():
        return None
    model, card, _ = load_model(path)
    extractor = ImageFeatureExtractor(**model["feature_params"])
    return {"model": model["model"], "scaler": model["scaler"], "card": card, "extractor": extractor}


@st.cache_resource
def load_store():
    if not cfg.paths.db_path.exists():
        return None
    return Store(cfg.paths.db_path)


bundle = load_bundle()
store = load_store()

st.title("🌾 Agri Outbreak Radar")
st.caption("Leaf-disease triage on PlantVillage imagery · climate-driven scouting priority "
           "from Open-Meteo")

if bundle is None:
    st.error("Vision model not trained yet. Run `make pipeline` first.")
    st.stop()

metrics_path = Path(cfg.paths.artifacts) / "vision_metrics.json"
vision = read_json(metrics_path) if metrics_path.exists() else {}
test = vision.get("test", {})

cols = st.columns(6)
cols[0].metric("38-class accuracy", f"{test.get('accuracy_38class', 0):.1%}")
cols[1].metric("Macro F1", f"{test.get('macro_f1_38class', 0):.3f}")
cols[2].metric("Crop accuracy", f"{test.get('accuracy_14crop', 0):.1%}")
cols[3].metric("Disease AUC", f"{test.get('auc_diseased_binary', 0):.3f}")
cols[4].metric("Calibration ECE", f"{test.get('expected_calibration_error', 0):.3f}")
cols[5].metric("Model", vision.get("best_model", "—"))

tabs = st.tabs(["🔍 Triage a leaf", "🚨 Scouting alerts", "📈 Model performance", "🗂 Model card"])

# --------------------------------------------------------------------- triage
with tabs[0]:
    st.markdown(
        "Upload a leaf photograph. The model returns the crop, the most likely disease and a "
        "**calibrated** confidence, so an uncertain answer reads as uncertain."
    )
    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded is not None:
        raw = uploaded.getvalue()
        from PIL import Image

        image = Image.open(io.BytesIO(raw)).convert("RGB")
        st.image(image, caption=uploaded.name, width=280)

        feats = bundle["extractor"].transform_one(raw)[None, :]
        probs = bundle["scaler"].transform(bundle["model"].predict_proba(feats))
        order = np.argsort(probs[0])[::-1]

        top_cls = CLASS_NAMES[order[0]]
        st.success(
            f"**{PRETTY_NAMES.get(top_cls, top_cls)}** — {probs[0][order[0]]:.1%} confidence"
        )
        st.caption(
            f"Crop: **{CROP_OF[top_cls]}** · Diseased probability: "
            f"**{probs[0][[i for i, c in enumerate(CLASS_NAMES) if not c.endswith('___healthy')]].sum():.1%}**"
        )
        st.dataframe(pd.DataFrame([
            {"class": PRETTY_NAMES.get(CLASS_NAMES[i], CLASS_NAMES[i]),
             "crop": CROP_OF[CLASS_NAMES[i]],
             "probability": float(probs[0][i])}
            for i in order[:8]
        ]), use_container_width=True, hide_index=True)

        try:
            import shap

            explainer = shap.TreeExplainer(bundle["model"])
            sv = explainer.shap_values(feats)
            if isinstance(sv, list):
                contrib = np.stack([np.abs(v[0]) for v in sv], axis=-1).mean(axis=1)[0]
            elif np.ndim(sv) == 3:
                contrib = np.abs(sv[0]).mean(axis=1)
            else:
                contrib = np.abs(np.asarray(sv)[0])
            names = bundle["extractor"].feature_names_
            idx = np.argsort(-contrib)[:10]
            st.markdown("**What drove this prediction** (mean |SHAP contribution|)")
            st.bar_chart(pd.DataFrame({
                "feature": [names[i] for i in idx],
                "contribution": [float(contrib[i]) for i in idx],
            }).set_index("feature"))
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Explanation unavailable: {exc}")

# --------------------------------------------------------------------- alerts
with tabs[1]:
    if store is None:
        st.warning("Hazard database not built yet. Run `make train-hazard`.")
    else:
        source = st.radio("Source", ["forecast", "archive"], horizontal=True)
        regions = [r["region"] for r in store.query("SELECT DISTINCT region FROM alerts").to_dict("records")]
        region = st.selectbox("Region", ["(all)"] + sorted(regions))
        crops = [r["crop"] for r in store.query("SELECT DISTINCT crop FROM alerts").to_dict("records")]
        crop = st.selectbox("Crop", ["(all)"] + sorted(crops))
        alerts = store.alerts(
            region=None if region == "(all)" else region,
            crop=None if crop == "(all)" else crop,
            limit=300,
            source=source,
        )
        st.markdown(f"**{len(alerts)} alerts** above the {cfg.risk.risk_threshold:.0f} threshold.")
        if not alerts.empty:
            st.dataframe(
                alerts[["date", "region", "country", "crop", "disease", "risk_score", "alert_level"]],
                use_container_width=True, hide_index=True,
            )
            top = alerts.head(1).iloc[0]
            st.info(
                f"Highest priority: **{top['crop']} — {top['disease']}** in **{top['region']}** "
                f"at risk **{top['risk_score']:.1f}/100** ({top['alert_level']})."
            )
            import plotly.express as px

            fig = px.bar(
                alerts.head(25), x="risk_score", y="disease", color="crop", orientation="h",
                title="Top scouting priorities", labels={"risk_score": "risk index (0-100)"},
            )
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- performance
with tabs[2]:
    if not vision:
        st.info("Metrics not available yet.")
    else:
        lb = pd.DataFrame(vision["leaderboard"])
        st.markdown("**Model selection — validation macro-F1**")
        st.dataframe(lb, use_container_width=True, hide_index=True)

        pc = pd.DataFrame([
            {"class": k, "f1": v["f1"], "support": v["support"]}
            for k, v in vision["per_class"].items()
        ]).sort_values("f1", ascending=False)
        st.markdown("**Per-class F1**")
        st.bar_chart(pc.set_index("class")["f1"])

        base = vision["baselines"]
        st.markdown("**Against trivial baselines**")
        st.json(base)

# ------------------------------------------------------------------ model card
with tabs[3]:
    card = bundle["card"]
    st.markdown(f"### {card.get('model_id', 'model card')}")
    st.markdown(f"**Task** — {card.get('task', '')}")
    st.markdown(f"**Training data** — {card.get('training_data', '')}")
    st.markdown(f"**Intended use** — {card.get('intended_use', '')}")
    st.markdown("**Limitations**")
    for lim in card.get("limitations", []):
        st.markdown(f"- {lim}")
    st.markdown("**Ethical considerations**")
    for e in card.get("ethical_considerations", []):
        st.markdown(f"- {e}")
    with st.expander("Data fingerprint and raw metrics"):
        st.json(card.get("data_fingerprint", {}))
        st.json(card.get("metrics", {}))
