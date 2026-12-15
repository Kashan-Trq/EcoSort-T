"""EcoSort AI — upgraded research-demo interface.

The interface preserves the existing six-class EfficientNetB0 inference pipeline.
It reports visual screening estimates only; it does not chemically identify polymers.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "ecosort_resin_classifier.keras"
CLASSES_PATH = ARTIFACTS_DIR / "class_names.json"
THRESHOLD_PATH = ARTIFACTS_DIR / "decision_threshold.json"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

POLYMERS = {
    "PET": {
        "full_name": "Polyethylene terephthalate",
        "code": "1",
        "description": "Commonly used in beverage bottles and food packaging.",
        "guidance": "Clean PET may be suitable for mechanical recycling where a local facility accepts it.",
    },
    "HDPE": {
        "full_name": "High-density polyethylene",
        "code": "2",
        "description": "Often used in detergent, shampoo and household chemical containers.",
        "guidance": "Clean HDPE may be suitable for mechanical recycling where accepted by the local collection stream.",
    },
    "PVC": {
        "full_name": "Polyvinyl chloride",
        "code": "3",
        "description": "Used in some pipes, cables, profiles and packaging.",
        "guidance": "Keep separate for specialist review. Do not infer thermal-treatment suitability from an image.",
    },
    "LDPE": {
        "full_name": "Low-density polyethylene",
        "code": "4",
        "description": "Commonly used in flexible films, bags and some squeezable packaging.",
        "guidance": "Check whether a dedicated clean-film recycling stream exists locally. Multilayer items need separate review.",
    },
    "PP": {
        "full_name": "Polypropylene",
        "code": "5",
        "description": "Used in food tubs, caps, closures and many rigid household items.",
        "guidance": "Clean PP may be suitable for mechanical recycling if local facilities accept it.",
    },
    "PS": {
        "full_name": "Polystyrene",
        "code": "6",
        "description": "Used in some rigid packaging, trays and expanded foam products.",
        "guidance": "Check for a suitable specialist recycling route; form and contamination affect handling.",
    },
}

RESIN_OPTIONS = ["Not visible / uncertain"] + [
    f'{item["code"]} — {name}' for name, item in POLYMERS.items()
] + ["7 — Other / multilayer"]

st.set_page_config(
    page_title="EcoSort AI | Plastic Material Screening",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------ Styling ----------------------------------- #

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #173b35;
        --ink-2: #31554d;
        --green: #147a60;
        --green-dark: #0d604b;
        --mint: #e7f3ec;
        --mint-2: #f2f8f4;
        --paper: #f6f8f5;
        --white: #ffffff;
        --muted: #687a73;
        --line: #dce7df;
        --amber: #a66a18;
        --amber-bg: #fff6e7;
    }

    html, body, [class*="css"], [data-testid="stApp"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }

    [data-testid="stAppViewContainer"] {
        background:
          radial-gradient(circle at 92% 3%, rgba(208,232,216,.48), transparent 24rem),
          var(--paper);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1220px;
        /* Keep the custom EcoSort navbar below Streamlit's fixed toolbar. */
        padding: 4.5rem 2rem 3rem !important;
    }

    /* Streamlit's top toolbar is fixed; reserve space so it cannot cover
       the first row of the custom application header. */
    .block-container {
        padding-top: 4.5rem !important;
    }

    header[data-testid="stHeader"] {
        z-index: 1000;
    }

    [data-testid="stToolbar"] {
        z-index: 1001;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -.045em !important;
    }

    p, li, label, span, div {
        text-rendering: optimizeLegibility;
    }

    .block-container { padding-top: 1.5rem; }

    .es-nav {
        display:flex; align-items:center; justify-content:space-between;
        gap:1rem; padding:.2rem 0 1.15rem;
        border-bottom:1px solid var(--line);
    }
    .es-brand {display:flex; align-items:center; gap:.7rem;}
    .es-mark {
        width:42px; height:42px; border-radius:14px;
        display:flex; align-items:center; justify-content:center;
        background:var(--green); color:#fff; font-size:23px;
        box-shadow:0 8px 20px rgba(20,122,96,.16);
    }
    .es-brand-name {
        font:800 22px 'Manrope',sans-serif; letter-spacing:-.06em;
        color:var(--ink);
    }
    .es-brand-name span {color:var(--green);}
    .es-nav-right {
        color:var(--muted); font-size:12px; font-weight:700;
        letter-spacing:.08em; text-transform:uppercase;
    }

    .es-hero {
        padding:2.4rem 0 1.5rem;
        display:grid; grid-template-columns:minmax(0,1.5fr) minmax(230px,.7fr);
        gap:2rem; align-items:center;
    }
    .es-eyebrow {
        color:var(--green); font-size:11px; font-weight:800;
        letter-spacing:.15em; text-transform:uppercase; margin-bottom:.8rem;
    }
    .es-title {
        font:800 clamp(2.3rem,5vw,4.15rem)/1.04 'Manrope',sans-serif;
        letter-spacing:-.075em; color:var(--ink); margin:0 0 1rem;
    }
    .es-subtitle {
        color:var(--muted); font-size:1rem; line-height:1.75;
        max-width:720px;
    }
    .es-hero-card {
        border:1px solid #d7e6dc; border-radius:22px; padding:1.25rem;
        background:linear-gradient(145deg,#ffffff 0%,#edf6ef 100%);
        box-shadow:0 14px 35px rgba(27,68,50,.06);
    }
    .es-hero-card-label {
        font-size:10px; font-weight:800; color:var(--green);
        text-transform:uppercase; letter-spacing:.13em;
    }
    .es-hero-card-value {
        font:800 2.1rem 'Manrope',sans-serif; color:var(--ink);
        letter-spacing:-.06em; margin:.25rem 0;
    }
    .es-hero-card-copy {font-size:12px; line-height:1.6; color:var(--muted);}

    .es-section-label {
        color:var(--green); font-size:10px; font-weight:800;
        letter-spacing:.14em; text-transform:uppercase; margin-bottom:.35rem;
    }
    .es-section-title {
        font:800 1.45rem 'Manrope',sans-serif; letter-spacing:-.05em;
        color:var(--ink); margin:0 0 .4rem;
    }
    .es-section-copy {
        color:var(--muted); font-size:13px; line-height:1.65;
        margin-bottom:1rem;
    }
    .es-card {
        background:var(--white); border:1px solid var(--line);
        border-radius:18px; padding:1.15rem 1.25rem;
        box-shadow:0 8px 24px rgba(30,67,50,.035);
        margin-bottom:.8rem;
    }
    .es-card-kicker {
        color:var(--green); font-size:10px; font-weight:800;
        text-transform:uppercase; letter-spacing:.12em;
    }
    .es-card-title {
        color:var(--ink); font:800 16px 'Manrope',sans-serif;
        letter-spacing:-.035em; margin:.35rem 0 .4rem;
    }
    .es-card-copy {color:var(--muted); font-size:12px; line-height:1.65;}
    .es-step {
        display:inline-flex; width:26px; height:26px; align-items:center;
        justify-content:center; border-radius:9px; background:var(--mint);
        color:var(--green); font-weight:800; font-size:12px; margin-right:.45rem;
    }
    .es-stat {
        background:#fff; border:1px solid var(--line); border-radius:16px;
        padding:1rem 1.1rem; min-height:100px;
    }
    .es-stat-label {
        color:var(--muted); font-size:10px; font-weight:800;
        letter-spacing:.1em; text-transform:uppercase;
    }
    .es-stat-value {
        font:800 1.8rem 'Manrope',sans-serif; letter-spacing:-.06em;
        color:var(--ink); margin:.25rem 0;
    }
    .es-stat-note {font-size:11px; color:var(--muted);}
    .es-result {
        background:#fff; border:1px solid var(--line); border-radius:20px;
        padding:1.4rem; box-shadow:0 12px 30px rgba(30,67,50,.05);
    }
    .es-result-code {
        font:800 3rem 'Manrope',sans-serif; color:var(--green);
        letter-spacing:-.08em; line-height:1;
    }
    .es-result-name {font:700 1.05rem 'Manrope',sans-serif; color:var(--ink);}
    .es-pill {
        display:inline-block; border-radius:100px; padding:.42rem .72rem;
        font-size:10px; font-weight:800; letter-spacing:.04em;
    }
    .es-pill-ok {background:#e8f5ed; color:#176d4e; border:1px solid #cde7d6;}
    .es-pill-warn {background:var(--amber-bg); color:var(--amber); border:1px solid #f0dfbd;}
    .es-footnote {
        color:var(--muted); font-size:11px; line-height:1.6;
        border-top:1px solid var(--line); padding-top:1rem; margin-top:2rem;
    }
    .es-callout {
        border-left:3px solid var(--green); background:#edf5ef;
        border-radius:0 12px 12px 0; padding:.85rem 1rem;
        color:#466258; font-size:12px; line-height:1.65;
    }

    div[data-testid="stButton"] button[kind="primary"] {
        background:var(--green); border:1px solid var(--green);
        color:white; border-radius:12px; font-weight:800;
        min-height:2.9rem; transition:all .18s ease;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background:var(--green-dark); border-color:var(--green-dark);
        box-shadow:0 8px 18px rgba(20,122,96,.15);
    }
    div[data-testid="stButton"] button {
        border-radius:11px; font-weight:700;
    }
    div[data-testid="stFileUploader"] section {
        background:#fbfdfb; border:1px dashed #a9c9b5;
        border-radius:14px;
    }
    div[data-testid="stTabs"] button {
        font-weight:800; color:var(--muted);
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color:var(--green);
    }
    div[data-testid="stProgressBar"] > div > div {
        background:var(--green);
    }
    [data-testid="stMetric"] {
        background:#fff; border:1px solid var(--line);
        border-radius:15px; padding:.9rem 1rem;
    }
    [data-testid="stMetricLabel"] {color:var(--muted);}
    [data-testid="stMetricValue"] {color:var(--ink); font-family:'Manrope',sans-serif;}
    .stAlert {border-radius:12px;}

    @media (max-width: 850px) {
        [data-testid="stMainBlockContainer"] {padding:4.25rem 1rem 2rem !important;}
        .block-container {padding-top:4.25rem !important;}
        .es-hero {grid-template-columns:1fr; gap:1rem; padding:1.7rem 0 1rem;}
        .es-hero-card {max-width:100%;}
        .es-nav-right {font-size:9px;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------- Model and helpers ---------------------------- #

@st.cache_resource(show_spinner="Loading the EcoSort model…")
def load_model_bundle():
    import tensorflow as tf

    if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
        raise FileNotFoundError(
            "The trained model or class_names.json is missing from the artifacts folder."
        )

    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if (
        not isinstance(class_names, list)
        or len(class_names) < 2
        or any(name not in POLYMERS for name in class_names)
    ):
        raise ValueError("class_names.json does not contain a valid six-class label list.")

    threshold_data = {}
    if THRESHOLD_PATH.is_file():
        threshold_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))

    threshold = float(threshold_data.get("threshold", 0.625))
    margin_threshold = float(threshold_data.get("margin", 0.10))

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model, class_names, threshold, margin_threshold


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_uploaded_image(raw: bytes) -> Image.Image:
    if len(raw) > 15 * 1024 * 1024:
        raise ValueError("Each image must be smaller than 15 MB.")
    with Image.open(io.BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if image.width * image.height > 40_000_000:
        raise ValueError("This image has too many pixels. Please upload a smaller image.")
    return image


def make_batch(images: list[Image.Image]) -> np.ndarray:
    """Keep preprocessing aligned with the existing 224×224 RGB inference pipeline."""
    import tensorflow as tf

    resized = [
        tf.image.resize(np.asarray(image, dtype=np.float32), (224, 224))
        for image in images
    ]
    return tf.stack(resized).numpy()


def image_fingerprint(payloads: list[bytes]) -> str:
    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def get_model_result(images: list[Image.Image]) -> dict[str, Any]:
    model, class_names, threshold, margin_threshold = load_model_bundle()
    batch = make_batch(images)
    predictions = np.asarray(model.predict(batch, verbose=0), dtype=np.float64)

    if predictions.shape != (len(images), len(class_names)):
        raise RuntimeError(
            "The model output shape does not match the class_names.json file."
        )
    if not np.isfinite(predictions).all():
        raise RuntimeError("The model returned invalid numeric predictions.")

    mean_scores = predictions.mean(axis=0)
    ranking = np.argsort(mean_scores)[::-1]
    best_index = int(ranking[0])
    second_index = int(ranking[1])
    best_score = float(mean_scores[best_index])
    margin = float(mean_scores[best_index] - mean_scores[second_index])

    return {
        "prediction": class_names[best_index],
        "score": best_score,
        "margin": margin,
        "scores": {
            class_names[index]: float(mean_scores[index])
            for index in range(len(class_names))
        },
        "accepted": best_score >= threshold and margin >= margin_threshold,
        "threshold": threshold,
        "margin_threshold": margin_threshold,
        "views": len(images),
    }


def section_heading(label: str, title: str, copy: str = "") -> None:
    st.markdown(
        f'<div class="es-section-label">{escape(label)}</div>'
        f'<div class="es-section-title">{escape(title)}</div>'
        f'<div class="es-section-copy">{escape(copy)}</div>',
        unsafe_allow_html=True,
    )


def info_card(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f'<div class="es-card"><div class="es-card-kicker">{escape(kicker)}</div>'
        f'<div class="es-card-title">{escape(title)}</div>'
        f'<div class="es-card-copy">{escape(copy)}</div></div>',
        unsafe_allow_html=True,
    )


# ------------------------------- Header ----------------------------------- #

st.markdown(
    """
    <div class="es-nav">
      <div class="es-brand">
        <div class="es-mark">♻</div>
        <div class="es-brand-name">EcoSort <span>AI</span></div>
      </div>
      <div class="es-nav-right">Independent research prototype&nbsp; · &nbsp;Plastic screening</div>
    </div>
    <div class="es-hero">
      <div>
        <div class="es-eyebrow">Computer vision · Circular materials</div>
        <div class="es-title">A clearer view of<br>plastic waste.</div>
        <div class="es-subtitle">
          EcoSort uses image-based machine learning to estimate the likely resin
          category of a plastic item. Upload a photograph, review the model output,
          and keep uncertainty visible before making a sorting decision.
        </div>
      </div>
      <div class="es-hero-card">
        <div class="es-hero-card-label">What this prototype does</div>
        <div class="es-hero-card-value">6 classes</div>
        <div class="es-hero-card-copy">
          Visual screening for PET, HDPE, PVC, LDPE, PP and PS.
          An image prediction is an estimate, not laboratory confirmation.
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

metadata = load_metadata()
metric_data = metadata.get("test_metrics", {}) if isinstance(metadata, dict) else {}
accuracy = metric_data.get("accuracy", 0.8667)
macro_f1 = metric_data.get("macro_f1", 0.8794)
test_count = metric_data.get("test_images", 30)

stat1, stat2, stat3, stat4 = st.columns(4)
with stat1:
    st.markdown(
        '<div class="es-stat"><div class="es-stat-label">Model classes</div>'
        '<div class="es-stat-value">06</div><div class="es-stat-note">Polymer resin categories</div></div>',
        unsafe_allow_html=True,
    )
with stat2:
    st.markdown(
        f'<div class="es-stat"><div class="es-stat-label">Held-out accuracy</div>'
        f'<div class="es-stat-value">{float(accuracy):.1%}</div>'
        f'<div class="es-stat-note">Exploratory image-level test</div></div>',
        unsafe_allow_html=True,
    )
with stat3:
    st.markdown(
        f'<div class="es-stat"><div class="es-stat-label">Macro F1</div>'
        f'<div class="es-stat-value">{float(macro_f1):.3f}</div>'
        f'<div class="es-stat-note">Reported benchmark result</div></div>',
        unsafe_allow_html=True,
    )
with stat4:
    st.markdown(
        f'<div class="es-stat"><div class="es-stat-label">Test images</div>'
        f'<div class="es-stat-value">{int(test_count)}</div>'
        f'<div class="es-stat-note">Small held-out image set</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)

screen_tab, research_tab, model_tab = st.tabs(
    ["  Identify material  ", "  Research overview  ", "  Model & limitations  "]
)

# ---------------------------- Identification ----------------------------- #

with screen_tab:
    section_heading(
        "01 / Image screening",
        "Analyze a plastic item",
        "Upload one to three photographs of the same item, or take a picture with your device camera. "
        "Use clear lighting and include the full item where possible.",
    )

    input_col, evidence_col = st.columns([1.12, 0.88], gap="large")

    with input_col:
        info_card(
            "Step 1 · Capture",
            "Add your photographs",
            "Choose up to three views of one physical item. Multiple views are averaged by the existing model pipeline.",
        )
        input_mode = st.radio(
            "Choose image source",
            ["Upload images", "Use camera"],
            horizontal=True,
            label_visibility="collapsed",
            key="ecosort_input_mode",
        )

        uploaded_items = []
        if input_mode == "Upload images":
            uploaded_items = st.file_uploader(
                "Drop images here or browse files",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="ecosort_upload",
                help="Maximum three images; 15 MB per image.",
            ) or []
            if len(uploaded_items) > 3:
                st.warning("Only the first three images will be used.")
            uploaded_items = uploaded_items[:3]
        else:
            camera_image = st.camera_input(
                "Take a photograph",
                key="ecosort_camera",
            )
            if camera_image is not None:
                uploaded_items = [camera_image]

        image_bytes = [item.getvalue() for item in uploaded_items]
        image_objects: list[Image.Image] = []
        image_error = None

        for index, raw in enumerate(image_bytes):
            try:
                image_objects.append(read_uploaded_image(raw))
            except Exception as exc:
                image_error = f"Image {index + 1}: {exc}"
                image_objects = []
                break

        if image_error:
            st.error(image_error)

        if image_objects:
            st.markdown("**Image preview**")
            preview_cols = st.columns(min(len(image_objects), 3))
            for index, picture in enumerate(image_objects):
                with preview_cols[index]:
                    st.image(
                        picture,
                        caption=f"View {index + 1}",
                        use_container_width=True,
                    )

    with evidence_col:
        info_card(
            "Step 2 · Optional evidence",
            "Visible resin identification code",
            "If a printed resin code is clearly visible, select it. This is user-reported information and is not automatically read or verified by the model.",
        )
        resin_code = st.selectbox(
            "Select the code shown on the item",
            RESIN_OPTIONS,
            index=0,
            key="ecosort_resin_code",
        )
        st.markdown(
            '<div class="es-callout">A printed resin code and an image-based prediction '
            'are separate evidence sources. If they disagree, the result is flagged for manual review.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        info_card(
            "Step 3 · Review",
            "Interpret the output carefully",
            "Low scores, a small gap between the top two classes, or disagreement with a user-reported code trigger a manual-review warning.",
        )

    current_hash = image_fingerprint(image_bytes) if image_objects else None
    action_col, reset_col = st.columns([3, 1])
    with action_col:
        analyze_clicked = st.button(
            "Analyze item",
            type="primary",
            use_container_width=True,
            disabled=not bool(image_objects),
        )
    with reset_col:
        clear_clicked = st.button(
            "Clear result",
            use_container_width=True,
        )

    if clear_clicked:
        st.session_state.pop("ecosort_result", None)
        st.rerun()

    if analyze_clicked and current_hash:
        try:
            with st.spinner("Analyzing image evidence…"):
                result_data = get_model_result(image_objects)
            st.session_state["ecosort_result"] = {
                "fingerprint": current_hash,
                "result": result_data,
            }
        except FileNotFoundError as exc:
            st.error(
                f"{exc} Confirm that the `artifacts/` folder contains the trained "
                "model and class_names.json."
            )
        except Exception as exc:
            st.error(f"EcoSort could not complete the analysis: {exc}")

    saved = st.session_state.get("ecosort_result")
    if (
        saved
        and current_hash
        and saved.get("fingerprint") == current_hash
    ):
        result = saved["result"]
        predicted = result["prediction"]
        score = result["score"]

        code = (
            resin_code.split(" — ")[0]
            if resin_code != RESIN_OPTIONS[0]
            else None
        )
        code_to_class = {
            details["code"]: polymer for polymer, details in POLYMERS.items()
        }
        reported_class = code_to_class.get(code)
        code_disagreement = bool(reported_class and reported_class != predicted)
        code_is_other = code == "7"
        manual_review = (
            not result["accepted"] or code_disagreement or code_is_other
        )

        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        section_heading(
            "02 / Screening result",
            "Your analysis",
            "The result below is the model's visual estimate for the submitted image or views.",
        )

        result_col, distribution_col = st.columns([1, 1], gap="large")

        with result_col:
            status_class = "es-pill-warn" if manual_review else "es-pill-ok"
            status_text = (
                "Manual verification recommended"
                if manual_review
                else "Passed configured screening threshold"
            )
            polymer = POLYMERS[predicted]
            st.markdown(
                f"""
                <div class="es-result">
                  <div class="es-card-kicker">Most likely visual class</div>
                  <div style="display:flex;align-items:flex-end;gap:.7rem;margin:.7rem 0 .4rem">
                    <div class="es-result-code">{escape(predicted)}</div>
                    <div style="padding-bottom:.25rem">
                      <div class="es-result-name">{escape(polymer["full_name"])}</div>
                      <div class="es-card-copy">Resin identification code {escape(polymer["code"])}</div>
                    </div>
                  </div>
                  <span class="es-pill {status_class}">{escape(status_text)}</span>
                  <div style="border-top:1px solid #dce7df;margin:1.1rem 0 .8rem"></div>
                  <div class="es-stat-label">Top model score</div>
                  <div class="es-stat-value">{score:.1%}</div>
                  <div class="es-card-copy">
                    This score is not a calibrated probability of chemical polymer identity.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if code_disagreement:
                st.warning(
                    f"The selected printed code suggests {reported_class}, but "
                    f"the image model predicts {predicted}. Verify the item manually."
                )
            elif code_is_other:
                st.warning(
                    "You selected code 7 / Other. The six-class model does not "
                    "represent this category and must not override that information."
                )
            elif not result["accepted"]:
                st.warning(
                    "The prediction did not meet the configured score and "
                    "top-two separation thresholds."
                )
            elif reported_class:
                st.info(
                    f"User-reported printed code: {code} ({reported_class}). "
                    "The application has not independently verified the marking."
                )

        with distribution_col:
            st.markdown(
                '<div class="es-card"><div class="es-card-kicker">Model output</div>'
                '<div class="es-card-title">Class score distribution</div>'
                '<div class="es-card-copy">Scores are shown for all classes returned by the model.</div></div>',
                unsafe_allow_html=True,
            )
            for class_name, class_score in sorted(
                result["scores"].items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                st.markdown(
                    f"**{escape(class_name)}** <span style='color:#687a73'>· {class_score:.1%}</span>",
                    unsafe_allow_html=True,
                )
                st.progress(float(np.clip(class_score, 0.0, 1.0)))

        st.markdown("#### Preliminary handling note")
        if manual_review:
            st.info(
                "Manual review is recommended. Do not route this item to a "
                "recycling or thermal-treatment process solely on this prediction."
            )
        else:
            st.info(polymer["guidance"])
        st.caption(
            "Handling depends on confirmed material identity, cleanliness and local facility capability. "
            "EcoSort does not determine chemical composition or pyrolysis suitability."
        )

        report = {
            "system": "EcoSort AI",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "Research prototype; external field validation pending",
            "views_analyzed": result["views"],
            "visual_prediction": predicted,
            "model_score_not_calibrated_probability": score,
            "top_two_score_margin": result["margin"],
            "class_scores": result["scores"],
            "screening_threshold": result["threshold"],
            "minimum_margin_threshold": result["margin_threshold"],
            "passed_model_screening": result["accepted"],
            "user_reported_resin_code": code,
            "class_indicated_by_reported_code": reported_class,
            "code_model_disagreement": code_disagreement,
            "manual_review_recommended": manual_review,
            "limitation": (
                "A standard RGB photograph does not chemically verify polymer identity."
            ),
        }
        st.download_button(
            "Download screening report (JSON)",
            data=json.dumps(report, indent=2),
            file_name="ecosort_screening_report.json",
            mime="application/json",
        )

    elif saved and current_hash and saved.get("fingerprint") != current_hash:
        st.caption("The image selection has changed. Run the analysis again to update the result.")

# ---------------------------- Research overview --------------------------- #

with research_tab:
    section_heading(
        "03 / Project context",
        "The research behind EcoSort",
        "EcoSort explores how accessible computer vision can support preliminary plastic-waste screening, "
        "with explicit attention to uncertainty and the limits of image-only evidence.",
    )

    info_a, info_b = st.columns(2, gap="large")
    with info_a:
        info_card(
            "Research question",
            "Can RGB images support preliminary resin screening?",
            "The current prototype tests whether a transfer-learning image classifier can distinguish six common resin categories in photographs. Its output is intended as a screening estimate, not a final material determination.",
        )
    with info_b:
        info_card(
            "Current application",
            "A working image-screening interface",
            "The deployed application supports image upload, camera capture, multi-view score averaging, optional user-reported resin-code evidence, uncertainty flags and downloadable screening reports.",
        )

    st.markdown("#### Current model classes")
    class_cols = st.columns(3)
    for index, (name, item) in enumerate(POLYMERS.items()):
        with class_cols[index % 3]:
            info_card(
                f'Resin code {item["code"]}',
                f'{name} · {item["full_name"]}',
                item["description"],
            )

    st.markdown("#### Research status")
    st.markdown(
        """
        <div class="es-callout">
          The deployed classifier is a six-class polymer visual-screening model.
          EcoSort's wider physical waste-sorting work and sample collection should be
          described separately unless those records have been formally integrated,
          relabelled and evaluated in this model. The current model metadata records
          that local weak labels were not used in its training.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------- Model and limitations ------------------------- #

with model_tab:
    section_heading(
        "04 / Technical notes",
        "Model, evaluation and limitations",
        "The values below are taken from the model metadata stored with the current application.",
    )

    architecture = metadata.get(
        "architecture",
        "EfficientNetB0 ImageNet transfer learning",
    )
    model_name = metadata.get(
        "model_name",
        "EcoSort EfficientNetB0 resin visual screening model",
    )
    input_spec = metadata.get("input", "224x224 RGB")
    training_sources = metadata.get("training_sources", [])

    st.markdown(
        f"""
        <div class="es-card">
          <div class="es-card-kicker">Model configuration</div>
          <div class="es-card-title">{escape(str(model_name))}</div>
          <div class="es-card-copy">
            <b>Architecture:</b> {escape(str(architecture))}<br>
            <b>Input:</b> {escape(str(input_spec))}<br>
            <b>Selected stage:</b> {escape(str(metadata.get("selected_stage", "Not specified")))}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Reported evaluation")
    e1, e2, e3 = st.columns(3)
    e1.metric("Accuracy", f"{float(accuracy):.1%}")
    e2.metric("Macro F1", f"{float(macro_f1):.3f}")
    e3.metric("Test images", int(test_count))

    st.markdown(
        """
        **How to interpret these figures**

        The current metadata describes an image-level, source-provided test split.
        It contains only 30 test images, and public-source records do not provide
        physical-item identifiers for reliable cross-split deduplication. These
        metrics are exploratory and should not be presented as proof of real-world
        field accuracy.
        """
    )

    if training_sources:
        st.markdown("#### Recorded training sources")
        for source_name in training_sources:
            st.markdown(f"- {escape(str(source_name))}")

    st.markdown("#### Known limitations")
    limitations = [
        "RGB appearance cannot chemically verify polymer identity.",
        "Public-source labels have not been independently confirmed by laboratory analysis in this project.",
        "The image-level split cannot establish that physically identical or near-identical items are separated across sets.",
        "Lighting, background, dirt, labels, deformation and mixed materials can affect predictions.",
        "Softmax scores are not calibrated probabilities of chemical identity.",
        "A separate, physically verified local test set is needed before making field-performance claims.",
        "The application does not assess contamination, additives, multilayer structure or safe pyrolysis conditions.",
    ]
    for limitation in limitations:
        st.markdown(f"- {limitation}")

    st.markdown(
        """
        <div class="es-callout">
          <b>Responsible-use note:</b> EcoSort is a research demonstration.
          It is not a certified sorting instrument, laboratory test, recycling
          authorization or industrial process-control system.
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------- Footer ----------------------------------- #

st.markdown(
    """
    <div class="es-footnote">
      <b>EcoSort AI</b> · Independent student research prototype<br>
      Preliminary visual screening only. Confirm material identity and local
      processing requirements independently before acting on a prediction.
    </div>
    """,
    unsafe_allow_html=True,
)
