import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import tempfile
import time
from collections import Counter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from src.taxonomy import CATEGORY_MAP, UNIVERSAL_VOCABULARY
from src.vision_engine import (
    AsyncInferenceWorker,
    FullFrameVisionEngine,
    TelegramAlertSender,
    ThreadedCamera,
    enhance_low_light_bgr,
)

if not torch.cuda.is_available():
    cpu_cores = os.cpu_count() or 4
    torch.set_num_threads(max(2, min(cpu_cores, 8)))

USE_CUDA_HALF = torch.cuda.is_available()

st.set_page_config(
    page_title="VigilEdge Universal — Flagship Vision AI",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

    .stApp {
        background-color: #0F1115;
        color: #F4F5F7;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 1.0rem !important;
        max-width: 96% !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2rem;
    }

    .nav-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 18px;
        background-color: #161920;
        border: 1px solid #242934;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F4F5F7;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .brand-sub {
        font-size: 0.76rem;
        color: #8B93A7;
    }
    .scene-badge {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        color: #93C5FD;
        background: rgba(37, 99, 235, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.35);
        padding: 5px 11px;
        border-radius: 6px;
    }

    .narrator-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 9px 14px;
        background-color: #141821;
        border: 1px solid #263042;
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        margin-bottom: 10px;
        font-size: 0.82rem;
        color: #E2E8F0;
    }
    .arrival-tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #34D399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 3px 9px;
        border-radius: 5px;
        white-space: nowrap;
    }

    div[role="radiogroup"] {
        background-color: #161920;
        border: 1px solid #242934;
        border-radius: 9px;
        padding: 4px 8px;
    }

    .metrics-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-bottom: 10px;
    }
    .metric-box {
        background-color: #161920;
        border: 1px solid #242934;
        border-radius: 9px;
        padding: 9px 13px;
    }
    .metric-label {
        font-size: 0.71rem;
        color: #8B93A7;
        font-weight: 500;
    }
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.18rem;
        font-weight: 600;
        color: #F4F5F7;
        margin-top: 1px;
    }

    .camera-placeholder {
        height: 400px;
        background-color: #13161C;
        border: 1px dashed #2E3442;
        border-radius: 10px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        margin-bottom: 10px;
        padding: 24px;
    }
    .placeholder-heading {
        font-size: 0.98rem;
        font-weight: 600;
        color: #E2E6EE;
        margin-top: 12px;
    }
    .placeholder-desc {
        font-size: 0.82rem;
        color: #7D8597;
        max-width: 420px;
        margin-top: 4px;
        line-height: 1.45;
    }

    .feature-note {
        font-size: 0.74rem;
        color: #8B93A7;
        line-height: 1.38;
        margin-top: -5px;
        margin-bottom: 10px;
    }

    .cat-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 12px;
    }
    .cat-pill {
        font-size: 0.75rem;
        font-weight: 500;
        background-color: #1C2029;
        border: 1px solid #2C3240;
        color: #E2E6EE;
        padding: 4px 10px;
        border-radius: 6px;
    }
    .cat-pill span {
        font-family: 'IBM Plex Mono', monospace;
        color: #3B82F6;
        font-weight: 600;
        margin-left: 4px;
    }

    .obj-cards-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
        max-height: 530px;
        overflow-y: auto;
        padding-right: 2px;
    }
    .obj-card {
        background-color: #161920;
        border: 1px solid #242934;
        border-radius: 8px;
        overflow: hidden;
    }
    .obj-card img {
        width: 100%;
        height: 105px;
        object-fit: cover;
        display: block;
        border-bottom: 1px solid #242934;
    }
    .obj-card-body {
        padding: 7px 9px;
    }
    .obj-card-title {
        font-size: 0.84rem;
        font-weight: 600;
        color: #F4F5F7;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .obj-card-title span {
        color: #3B82F6;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
    }
    .obj-card-meta {
        font-size: 0.72rem;
        color: #8B93A7;
        margin-top: 2px;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid #242934;
    }

    div.stButton > button[kind="primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 8px !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #161920 !important;
        color: #E2E6EE !important;
        border: 1px solid #2A303D !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def feature_note(text: str):
    st.markdown(f'<div class="feature-note">{text}</div>', unsafe_allow_html=True)


def trigger_browser_voice_alert(speech_text: str, slot=None):
    """Plays an offline Web Audio chime + browser voice synthesis alert with zero external audio files."""
    safe_msg = json.dumps(speech_text)
    nonce = int(time.time() * 1000)
    html_payload = f"""
    <script>
    (function() {{
        try {{
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (AudioCtx) {{
                const ctx = new AudioCtx();
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sine';
                osc.frequency.setValueAtTime(880, ctx.currentTime);
                osc.frequency.exponentialRampToValueAtTime(1174.66, ctx.currentTime + 0.16);
                gain.gain.setValueAtTime(0.18, ctx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start();
                osc.stop(ctx.currentTime + 0.28);
            }}
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance({safe_msg});
                utter.rate = 1.05;
                utter.pitch = 1.0;
                window.speechSynthesis.speak(utter);
            }}
        }} catch (e) {{}}
    }})();
    // nonce: {nonce}
    </script>
    """
    if slot is not None:
        with slot:
            components.html(html_payload, height=0, width=0)
    else:
        components.html(html_payload, height=0, width=0)


@st.cache_resource(show_spinner="Loading Flagship AI Vision Engine...")
def load_vision_model(weights_key: str):
    if "world" in weights_key.lower():
        try:
            from ultralytics import YOLOWorld
            m = YOLOWorld(weights_key)
        except Exception:
            m = YOLO(weights_key)
        return m, True
    if weights_key.lower().endswith(".onnx"):
        return YOLO(weights_key, task="detect"), False
    return YOLO(weights_key), False


if "vision_engine" not in st.session_state:
    st.session_state.vision_engine = FullFrameVisionEngine(max_trail=20)
if "telegram_sender" not in st.session_state:
    st.session_state.telegram_sender = TelegramAlertSender(cooldown_sec=12.0)
if "last_voice_ts" not in st.session_state:
    st.session_state.last_voice_ts = 0.0
if "manual_boxes" not in st.session_state:
    st.session_state.manual_boxes = []

engine: FullFrameVisionEngine = st.session_state.vision_engine
tg_sender: TelegramAlertSender = st.session_state.telegram_sender


def render_metrics(obj_count: int, cat_count: int, fps_val: float, lat_ms: float) -> str:
    return f"""
    <div class="metrics-row">
        <div class="metric-box">
            <div class="metric-label">Objects in Frame</div>
            <div class="metric-value">{obj_count}</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Active Categories</div>
            <div class="metric-value">{cat_count}</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Live Display FPS</div>
            <div class="metric-value">{fps_val:.1f} FPS</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">AI Inference</div>
            <div class="metric-value">{lat_ms:.0f} ms</div>
        </div>
    </div>
    """


def encode_fast_jpeg(bgr_img: np.ndarray, quality: int = 72) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def run_tiled_small_object_scan(model, img_bgr: np.ndarray, imgsz_val: int, conf_thresh: float, class_ids):
    ih, iw = img_bgr.shape[:2]
    all_raw = []

    res_full = model.predict(
        img_bgr, imgsz=imgsz_val, conf=conf_thresh, iou=0.45, max_det=100, classes=class_ids, verbose=False
    )[0]
    if res_full.boxes is not None:
        for i in range(len(res_full.boxes)):
            x1, y1, x2, y2 = [int(v) for v in res_full.boxes.xyxy[i].tolist()]
            cid = int(res_full.boxes.cls[i].item())
            all_raw.append({
                "x1": max(0, x1), "y1": max(0, y1), "x2": min(iw - 1, x2), "y2": min(ih - 1, y2),
                "cls_id": cid, "cls_name": model.names.get(cid, str(cid)),
                "conf": float(res_full.boxes.conf[i].item()), "tid": -(i + 1),
            })

    mid_x, mid_y = iw // 2, ih // 2
    ov_x, ov_y = int(iw * 0.08), int(ih * 0.08)
    tiles = [
        (0, 0, min(iw, mid_x + ov_x), min(ih, mid_y + ov_y)),
        (max(0, mid_x - ov_x), 0, iw, min(ih, mid_y + ov_y)),
        (0, max(0, mid_y - ov_y), min(iw, mid_x + ov_x), ih),
        (max(0, mid_x - ov_x), max(0, mid_y - ov_y), iw, ih),
    ]
    idx_offset = 500
    for tx1, ty1, tx2, ty2 in tiles:
        crop = img_bgr[ty1:ty2, tx1:tx2]
        if crop.size == 0:
            continue
        res_t = model.predict(
            crop, imgsz=imgsz_val, conf=min(0.85, conf_thresh + 0.03), iou=0.45, max_det=50, classes=class_ids, verbose=False
        )[0]
        if res_t.boxes is not None:
            for j in range(len(res_t.boxes)):
                bx1, by1, bx2, by2 = [int(v) for v in res_t.boxes.xyxy[j].tolist()]
                gx1, gy1 = max(0, tx1 + bx1), max(0, ty1 + by1)
                gx2, gy2 = min(iw - 1, tx1 + bx2), min(ih - 1, ty1 + by2)
                if (gx2 - gx1) * (gy2 - gy1) > 0.45 * (iw * ih):
                    continue
                cid = int(res_t.boxes.cls[j].item())
                idx_offset += 1
                all_raw.append({
                    "x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2,
                    "cls_id": cid, "cls_name": model.names.get(cid, str(cid)),
                    "conf": float(res_t.boxes.conf[j].item()), "tid": -idx_offset,
                })

    return all_raw


nav_col, mode_col = st.columns([1.45, 1])
with nav_col:
    scene_header_slot = st.empty()


def render_navbar(scene_text: str = "Standby / Ready"):
    scene_header_slot.markdown(
        f"""
        <div class="nav-bar">
            <div class="brand-lockup">
                <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect width="36" height="36" rx="8" fill="#1E2430" stroke="#2F3747" stroke-width="1"/>
                    <path d="M9 13V10C9 9.44772 9.44772 9 10 9H13" stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round"/>
                    <path d="M23 9H26C26.5523 9 27 9.44772 27 10V13" stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round"/>
                    <path d="M27 23V26C27 26.5523 26.5523 27 26 27H23" stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round"/>
                    <path d="M13 27H10C9.44772 27 9 26.5523 9 26V23" stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round"/>
                    <circle cx="18" cy="18" r="4.2" stroke="#F4F5F7" stroke-width="2"/>
                    <circle cx="18" cy="18" r="1.4" fill="#3B82F6"/>
                </svg>
                <div>
                    <div class="brand-title">VigilEdge Universal</div>
                    <div class="brand-sub">Flagship Zero-Lag Multi-Object & Activity Vision AI</div>
                </div>
            </div>
            <div class="scene-badge">Scene: {scene_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_navbar("Standby / Ready")

with mode_col:
    mode = st.radio(
        "Input Mode",
        ["Live Camera", "Video File", "Image Upload"],
        horizontal=True,
        label_visibility="collapsed",
    )
    feature_note("Switch between real-time webcam stream, recorded video analysis, or single photo audit.")

if mode != "Live Camera" and st.session_state.get("cam_active", False):
    st.session_state.cam_active = False

col_left, col_right = st.columns([1.72, 1], gap="medium")

with col_right:
    tab_objects, tab_settings, tab_alerts, tab_train, tab_export = st.tabs(
        ["Captured", "Controls", "Voice & Telegram", "Training Studio", "Audit Log"]
    )

    with tab_settings:
        custom_prompt_raw = st.text_input(
            "Detect Anything (Custom Live Object Prompt)",
            value="",
            placeholder="e.g. leather wallet, money bag, smartphone, eyeglasses, keys",
        )
        feature_note(
            "Type ANY object names separated by commas to detect them immediately (even faster because AI scans only your listed items!). "
            "Leave empty to scan all 48 high-contrast built-in everyday objects automatically."
        )

        available_models = [
            "yolov8m-worldv2.pt (High-Accuracy Universal — Recommended)",
            "yolov8l-worldv2.pt (Max-Accuracy Universal — Heavier)",
            "yolov8s-worldv2.pt (Fast Universal Everyday Objects)",
            "yolo11s.pt (Sharp 80 COCO Objects)",
            "yolo11n.pt (Ultra-Fast 80 COCO Objects)",
        ]
        if os.path.exists("models/vigiledge_custom.pt"):
            available_models.insert(0, "models/vigiledge_custom.pt (Your Custom Model)")
        if os.path.exists("yolo11n.onnx"):
            available_models.append("yolo11n.onnx (ONNX Turbo CPU Engine)")

        c1, c2 = st.columns(2)
        with c1:
            model_label = st.selectbox("AI Vision Engine", available_models, index=0)
            feature_note("YOLOv8m-Worldv2 accurately detects wallet, money bag, glasses, watch, keys, charger, etc.")
        with c2:
            imgsz_label = st.selectbox(
                "Input Resolution",
                ["480px (Sharp & Balanced)", "640px (Best Accuracy)", "320px (Fastest / Low Detail)"],
                index=0,
            )
            feature_note("480px or 640px is recommended so small textures like wallets, keys, and watches are clearly recognized.")
            imgsz_val = 480 if "480px" in imgsz_label else (640 if "640px" in imgsz_label else 320)

        if st.button("Optimize YOLO11n to ONNX (2x CPU Speed)", use_container_width=True):
            with st.spinner("Exporting yolo11n.pt to ONNX runtime format..."):
                try:
                    base_m = YOLO("yolo11n.pt")
                    base_m.export(format="onnx", imgsz=320, simplify=True)
                    st.success("Exported yolo11n.onnx! Select it from the AI Vision Engine dropdown above.")
                except Exception as exc:
                    st.warning(f"ONNX export note: {exc}. Install onnxruntime if needed.")
        feature_note("Converts YOLO11n into a hardware-optimized ONNX graph for ~2x faster CPU inference.")

        selected_weights = model_label.split(" ")[0]
        force_world = bool(custom_prompt_raw.strip()) and ("world" not in selected_weights.lower())
        weights_key = "yolov8m-worldv2.pt" if force_world else selected_weights
        model, is_open_vocab = load_vision_model(weights_key)

        if is_open_vocab:
            if custom_prompt_raw.strip():
                custom_list = [w.strip().lower() for w in custom_prompt_raw.split(",") if w.strip()]
                vocab_signature = (weights_key, tuple(custom_list))
            else:
                custom_list = UNIVERSAL_VOCABULARY
                vocab_signature = (weights_key, "__UNIVERSAL_SHARP_48__")

            if st.session_state.get("active_vocab_sig") != vocab_signature:
                model.set_classes(custom_list)
                st.session_state.active_vocab_sig = vocab_signature

        conf_thresh = st.slider("Detection Confidence Threshold", 0.08, 0.85, 0.18, 0.02)
        feature_note("Minimum certainty required to draw a box. Lower (0.14-0.20) finds almost everything; higher (0.40+) shows only high-certainty matches.")

        all_categories = sorted(list(set(CATEGORY_MAP.values())))
        selected_cats = st.multiselect(
            "Category Filter",
            options=all_categories,
            default=[],
            placeholder="All categories active (click to filter)",
        )
        feature_note("Show only specific categories like Electronics, Personal Accessories, or Stationery. Leave empty to show everything.")

        g1, g2 = st.columns(2)
        with g1:
            watchlist_targets = st.multiselect(
                "Priority Watchlist (Red Alert)",
                options=["Smartphone", "Cell Phone", "Person", "Laptop", "Leather Wallet", "Money Bag", "Eyeglasses", "Wristwatch", "Keys", "Backpack", "Bottle"],
                default=[],
                placeholder="Highlight targets in red",
            )
            feature_note("Highlights selected objects with a red ALERT box and triggers Voice/Telegram alerts.")
        with g2:
            guarded_targets = st.multiselect(
                "Anti-Theft / Missing Guard",
                options=["Smartphone", "Cell Phone", "Laptop", "Leather Wallet", "Money Bag", "Keys", "Backpack", "Headphones", "Wristwatch"],
                default=[],
                placeholder="Alert if item is taken",
            )
            feature_note("Watches guarded items on screen and triggers an alert if someone removes them from view.")

        st.markdown("**Smart Vision & Overlay Controls**")
        ov1, ov2 = st.columns(2)
        with ov1:
            stabilize_boxes = st.toggle("Temporal Anti-Flicker", value=True)
            feature_note("Uses multi-frame voting to lock object names so labels stay steady and do not flicker.")

            low_light_boost = st.toggle("Low-Light Auto Boost", value=True)
            feature_note("Automatically brightens dim or dark rooms (CLAHE) so objects remain detectable in low light.")

            enable_interactions = st.toggle("Activity & Interaction AI", value=True)
            feature_note("Detects actions like 'Person Using Phone', 'Working on Laptop', or 'Holding Drink' automatically.")

            small_obj_tiles = st.toggle("Small-Object Deep Scan (Photos)", value=True)
            feature_note("Scans zoomed quadrants in Image Upload mode so tiny items (keys, pens, rings, earbuds) are detected.")

        with ov2:
            privacy_blur = st.toggle("Privacy Blur (People)", value=False)
            feature_note("Blurs detected people in real time for privacy-safe recording or public demonstrations.")

            show_trails = st.toggle("Motion Trails", value=False)
            feature_note("Draws colored movement paths behind moving people or objects to visualize their path.")

            show_heatmap = st.toggle("Occupancy Heatmap", value=False)
            feature_note("Overlays a thermal color map showing where objects or people spend the most time.")

            tripwire_enabled = st.toggle("Virtual Line Counter", value=False)
            feature_note("Draws a boundary line across the screen and counts every IN and OUT crossing.")

        if tripwire_enabled:
            tripwire_pos = st.slider("Virtual Line Height", 0.20, 0.80, 0.55, 0.05)
            feature_note("Moves the IN/OUT counting line higher or lower on the screen.")
        else:
            tripwire_pos = 0.55

    with tab_alerts:
        st.markdown("**1. Browser Voice & Audio Chime Alerts**")
        voice_alerts_enabled = st.toggle("Enable Voice & Chime Alerts", value=True)
        feature_note("Speaks a spoken warning + audio chime in your browser whenever a Priority Watchlist target appears or a Guarded item is removed.")

        if st.button("Test Voice & Chime Alert", use_container_width=True):
            trigger_browser_voice_alert("VigilEdge voice alert system active and ready.")
        feature_note("Click to verify browser audio chime and text-to-speech output.")

        st.markdown("---")
        st.markdown("**2. Telegram Instant Mobile Snapshot Bot**")
        tg_enabled = st.toggle("Enable Telegram Photo Alerts", value=False)
        feature_note("Automatically sends an annotated camera photo to your Telegram when Watchlist or Anti-Theft Guard alerts trigger.")

        tg_token = st.text_input("Telegram Bot Token", value="", type="password", placeholder="123456789:AAH...")
        feature_note("Create a bot via @BotFather on Telegram and paste its HTTP API token here.")

        tg_chat_id = st.text_input("Telegram Chat ID", value="", placeholder="e.g. 987654321")
        feature_note("Paste your personal Telegram user ID or group chat ID (get it from @userinfobot).")

        if st.button("Send Test Telegram Message", use_container_width=True):
            if not tg_token.strip() or not tg_chat_id.strip():
                st.warning("Enter both Telegram Bot Token and Chat ID first.")
            else:
                ok_sent = tg_sender.send_alert_async(
                    tg_token,
                    tg_chat_id,
                    alert_key="__TEST__",
                    caption="VigilEdge Universal: Test alert connected successfully!",
                    frame_bgr=st.session_state.get("last_raw_frame"),
                    force=True,
                )
                if ok_sent:
                    st.success("Dispatched test alert to Telegram in background!")

    with tab_train:
        st.markdown("**Interactive Manual Bounding-Box Studio**")
        feature_note(
            "Teach VigilEdge brand-new custom objects! Grab the current camera frame (or upload a photo), "
            "draw bounding boxes around your item, name it, and save to dataset/."
        )

        src_c1, src_c2 = st.columns(2)
        with src_c1:
            if st.button("Grab Current Camera Frame", use_container_width=True):
                if "last_raw_frame" in st.session_state:
                    st.session_state.studio_frame = st.session_state.last_raw_frame.copy()
                    st.session_state.manual_boxes = []
                else:
                    st.warning("Start the camera first or upload a photo below.")
        with src_c2:
            studio_upload = st.file_uploader("Or Upload Photo to Label", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
            if studio_upload is not None:
                p_img = ImageOps.exif_transpose(Image.open(studio_upload)).convert("RGB")
                st.session_state.studio_frame = cv2.cvtColor(np.array(p_img), cv2.COLOR_RGB2BGR)

        if "studio_frame" in st.session_state and st.session_state.studio_frame is not None:
            s_frame = st.session_state.studio_frame
            sh, sw = s_frame.shape[:2]

            custom_box_label = st.text_input("Object Class Name", value="custom item", placeholder="e.g. car key, office badge, router")
            bx1 = st.slider("Left (X1)", 0, sw - 10, int(sw * 0.25))
            by1 = st.slider("Top (Y1)", 0, sh - 10, int(sh * 0.25))
            bx2 = st.slider("Right (X2)", bx1 + 10, sw, int(sw * 0.75))
            by2 = st.slider("Bottom (Y2)", by1 + 10, sh, int(sh * 0.75))

            preview = s_frame.copy()
            for mb in st.session_state.manual_boxes:
                cv2.rectangle(preview, (mb["x1"], mb["y1"]), (mb["x2"], mb["y2"]), (16, 185, 129), 2)
                cv2.putText(preview, mb["cls_name"], (mb["x1"], max(16, mb["y1"] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 185, 129), 2)
            cv2.rectangle(preview, (bx1, by1), (bx2, by2), (59, 130, 246), 2)
            cv2.putText(preview, f"NEW: {custom_box_label}", (bx1, max(16, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (59, 130, 246), 2)
            st.image(encode_fast_jpeg(preview, quality=85), use_container_width=True)

            mb1, mb2, mb3 = st.columns(3)
            with mb1:
                if st.button("Add Box", use_container_width=True):
                    if custom_box_label.strip():
                        st.session_state.manual_boxes.append({
                            "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                            "cls_name": custom_box_label.strip().lower(),
                        })
                        st.rerun()
            with mb2:
                if st.button("Clear Boxes", use_container_width=True):
                    st.session_state.manual_boxes = []
                    st.rerun()
            with mb3:
                if st.button("Save to Dataset", type="primary", use_container_width=True):
                    boxes_to_save = list(st.session_state.manual_boxes)
                    if not boxes_to_save and custom_box_label.strip():
                        boxes_to_save.append({
                            "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                            "cls_name": custom_box_label.strip().lower(),
                        })
                    cnt = engine.save_training_sample(s_frame, boxes_to_save, model.names)
                    st.session_state.manual_boxes = []
                    st.success(f"Saved sample with {cnt} box(es) to dataset/!")

        st.markdown("---")
        st.metric("Total Saved Training Samples", engine.saved_samples_count)
        feature_note("Capture 15-25 samples from different angles, then run the training command below.")
        st.code("python train_custom.py", language="powershell")
        feature_note("Trains models/vigiledge_custom.pt on all your auto + manually labeled images.")

    with tab_objects:
        inventory_html_slot = st.empty()

    with tab_export:
        log_table_slot = st.empty()


def render_captured_inventory():
    items = list(engine.captured_objects.values())
    if selected_cats:
        items = [it for it in items if it["category"] in selected_cats]

    if not items:
        inventory_html_slot.info(
            "Start the camera, upload a video, or upload an image. Every detected object and its category will be captured here automatically."
        )
        return

    cat_counts = Counter()
    for it in items:
        cat_counts[it["category"]] += it["count"]

    pills_html = '<div class="cat-grid">' + "".join(
        [f'<div class="cat-pill">{cat}<span>{cnt}</span></div>' for cat, cnt in cat_counts.most_common()]
    ) + "</div>"

    sorted_items = sorted(items, key=lambda x: x["conf"], reverse=True)
    cards = []
    for obj in sorted_items:
        cards.append(
            f'<div class="obj-card">'
            f'<img src="data:image/jpeg;base64,{obj["crop_b64"]}" alt="{obj["name"]}"/>'
            f'<div class="obj-card-body">'
            f'<div class="obj-card-title">{obj["name"]} <span>({obj["count"]}x)</span></div>'
            f'<div class="obj-card-meta">{obj["category"]} · {obj["conf"]:.0%}</div>'
            f'</div></div>'
        )
    grid_html = '<div class="obj-cards-grid">' + "".join(cards) + "</div>"
    inventory_html_slot.markdown(pills_html + grid_html, unsafe_allow_html=True)


render_captured_inventory()

if selected_cats:
    class_ids = [
        k for k, v in model.names.items()
        if CATEGORY_MAP.get(v.lower(), "Custom / General") in selected_cats
    ]
else:
    class_ids = None

with col_left:
    metrics_slot = st.empty()
    metrics_slot.markdown(render_metrics(0, 0, 0.0, 0.0), unsafe_allow_html=True)

    narrator_slot = st.empty()
    narrator_slot.markdown(
        '<div class="narrator-bar"><span><strong>AI Scene Narrator:</strong> Ready to scan all objects, accessories, and activities in view.</span></div>',
        unsafe_allow_html=True,
    )
    alert_banner_slot = st.empty()
    voice_js_slot = st.empty()

    # ==========================================
    # MODE 1: ZERO-LAG DUAL-THREADED LIVE CAMERA
    # ==========================================
    if mode == "Live Camera":
        if "cam_active" not in st.session_state:
            st.session_state.cam_active = False

        frame_slot = st.empty()
        if not st.session_state.cam_active:
            frame_slot.markdown(
                """
                <div class="camera-placeholder">
                    <svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="#4B5563" stroke-width="1.6">
                        <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                        <circle cx="12" cy="13" r="4"/>
                    </svg>
                    <div class="placeholder-heading">Zero-Lag Flagship Vision Ready</div>
                    <div class="placeholder-desc">
                        Click Start Camera below for a smooth 30 FPS live feed with async AI detection, voice alerts, Telegram notifications, and scene narration.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        b1, b2, b3, b4 = st.columns([1.2, 1, 1, 1.2])
        with b1:
            if st.button("Start Camera", type="primary", use_container_width=True):
                st.session_state.cam_active = True
                st.rerun()
            feature_note("Opens zero-lag webcam feed with background async AI object & activity detection.")
        with b2:
            if st.button("Stop Camera", use_container_width=True):
                st.session_state.cam_active = False
                st.rerun()
            feature_note("Safely turns off the webcam and stops background AI worker threads.")
        with b3:
            if st.button("Clear Captured", use_container_width=True):
                engine.reset()
                st.rerun()
            feature_note("Resets captured object thumbnails, counters, guard history, and heatmaps.")
        with b4:
            save_sample_clicked = st.button("Save Training Sample", use_container_width=True)
            feature_note("Auto-saves current camera frame + detected boxes to train your custom model.")

        if save_sample_clicked and "last_raw_frame" in st.session_state:
            saved_n = engine.save_training_sample(
                st.session_state.last_raw_frame,
                engine.last_boxes,
                model.names,
            )
            if saved_n > 0:
                st.toast(f"Saved training sample with {saved_n} labeled object(s)!")
            else:
                st.toast("No objects in frame to label yet.")

        if st.session_state.cam_active:
            cam_thread = ThreadedCamera(0)
            if not cam_thread.start():
                st.error("Unable to access Camera 0. Close any other camera app and try again.")
                st.session_state.cam_active = False
            else:
                ai_worker = AsyncInferenceWorker(
                    model=model,
                    engine=engine,
                    imgsz=imgsz_val,
                    conf=conf_thresh,
                    class_ids=class_ids,
                    stabilize=stabilize_boxes,
                    low_light=low_light_boost,
                    use_half=USE_CUDA_HALF,
                )
                ai_worker.start()

                try:
                    last_cam_seq = -1
                    last_ai_seq = -1
                    last_inv_count = 0
                    last_ui_sync = 0.0
                    last_scene = ""
                    disp_fps_ema = 28.0
                    prev_disp_t = time.perf_counter()

                    while st.session_state.cam_active:
                        cam_seq, raw_frame = cam_thread.read_latest()
                        if raw_frame is None or cam_seq == last_cam_seq:
                            time.sleep(0.005)
                            continue
                        last_cam_seq = cam_seq
                        st.session_state.last_raw_frame = raw_frame

                        ai_worker.submit_frame(raw_frame)

                        ai_seq, latest_boxes, inf_ms, _ = ai_worker.get_latest_results()
                        is_fresh_ai = (ai_seq != last_ai_seq)
                        if is_fresh_ai:
                            last_ai_seq = ai_seq

                        now_t = time.perf_counter()
                        inst_disp_fps = 1.0 / max(now_t - prev_disp_t, 0.001)
                        prev_disp_t = now_t
                        disp_fps_ema = 0.85 * disp_fps_ema + 0.15 * min(inst_disp_fps, 60.0)

                        out = engine.render_frame(
                            raw_frame,
                            latest_boxes,
                            fps=disp_fps_ema,
                            is_fresh_inference=is_fresh_ai,
                            show_trails=show_trails,
                            show_heatmap=show_heatmap,
                            privacy_blur=privacy_blur,
                            tripwire_enabled=tripwire_enabled,
                            tripwire_pos=tripwire_pos,
                            watchlist_targets=watchlist_targets,
                            guarded_targets=guarded_targets,
                            enable_interactions=enable_interactions,
                            capture_crops=is_fresh_ai,
                        )

                        if is_fresh_ai:
                            dets = out["detections"]
                            active_cats = len(set(d["Category"] for d in dets))
                            metrics_slot.markdown(
                                render_metrics(len(dets), active_cats, disp_fps_ema, inf_ms),
                                unsafe_allow_html=True,
                            )

                            arrivals_html = ""
                            if out["recent_arrivals"]:
                                arrivals_html = f'<span class="arrival-tag">New: {", ".join(out["recent_arrivals"][-3:])}</span>'
                            narrator_slot.markdown(
                                f'<div class="narrator-bar"><span><strong>AI Scene Narrator:</strong> {out["narrator_text"]}</span>{arrivals_html}</div>',
                                unsafe_allow_html=True,
                            )

                            alerts_msgs = []
                            spoken_parts = []
                            if out["watch_alerts"]:
                                w_str = ", ".join(out["watch_alerts"])
                                alerts_msgs.append(f"Priority Target Detected: {w_str}")
                                spoken_parts.append(f"Alert! {w_str} detected.")
                            if out["missing_alerts"]:
                                m_str = ", ".join(out["missing_alerts"])
                                alerts_msgs.append(f"MISSING OBJECT GUARD ALERT: {m_str} removed from view!")
                                spoken_parts.append(f"Warning! {m_str} removed from view!")

                            if alerts_msgs:
                                full_alert_txt = " | ".join(alerts_msgs)
                                alert_banner_slot.error(full_alert_txt)

                                now_wall = time.time()
                                if voice_alerts_enabled and (now_wall - st.session_state.last_voice_ts > 6.5):
                                    st.session_state.last_voice_ts = now_wall
                                    trigger_browser_voice_alert(" ".join(spoken_parts), slot=voice_js_slot)

                                if tg_enabled and tg_token.strip() and tg_chat_id.strip():
                                    tg_sender.send_alert_async(
                                        tg_token,
                                        tg_chat_id,
                                        alert_key=full_alert_txt,
                                        caption=f"VigilEdge Alert: {full_alert_txt}\n{out['narrator_text']}",
                                        frame_bgr=out["canvas"],
                                    )
                            else:
                                alert_banner_slot.empty()

                            if out["scene_badge"] != last_scene:
                                last_scene = out["scene_badge"]
                                render_navbar(out["scene_badge"])

                        frame_slot.image(encode_fast_jpeg(out["canvas"], quality=72), use_container_width=True)
                        time.sleep(0.012)

                        now = time.time()
                        curr_inv = len(engine.captured_objects)
                        if curr_inv != last_inv_count or (now - last_ui_sync > 2.5 and curr_inv > 0):
                            last_inv_count = curr_inv
                            last_ui_sync = now
                            render_captured_inventory()
                finally:
                    ai_worker.stop()
                    cam_thread.stop()

    # ==========================================
    # MODE 2: VIDEO FILE
    # ==========================================
    elif mode == "Video File":
        uploaded_vid = st.file_uploader(
            "Upload a video file (MP4, AVI, MOV)",
            type=["mp4", "avi", "mov"],
            key="vigiledge_vid_uploader",
        )
        feature_note("Upload a video clip to detect all objects, interactions, and generate a downloadable CSV log.")

        if uploaded_vid is not None:
            if st.button("Analyze Video", type="primary", use_container_width=True):
                engine.reset()
                suffix = os.path.splitext(uploaded_vid.name)[1] or ".mp4"
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                temp_vid_path = tfile.name
                try:
                    tfile.write(uploaded_vid.getbuffer())
                    tfile.flush()
                    tfile.close()

                    cap = cv2.VideoCapture(temp_vid_path)
                    if not cap.isOpened():
                        st.error("Could not decode the uploaded video file. Try a standard H.264 MP4 file.")
                    else:
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                        frame_slot = st.empty()
                        prog_bar = st.progress(0)
                        all_logs = []
                        idx = 0
                        cached_boxes = []
                        dt_ms = 20.0
                        fps = 30.0

                        while cap.isOpened():
                            ok, frame = cap.read()
                            if not ok:
                                break
                            idx += 1
                            proc_frame = enhance_low_light_bgr(frame, auto_only=True) if low_light_boost else frame
                            fh, fw = proc_frame.shape[:2]

                            is_fresh = (idx % 2 == 1)
                            if is_fresh:
                                t0 = time.perf_counter()
                                raw_conf = max(0.08, conf_thresh * 0.55)
                                results = model.predict(
                                    proc_frame,
                                    imgsz=imgsz_val,
                                    conf=raw_conf,
                                    iou=0.45,
                                    max_det=60,
                                    classes=class_ids,
                                    half=USE_CUDA_HALF,
                                    verbose=False,
                                )
                                dt_ms = (time.perf_counter() - t0) * 1000.0
                                fps = 1000.0 / max(dt_ms, 1.0)
                                cached_boxes = engine.extract_boxes_fast(
                                    results[0],
                                    model.names,
                                    fw,
                                    fh,
                                    stabilize=stabilize_boxes,
                                    smart_disambiguate=True,
                                    min_conf=conf_thresh,
                                )

                            out = engine.render_frame(
                                proc_frame,
                                cached_boxes,
                                fps=src_fps,
                                is_fresh_inference=is_fresh,
                                show_trails=show_trails,
                                show_heatmap=show_heatmap,
                                privacy_blur=privacy_blur,
                                tripwire_enabled=tripwire_enabled,
                                tripwire_pos=tripwire_pos,
                                watchlist_targets=watchlist_targets,
                                guarded_targets=guarded_targets,
                                enable_interactions=enable_interactions,
                                capture_crops=is_fresh,
                            )
                            dets = out["detections"]
                            if is_fresh:
                                for d in dets:
                                    d["Frame"] = idx
                                    all_logs.append(d)

                            if idx % 2 == 0 or idx == total_frames:
                                active_cats = len(set(d["Category"] for d in dets))
                                metrics_slot.markdown(
                                    render_metrics(len(dets), active_cats, fps, dt_ms),
                                    unsafe_allow_html=True,
                                )
                                narrator_slot.markdown(
                                    f'<div class="narrator-bar"><span><strong>AI Scene Narrator:</strong> {out["narrator_text"]}</span></div>',
                                    unsafe_allow_html=True,
                                )
                                frame_slot.image(encode_fast_jpeg(out["canvas"], quality=75), use_container_width=True)
                                prog_bar.progress(min(idx / total_frames, 1.0))

                        cap.release()
                        render_captured_inventory()
                        st.success(f"Scanned {idx} frames — Detected {len(engine.captured_objects)} unique object types.")

                        if all_logs:
                            log_df = pd.DataFrame(all_logs)
                            with log_table_slot.container():
                                st.dataframe(log_df.tail(100), use_container_width=True, hide_index=True)
                                st.download_button(
                                    "Download Video Detection Log (CSV)",
                                    log_df.to_csv(index=False).encode("utf-8"),
                                    file_name="vigiledge_video_log.csv",
                                    mime="text/csv",
                                )
                finally:
                    if os.path.exists(temp_vid_path):
                        try:
                            os.remove(temp_vid_path)
                        except OSError:
                            pass
            feature_note("Processes video frames smoothly, captures object crops, and generates a CSV audit report.")

    # ==========================================
    # MODE 3: IMAGE UPLOAD
    # ==========================================
    elif mode == "Image Upload":
        uploaded_img = st.file_uploader(
            "Upload an image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="vigiledge_img_uploader",
        )
        feature_note("Upload any photo to detect all large and tiny objects using full-frame + zoomed tile scanning.")

        if uploaded_img is not None:
            engine.reset()
            pil_img = ImageOps.exif_transpose(Image.open(uploaded_img)).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            st.session_state.last_raw_frame = img_bgr
            proc_img = enhance_low_light_bgr(img_bgr, auto_only=True) if low_light_boost else img_bgr
            ih, iw = proc_img.shape[:2]

            t0 = time.perf_counter()
            raw_conf = max(0.08, conf_thresh * 0.55)
            if small_obj_tiles:
                raw_items = run_tiled_small_object_scan(model, proc_img, imgsz_val, raw_conf, class_ids)
                boxes = engine.postprocess_raw_items(
                    raw_items, model.names, stabilize=False, smart_disambiguate=True, min_conf=conf_thresh
                )
            else:
                results = model.predict(
                    proc_img, imgsz=imgsz_val, conf=raw_conf, iou=0.45, max_det=120, classes=class_ids, verbose=False
                )
                boxes = engine.extract_boxes_fast(
                    results[0], model.names, iw, ih, stabilize=False, smart_disambiguate=True, min_conf=conf_thresh
                )
            inf_ms = (time.perf_counter() - t0) * 1000.0

            out = engine.render_frame(
                proc_img,
                boxes,
                fps=30.0,
                is_fresh_inference=True,
                show_trails=False,
                show_heatmap=show_heatmap,
                privacy_blur=privacy_blur,
                tripwire_enabled=tripwire_enabled,
                tripwire_pos=tripwire_pos,
                watchlist_targets=watchlist_targets,
                guarded_targets=[],
                enable_interactions=enable_interactions,
                capture_crops=True,
            )

            render_navbar(out["scene_badge"])
            dets = out["detections"]
            active_cats = len(set(d["Category"] for d in dets))
            metrics_slot.markdown(
                render_metrics(len(dets), active_cats, 1000.0 / max(inf_ms, 1.0), inf_ms),
                unsafe_allow_html=True,
            )
            narrator_slot.markdown(
                f'<div class="narrator-bar"><span><strong>AI Scene Narrator:</strong> {out["narrator_text"]}</span></div>',
                unsafe_allow_html=True,
            )
            if out["watch_alerts"]:
                w_str = ", ".join(out["watch_alerts"])
                alert_banner_slot.error(f"Priority Target Detected: {w_str}")
                if voice_alerts_enabled:
                    trigger_browser_voice_alert(f"Priority target {w_str} detected in image.", slot=voice_js_slot)

            annotated_bytes = encode_fast_jpeg(out["canvas"], quality=92)
            st.image(annotated_bytes, use_container_width=True)
            render_captured_inventory()

            act1, act2 = st.columns(2)
            with act1:
                st.download_button(
                    "Download Annotated Audit Image",
                    annotated_bytes,
                    file_name="vigiledge_audit.jpg",
                    mime="image/jpeg",
                    use_container_width=True,
                )
                feature_note("Downloads the processed image with all detected boxes, categories, and activity labels.")
            with act2:
                if st.button("Save Image as Training Sample", use_container_width=True):
                    n_lbl = engine.save_training_sample(img_bgr, boxes, model.names)
                    st.success(f"Saved image + {n_lbl} object labels to dataset/ for custom training.")
                feature_note("Adds this photo and its detected boxes to your local dataset/ folder.")

            if dets:
                df = pd.DataFrame(dets)
                with log_table_slot.container():
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Detections CSV",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name="vigiledge_image_detections.csv",
                        mime="text/csv",
                    )
            else:
                st.warning("No objects detected above the current confidence threshold. Lower the slider in Controls.")