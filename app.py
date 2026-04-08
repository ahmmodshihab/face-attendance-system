"""
app.py - Main entry point: Streamlit dashboard + real-time camera feed.
Run with: streamlit run app.py

Tabs:
  1. 📊 Dashboard  — live metrics, attendance log, chart
  2. 📷 Attendance — live camera feed with face recognition
  3. 👤 Register   — admin panel to register new faces via webcam
"""

import cv2
import re
import time
import numpy as np
import streamlit as st
import plotly.express as px
from datetime import datetime
from pathlib import Path
from dotenv import set_key

from config import (
    DASHBOARD_TITLE, DASHBOARD_REFRESH_SEC,
    CAMERA_INDEX, PROCESS_EVERY_N_FRAMES,
    DATASET_DIR
)
from modules.detector     import FaceDetector
from modules.recognizer   import FaceRecognizer
from modules.attendance   import AttendanceTracker
from modules.report       import ReportGenerator
from modules.email_sender import EmailSender
from utils.db             import init_db, get_session, get_today_attendance
from utils.helpers        import draw_face_box, draw_status_bar, get_current_time_str
from utils.logger         import logger


# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=DASHBOARD_TITLE,
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Initialize Components ────────────────────────────────────────────────────
@st.cache_resource
def get_components():
    """Initialize all system components once and reuse across reruns."""
    init_db()
    return {
        "detector":   FaceDetector(),
        "recognizer": FaceRecognizer(),
        "tracker":    AttendanceTracker(),
        "reporter":   ReportGenerator(),
        "emailer":    EmailSender(),
    }


# ─── Session State ────────────────────────────────────────────────────────────
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False
if "last_events" not in st.session_state:
    st.session_state.last_events = []
if "reg_running" not in st.session_state:
    st.session_state.reg_running = False      # Registration camera active?
if "reg_captured" not in st.session_state:
    st.session_state.reg_captured = 0         # Photos captured so far
if "reg_name" not in st.session_state:
    st.session_state.reg_name = ""


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def render_sidebar(components: dict):
    st.sidebar.title("⚙️ Control Panel")
    st.sidebar.markdown("---")

    btn_label = "▶ Start Camera" if not st.session_state.camera_running else "⏹ Stop Camera"
    if st.sidebar.button(btn_label, use_container_width=True):
        st.session_state.camera_running = not st.session_state.camera_running

    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 Reports")

    if st.sidebar.button("📥 Generate Daily Report", use_container_width=True):
        with st.spinner("Generating report..."):
            report_path = components["reporter"].generate_daily_report()
        st.sidebar.success("Saved!")
        with open(report_path, "rb") as f:
            st.sidebar.download_button(
                label="⬇ Download Report",
                data=f,
                file_name=Path(report_path).name,
                use_container_width=True,
            )

    if st.sidebar.button("📧 Email Report Now", use_container_width=True):
        with st.spinner("Sending email..."):
            path = components["reporter"].generate_daily_report()
            sent = components["emailer"].send_daily_report(path)
        if sent:
            st.sidebar.success("Email sent!")
        else:
            st.sidebar.error("Email failed. Check .env settings.")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"🕐 {get_current_time_str()}")


# ─── Tab 1: Dashboard ─────────────────────────────────────────────────────────
def render_metrics():
    session = get_session()
    try:
        records = get_today_attendance(session)
    finally:
        session.close()

    total   = len(records)
    present = sum(1 for r in records if r.status == "Present")
    late    = sum(1 for r in records if r.status == "Late")
    unique  = len({r.person_name for r in records})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Total Marked", total)
    c2.metric("✅ Present",      present)
    c3.metric("⏰ Late",         late)
    c4.metric("🧑 Unique Staff", unique)


def render_attendance_table(components: dict):
    df = components["reporter"].get_attendance_dataframe()
    col_table, col_chart = st.columns([3, 2])

    with col_table:
        st.subheader("📋 Today's Attendance Log")
        if df.empty:
            st.info("No attendance recorded yet today.")
        else:
            st.dataframe(df, use_container_width=True, height=350)

    with col_chart:
        st.subheader("📊 Status Distribution")
        if not df.empty and "Status" in df.columns:
            counts = df["Status"].value_counts().reset_index()
            counts.columns = ["Status", "Count"]
            fig = px.pie(
                counts, names="Status", values="Count",
                color_discrete_map={"Present": "#22c55e", "Late": "#f59e0b"},
                hole=0.4,
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Chart will appear after attendance is recorded.")


# ─── Tab 2: Attendance Camera ─────────────────────────────────────────────────
def render_camera(components: dict):
    """CPU-optimized live camera — YOLO on 320x240, display at 640x480."""
    camera_placeholder = st.empty()
    events_placeholder = st.empty()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        st.error(f"❌ Cannot open camera (index {CAMERA_INDEX}).")
        return

    DISPLAY_W, DISPLAY_H = 640, 480
    INFER_W,   INFER_H   = 320, 240
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)
    scale_x = DISPLAY_W / INFER_W
    scale_y = DISPLAY_H / INFER_H

    detector   = components["detector"]
    recognizer = components["recognizer"]
    tracker    = components["tracker"]

    frame_count  = 0
    last_faces   = []
    last_results = {}

    try:
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count  += 1
            display_frame = frame.copy()

            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                small      = cv2.resize(frame, (INFER_W, INFER_H))
                raw_faces  = detector.detect_with_confidence(small)
                last_faces = [
                    (int(x * scale_x), int(y * scale_y),
                     int(w * scale_x), int(h * scale_y), conf)
                    for (x, y, w, h, conf) in raw_faces
                ]
                last_results = {}

                for i, (x, y, w, h, _) in enumerate(last_faces):
                    roi  = detector.extract_face_roi(frame, x, y, w, h)
                    name, conf = recognizer.recognize(roi)
                    last_results[i] = (name, conf)

                    result = tracker.mark(name, conf, frame)
                    if result:
                        st.session_state.last_events.insert(0, result)
                        st.session_state.last_events = st.session_state.last_events[:10]
                        if name == "Unknown":
                            components["emailer"].send_unknown_alert()

            for i, (x, y, w, h, _) in enumerate(last_faces):
                name, conf = last_results.get(i, ("Unknown", 0.0))
                display_frame = draw_face_box(
                    display_frame, x, y, w, h, name, conf, name == "Unknown"
                )

            display_frame = draw_status_bar(display_frame, f"🕐 {get_current_time_str()}")
            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            camera_placeholder.image(rgb, channels="RGB", use_column_width=True)

            if st.session_state.last_events:
                text = "\n".join(
                    f"✅ {e['name']} — {e['status']} at {e['timestamp']}"
                    for e in st.session_state.last_events[:5]
                )
                events_placeholder.code(text)
    finally:
        cap.release()
        camera_placeholder.empty()


# ─── Tab 3: Register Face ─────────────────────────────────────────────────────
def render_register(components: dict):
    """
    Admin panel to register a new person's face via webcam.
    Captures N photos automatically, saves to dataset, triggers cache rebuild.
    No terminal needed — entirely browser-based.
    """
    st.subheader("👤 Register New Person")
    st.markdown("Fill in the details below, then click **Start Registration**.")

    # ── Input Form ────────────────────────────────────────────────────────────
    col_form, col_preview = st.columns([1, 2])

    with col_form:
        name_input  = st.text_input(
            "Full Name *",
            placeholder="e.g. Rakib Hasan",
            help="Spaces will be replaced with underscores automatically."
        )
        photo_count = st.slider("Number of photos to capture", 5, 30, 10)
        delay_sec   = st.slider("Delay between captures (seconds)", 0.3, 2.0, 0.8, step=0.1)

        start_btn = st.button(
            "📸 Start Registration",
            use_container_width=True,
            type="primary",
            disabled=st.session_state.reg_running,
        )
        stop_btn = st.button(
            "⏹ Stop",
            use_container_width=True,
            disabled=not st.session_state.reg_running,
        )

    # ── Already Registered Persons ────────────────────────────────────────────
    with col_form:
        st.markdown("---")
        st.markdown("**Registered Persons:**")
        persons = components["recognizer"].list_registered_persons()
        if persons:
            for p in persons:
                # Count photos in each person's folder
                count = len(list((DATASET_DIR / p).glob("*.jpg")))
                st.markdown(f"- {p} &nbsp; `{count} photos`")
        else:
            st.info("No persons registered yet.")

    # ── Handle Stop ───────────────────────────────────────────────────────────
    if stop_btn:
        st.session_state.reg_running  = False
        st.session_state.reg_captured = 0

    # ── Handle Start ──────────────────────────────────────────────────────────
    if start_btn:
        # Validate name input
        raw_name = name_input.strip()
        if not raw_name:
            st.error("Please enter a name before starting.")
            return

        # Sanitize: replace spaces with underscores, remove special chars
        clean_name = re.sub(r"[^\w\-]", "", raw_name.replace(" ", "_"))
        if not clean_name:
            st.error("Invalid name. Use letters, numbers, spaces only.")
            return

        st.session_state.reg_running  = True
        st.session_state.reg_captured = 0
        st.session_state.reg_name     = clean_name

    # ── Registration Camera Loop ──────────────────────────────────────────────
    if st.session_state.reg_running:
        person_name = st.session_state.reg_name
        person_dir  = DATASET_DIR / person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        with col_preview:
            st.markdown(f"**Registering:** `{person_name}`")
            progress_bar = st.progress(0)
            status_text  = st.empty()
            cam_feed     = st.empty()

        detector = components["detector"]
        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():
            st.error(f"❌ Cannot open camera (index {CAMERA_INDEX}).")
            st.session_state.reg_running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        captured     = st.session_state.reg_captured
        last_capture = 0.0

        try:
            while st.session_state.reg_running and captured < photo_count:
                ret, frame = cap.read()
                if not ret:
                    break

                display = frame.copy()
                faces   = detector.detect_with_confidence(frame)

                if not faces:
                    cv2.putText(display, "No face detected — move closer",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
                else:
                    # Use only the first (most prominent) face
                    x, y, w, h, _ = faces[0]
                    now = time.time()

                    # Draw box
                    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 50), 2)
                    cv2.putText(display, f"{person_name} | {captured}/{photo_count}",
                                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 50), 2)

                    # Auto-capture after delay
                    if now - last_capture >= delay_sec:
                        roi       = detector.extract_face_roi(frame, x, y, w, h, padding=20)
                        save_path = person_dir / f"{person_name}_{captured + 1:03d}.jpg"
                        cv2.imwrite(str(save_path), roi)
                        captured    += 1
                        last_capture = now

                        # Flash effect on capture
                        flash = display.copy()
                        cv2.rectangle(flash, (x, y), (x + w, y + h), (0, 255, 100), -1)
                        cv2.addWeighted(flash, 0.25, display, 0.75, 0, display)

                # Update UI
                rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                cam_feed.image(rgb, channels="RGB", use_column_width=True)

                progress = captured / photo_count
                progress_bar.progress(progress)
                status_text.markdown(
                    f"📸 Captured **{captured} / {photo_count}** photos"
                )

                st.session_state.reg_captured = captured

        finally:
            cap.release()

        # ── Registration Complete ─────────────────────────────────────────────
        if captured >= photo_count:
            st.session_state.reg_running  = False
            st.session_state.reg_captured = 0

            # Set FORCE_REBUILD_CACHE=true in .env — recognizer rebuilds on next startup
            env_path = Path(".env")
            if env_path.exists():
                set_key(str(env_path), "FORCE_REBUILD_CACHE", "true")

            # Rebuild cache immediately without restarting
            with st.spinner("🔄 Rebuilding face embedding cache..."):
                components["recognizer"].rebuild_cache()

            st.success(
                f"✅ **{person_name}** registered successfully with {captured} photos! "
                f"They can now be recognized by the attendance system."
            )
            logger.info("New person registered via dashboard: {}", person_name)
            st.balloons()


# ─── Main Layout with Tabs ────────────────────────────────────────────────────
def main():
    components = get_components()

    st.title(f"👤 {DASHBOARD_TITLE}")
    render_sidebar(components)

    # Three main tabs
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "📷 Attendance Camera", "👤 Register Face"])

    # ── Tab 1: Dashboard ──────────────────────────────────────────────────────
    with tab1:
        st.markdown("---")
        render_metrics()
        st.markdown("---")
        render_attendance_table(components)

    # ── Tab 2: Attendance Camera ──────────────────────────────────────────────
    with tab2:
        st.markdown("---")
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            btn_label = "▶ Start Camera" if not st.session_state.camera_running else "⏹ Stop Camera"
            if st.button(btn_label, use_container_width=True, type="primary"):
                st.session_state.camera_running = not st.session_state.camera_running

        if st.session_state.camera_running:
            render_camera(components)
        else:
            st.info("👆 Click **Start Camera** to begin face recognition.")

    # ── Tab 3: Register Face ──────────────────────────────────────────────────
    with tab3:
        st.markdown("---")
        render_register(components)

    # Auto-refresh dashboard stats every N seconds
    time.sleep(DASHBOARD_REFRESH_SEC)
    st.rerun()


if __name__ == "__main__":
    main()
