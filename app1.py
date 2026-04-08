"""
app.py - Main entry point: Streamlit dashboard + real-time camera feed.
Run with: streamlit run app.py

CPU optimizations applied:
  - Frame resized to 320x240 for YOLO inference, displayed at original size
  - Recognition runs only every N frames (configurable)
  - Last detected boxes reused on skipped frames (no blank frames)
  - DeepFace recognition runs only when a face is detected
"""

import cv2
import time
import numpy as np
import streamlit as st
import plotly.express as px
from datetime import datetime

from config import (
    DASHBOARD_TITLE, DASHBOARD_REFRESH_SEC,
    CAMERA_INDEX, PROCESS_EVERY_N_FRAMES
)
from modules.detector    import FaceDetector
from modules.recognizer  import FaceRecognizer
from modules.attendance  import AttendanceTracker
from modules.report      import ReportGenerator
from modules.email_sender import EmailSender
from utils.db            import init_db, get_session, get_today_attendance
from utils.helpers       import draw_face_box, draw_status_bar, get_current_time_str
from utils.logger        import logger


# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=DASHBOARD_TITLE,
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Initialize Components (cached — survives Streamlit reruns) ───────────────
@st.cache_resource
def get_components():
    """Initialize all system components once and reuse across reruns."""
    init_db()
    return {
        "detector":  FaceDetector(),
        "recognizer": FaceRecognizer(),
        "tracker":   AttendanceTracker(),
        "reporter":  ReportGenerator(),
        "emailer":   EmailSender(),
    }


# ─── Session State ────────────────────────────────────────────────────────────
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False
if "last_events" not in st.session_state:
    st.session_state.last_events = []


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def render_sidebar(components: dict):
    st.sidebar.title("⚙️ Control Panel")
    st.sidebar.markdown("---")

    # Camera toggle button
    btn_label = "▶ Start Camera" if not st.session_state.camera_running else "⏹ Stop Camera"
    if st.sidebar.button(btn_label, use_container_width=True):
        st.session_state.camera_running = not st.session_state.camera_running

    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 Reports")

    # Generate daily report — fixed: use st.spinner() not st.sidebar.spinner()
    if st.sidebar.button("📥 Generate Daily Report", use_container_width=True):
        with st.spinner("Generating report..."):
            report_path = components["reporter"].generate_daily_report()
        st.sidebar.success(f"Saved!")

        with open(report_path, "rb") as f:
            st.sidebar.download_button(
                label="⬇ Download Report",
                data=f,
                file_name=report_path.split("\\")[-1].split("/")[-1],
                use_container_width=True,
            )

    # Email report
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


# ─── Metrics ──────────────────────────────────────────────────────────────────
def render_metrics():
    """Today's attendance summary as metric cards."""
    session = get_session()
    try:
        records = get_today_attendance(session)
    finally:
        session.close()

    total  = len(records)
    present = sum(1 for r in records if r.status == "Present")
    late    = sum(1 for r in records if r.status == "Late")
    unique  = len({r.person_name for r in records})

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Total Marked", total)
    col2.metric("✅ Present",      present)
    col3.metric("⏰ Late",         late)
    col4.metric("🧑 Unique Staff", unique)


# ─── Attendance Table & Chart ─────────────────────────────────────────────────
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
            status_counts = df["Status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig = px.pie(
                status_counts, names="Status", values="Count",
                color_discrete_map={"Present": "#22c55e", "Late": "#f59e0b"},
                hole=0.4,
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Chart will appear after attendance is recorded.")


# ─── Live Camera Feed (CPU Optimized) ────────────────────────────────────────
def render_camera(components: dict):
    """
    CPU-optimized camera loop:
      - YOLO runs on a half-resolution frame (faster inference)
      - Bounding boxes scaled back to display resolution
      - Recognition skipped on non-detection frames (reuses last result)
      - DeepFace only called when a face is actually detected
    """
    st.subheader("📷 Live Camera Feed")

    camera_placeholder = st.empty()
    events_placeholder = st.empty()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        st.error(f"❌ Cannot open camera (index {CAMERA_INDEX}).")
        return

    # Display resolution
    DISPLAY_W, DISPLAY_H = 640, 480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)

    # YOLO inference resolution — smaller = faster on CPU
    INFER_W, INFER_H = 320, 240
    # Scale factors to map YOLO boxes back to display size
    scale_x = DISPLAY_W / INFER_W
    scale_y = DISPLAY_H / INFER_H

    detector   = components["detector"]
    recognizer = components["recognizer"]
    tracker    = components["tracker"]

    frame_count  = 0
    last_faces   = []    # Reuse last detected boxes on skipped frames
    last_results = {}    # Cache: {face_index: (name, confidence)}

    try:
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                st.warning("Camera frame read failed.")
                break

            frame_count += 1
            display_frame = frame.copy()

            # ── Run YOLO on every Nth frame only ─────────────────────────────
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:

                # Resize frame for faster YOLO inference
                small_frame = cv2.resize(frame, (INFER_W, INFER_H))
                raw_faces   = detector.detect_with_confidence(small_frame)

                # Scale bounding boxes back to display resolution
                last_faces = [
                    (int(x * scale_x), int(y * scale_y),
                     int(w * scale_x), int(h * scale_y), conf)
                    for (x, y, w, h, conf) in raw_faces
                ]
                last_results = {}

                # ── Run recognition for each detected face ────────────────
                for i, (x, y, w, h, _) in enumerate(last_faces):
                    face_roi = detector.extract_face_roi(frame, x, y, w, h)
                    name, confidence = recognizer.recognize(face_roi)
                    last_results[i] = (name, confidence)

                    # Mark attendance
                    result = tracker.mark(name, confidence, frame)
                    if result:
                        st.session_state.last_events.insert(0, result)
                        st.session_state.last_events = st.session_state.last_events[:10]

                        if name == "Unknown":
                            components["emailer"].send_unknown_alert()

            # ── Draw boxes from last detection (smooth on skipped frames) ──
            for i, (x, y, w, h, _) in enumerate(last_faces):
                name, confidence = last_results.get(i, ("Unknown", 0.0))
                is_unknown = (name == "Unknown")
                display_frame = draw_face_box(
                    display_frame, x, y, w, h, name, confidence, is_unknown
                )

            # ── Timestamp overlay ─────────────────────────────────────────
            display_frame = draw_status_bar(display_frame, f"🕐 {get_current_time_str()}")

            # ── Push frame to Streamlit ───────────────────────────────────
            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            camera_placeholder.image(rgb, channels="RGB", use_column_width=True)

            # ── Recent events list ────────────────────────────────────────
            if st.session_state.last_events:
                events_text = "\n".join(
                    f"✅ {e['name']} — {e['status']} at {e['timestamp']}"
                    for e in st.session_state.last_events[:5]
                )
                events_placeholder.code(events_text)

    finally:
        cap.release()
        camera_placeholder.empty()
        logger.info("Camera released.")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    components = get_components()

    st.title(f"👁️ {DASHBOARD_TITLE}")
    st.markdown("---")

    render_sidebar(components)
    render_metrics()
    st.markdown("---")
    render_attendance_table(components)
    st.markdown("---")

    if st.session_state.camera_running:
        render_camera(components)
    else:
        st.info("👆 Click **Start Camera** in the sidebar to begin face recognition.")

    # Auto-refresh for live stats
    time.sleep(DASHBOARD_REFRESH_SEC)
    st.rerun()


if __name__ == "__main__":
    main()
