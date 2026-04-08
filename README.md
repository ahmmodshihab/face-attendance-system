# 👁️ Face Recognition Attendance System

Real-time face detection & recognition-based attendance system built with **YOLOv8-face**, **DeepFace**, **SQLite**, and **Streamlit**.

---

## 📁 Project Structure

```
face_attendance/
│
├── data/
│   ├── dataset/          ← One folder per person with their photos
│   ├── cache/            ← Serialized embedding cache (embeddings.pkl)
│   ├── database.db       ← Auto-created SQLite database
│   └── reports/          ← Generated Excel/CSV reports
│
├── modules/
│   ├── detector.py       ← Face detection (YOLOv8-face)
│   ├── recognizer.py     ← Face recognition (DeepFace)
│   ├── attendance.py     ← Attendance marking + cooldown logic
│   ├── report.py         ← Excel/CSV report generation
│   └── email_sender.py   ← SMTP email notifications
│
├── utils/
│   ├── db.py             ← SQLAlchemy ORM models + helpers
│   ├── helpers.py        ← Drawing utilities, frame helpers
│   └── logger.py         ← Loguru logger configuration
│
├── logs/
│   └── app.log           ← Auto-rotating log file
│
├── .env                  ← Your credentials (never commit this!)
├── .env.example          ← Template for .env
├── app.py                ← Streamlit dashboard (main entry point)
├── config.py             ← All settings in one place
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Setup Environment
```bash
# Using Conda (Python 3.10)
conda create -n face_attendance python=3.10
conda activate face_attendance
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ First run will auto-download YOLOv8-face weights (~6 MB) and DeepFace model (~500 MB). Ensure internet connection.

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env with your Gmail credentials
```

### 4. Register Faces (Dataset Setup)
```
data/dataset/
├── Alice_Smith/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Bob_Jones/
    └── photo1.jpg
```
- Create one **subfolder per person** (folder name = display name)
- Add **3–5 clear face photos** per person for best accuracy
- Use well-lit, front-facing photos

### 5. Run the Dashboard
```bash
streamlit run app.py
```

---

## 📧 Email Setup (Gmail)

1. Enable **2-Step Verification** on your Google account
2. Generate an **App Password**: [https://myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords)
3. Add to `.env`:
```
EMAIL_SENDER=your_email@gmail.com
EMAIL_PASSWORD=xxxx xxxx xxxx xxxx   # 16-char app password
EMAIL_RECEIVER=admin@company.com
```

---

## 🎛️ Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `YOLO_CONFIDENCE` | `0.50` | Minimum YOLO detection confidence |
| `YOLO_IOU_THRESHOLD` | `0.45` | Non-max suppression threshold |
| `RECOGNITION_MODEL` | `Facenet512` | DeepFace model for embeddings |
| `RECOGNITION_THRESHOLD` | `0.40` | Cosine similarity cutoff |
| `FORCE_REBUILD_CACHE` | `false` | Set `true` in `.env` after adding new faces |
| `REATTENDANCE_COOLDOWN_SECONDS` | `300` | 5 min between duplicate marks |
| `PROCESS_EVERY_N_FRAMES` | `3` | Skip frames for performance |
| `DAILY_REPORT_HOUR` | `18` | Auto-report at 6 PM |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not found | Change `CAMERA_INDEX` in `.env` |
| Low recognition accuracy | Add more photos per person, use better lighting |
| New face not recognized | Set `FORCE_REBUILD_CACHE=true` in `.env` and restart |
| YOLOv8 weights not downloading | Check internet connection — ~6 MB download on first run |
| Email not sending | Verify App Password (not Gmail password) |
| Slow recognition | Increase `PROCESS_EVERY_N_FRAMES` in `config.py` |

---

## 🛡️ Security Notes

- Never commit `.env` to Git — add it to `.gitignore`
- Use Gmail **App Passwords**, never your real password
- Snapshots of unknown faces are saved in `data/reports/unknown_snapshots/`

---

## 📦 Tech Stack

| Component | Library |
|-----------|---------|
| Face Detection | YOLOv8-face (Ultralytics) |
| Face Recognition | DeepFace (Facenet512) + Embedding Cache |
| Database | SQLite + SQLAlchemy |
| Dashboard | Streamlit + Plotly |
| Reports | Pandas + openpyxl |
| Email | Python smtplib (SMTP/TLS) |
| Logging | Loguru |
