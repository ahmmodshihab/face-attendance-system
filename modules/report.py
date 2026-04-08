"""
modules/report.py - Generate daily/weekly attendance reports as Excel or CSV.
Uses Pandas for data manipulation and openpyxl for Excel formatting.
"""

import pandas as pd
from datetime import datetime, date, timedelta
from pathlib import Path
from config import REPORTS_DIR, REPORT_FORMAT
from utils.db import get_session, AttendanceLog, UnknownAlert
from utils.logger import logger


class ReportGenerator:
    """Generates attendance reports from the database."""

    def __init__(self):
        self.reports_dir = REPORTS_DIR
        logger.info("ReportGenerator initialized.")

    def _fetch_attendance_df(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Query attendance records between two dates (inclusive).

        Args:
            start_date: "YYYY-MM-DD"
            end_date:   "YYYY-MM-DD"

        Returns:
            DataFrame with columns: name, date, time, status, confidence
        """
        session = get_session()
        try:
            records = (
                session.query(AttendanceLog)
                .filter(AttendanceLog.date >= start_date,
                        AttendanceLog.date <= end_date)
                .order_by(AttendanceLog.timestamp)
                .all()
            )

            if not records:
                return pd.DataFrame()

            data = [
                {
                    "Name":       r.person_name,
                    "Date":       r.date,
                    "Time":       r.timestamp.strftime("%H:%M:%S"),
                    "Status":     r.status,
                    "Confidence": f"{r.confidence:.0%}" if r.confidence else "N/A",
                }
                for r in records
            ]
            return pd.DataFrame(data)
        finally:
            session.close()

    def generate_daily_report(self, target_date: str = None) -> str:
        """
        Generate a report for a single day.

        Args:
            target_date: "YYYY-MM-DD" (defaults to today)

        Returns:
            File path of the saved report.
        """
        if target_date is None:
            target_date = datetime.now().strftime("%Y-%m-%d")

        df = self._fetch_attendance_df(target_date, target_date)

        if df.empty:
            logger.warning("No attendance data found for: {}", target_date)

        # Compute summary stats
        summary = {
            "Report Date":    target_date,
            "Generated At":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Total Present":  len(df[df["Status"] == "Present"]) if not df.empty else 0,
            "Total Late":     len(df[df["Status"] == "Late"]) if not df.empty else 0,
            "Total Entries":  len(df),
        }

        filename = f"attendance_{target_date}.{REPORT_FORMAT}"
        file_path = self.reports_dir / filename

        if REPORT_FORMAT == "xlsx":
            self._save_excel(df, summary, file_path)
        else:
            df.to_csv(file_path, index=False)

        logger.info("Daily report saved: {}", file_path)
        return str(file_path)

    def generate_weekly_report(self) -> str:
        """Generate a report for the last 7 days."""
        end_date   = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")

        df = self._fetch_attendance_df(start_date, end_date)

        summary = {
            "Report Period":  f"{start_date} to {end_date}",
            "Generated At":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Total Entries":  len(df),
            "Unique Staff":   df["Name"].nunique() if not df.empty else 0,
        }

        filename = f"weekly_report_{end_date}.{REPORT_FORMAT}"
        file_path = self.reports_dir / filename

        if REPORT_FORMAT == "xlsx":
            self._save_excel(df, summary, file_path)
        else:
            df.to_csv(file_path, index=False)

        logger.info("Weekly report saved: {}", file_path)
        return str(file_path)

    def _save_excel(self, df: pd.DataFrame, summary: dict, file_path: Path) -> None:
        """
        Save a nicely formatted Excel file with two sheets:
        - 'Attendance': Raw attendance records
        - 'Summary': Key statistics
        """
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:

            # ── Sheet 1: Attendance Data ──────────────────────────────────────
            if not df.empty:
                df.to_excel(writer, sheet_name="Attendance", index=False)
                ws = writer.sheets["Attendance"]

                # Auto-fit column widths
                for col in ws.columns:
                    max_len = max(len(str(cell.value or "")) for cell in col)
                    ws.column_dimensions[col[0].column_letter].width = max_len + 4

            # ── Sheet 2: Summary ──────────────────────────────────────────────
            summary_df = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
            summary_df.to_excel(writer, sheet_name="Summary", index=False)

    def get_attendance_dataframe(self, date_str: str = None) -> pd.DataFrame:
        """Return today's attendance as a DataFrame (used by Streamlit dashboard)."""
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")
        return self._fetch_attendance_df(date_str, date_str)
