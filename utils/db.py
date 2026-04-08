"""
utils/db.py - Database setup and ORM models using SQLAlchemy
Tables: persons, attendance_logs
"""

from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String,
    DateTime, Boolean, Text, Float
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session
from config import DATABASE_PATH
from utils.logger import logger


# ─── SQLAlchemy Setup ─────────────────────────────────────────────────────────

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


# ─── ORM Models ───────────────────────────────────────────────────────────────

class Person(Base):
    """Registered persons whose faces are stored in the dataset."""
    __tablename__ = "persons"

    id          = Column(Integer, primary_key=True, index=True)
    name        = Column(String(100), unique=True, nullable=False)
    employee_id = Column(String(50), unique=True, nullable=True)
    email       = Column(String(150), nullable=True)
    department  = Column(String(100), nullable=True)
    is_active   = Column(Boolean, default=True)
    registered_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<Person(name={self.name}, emp_id={self.employee_id})>"


class AttendanceLog(Base):
    """Attendance event recorded each time a face is recognized."""
    __tablename__ = "attendance_logs"

    id          = Column(Integer, primary_key=True, index=True)
    person_name = Column(String(100), nullable=False, index=True)
    timestamp   = Column(DateTime, default=datetime.utcnow, index=True)
    date        = Column(String(10), nullable=False)   # "YYYY-MM-DD" for easy filtering
    status      = Column(String(20), default="Present")  # Present / Late / Unknown
    confidence  = Column(Float, nullable=True)           # Recognition confidence score
    notes       = Column(Text, nullable=True)


class UnknownAlert(Base):
    """Logs every time an unrecognized face is detected."""
    __tablename__ = "unknown_alerts"

    id          = Column(Integer, primary_key=True, index=True)
    timestamp   = Column(DateTime, default=datetime.utcnow)
    snapshot_path = Column(String(255), nullable=True)   # Path to saved face image
    alerted     = Column(Boolean, default=False)         # Whether email was sent


# ─── Helper Functions ─────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized at: {}", DATABASE_PATH)


def get_session() -> Session:
    """Return a new database session. Caller is responsible for closing it."""
    return SessionLocal()


def get_all_persons(session: Session) -> list[Person]:
    """Fetch all active registered persons."""
    return session.query(Person).filter(Person.is_active == True).all()


def add_person(session: Session, name: str, employee_id: str = None,
               email: str = None, department: str = None) -> Person:
    """Register a new person in the database."""
    person = Person(name=name, employee_id=employee_id,
                    email=email, department=department)
    session.add(person)
    session.commit()
    session.refresh(person)
    logger.info("New person registered: {}", name)
    return person


def log_attendance(session: Session, person_name: str, confidence: float,
                   status: str = "Present") -> AttendanceLog:
    """Insert a new attendance record."""
    today = datetime.now().strftime("%Y-%m-%d")
    record = AttendanceLog(
        person_name=person_name,
        date=today,
        status=status,
        confidence=confidence,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def log_unknown_alert(session: Session, snapshot_path: str = None) -> UnknownAlert:
    """Record an unknown face detection event."""
    alert = UnknownAlert(snapshot_path=snapshot_path)
    session.add(alert)
    session.commit()
    return alert


def get_today_attendance(session: Session) -> list[AttendanceLog]:
    """Return all attendance records for today."""
    today = datetime.now().strftime("%Y-%m-%d")
    return session.query(AttendanceLog).filter(AttendanceLog.date == today).all()
