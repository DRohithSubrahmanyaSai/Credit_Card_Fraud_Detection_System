import os
from datetime import datetime
from typing import Dict, Any, List, Optional
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    f"sqlite:///{os.path.abspath(os.path.join('outputs', 'fraud_detection.db'))}"
)

# Fix Heroku postgres:// schema if applicable
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class TransactionAuditLog(Base):
    """
    SQLAlchemy model storing prediction logs, transaction metadata, and risk scores.
    """
    __tablename__ = "transaction_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    amount = Column(Float, nullable=False)
    time_offset = Column(Float, nullable=False)
    verdict = Column(String(20), nullable=False)
    risk_level = Column(String(20), nullable=False)
    fraud_probability = Column(Float, nullable=False)
    threshold_used = Column(Float, nullable=False)
    prediction_class = Column(Integer, nullable=False)
    raw_payload = Column(JSON, nullable=True)


def init_db():
    """Creates database tables if they do not exist."""
    os.makedirs(os.path.join("outputs"), exist_ok=True)
    Base.metadata.create_all(bind=engine)


def log_prediction(prediction_result: Dict[str, Any], payload: Optional[Dict[str, Any]] = None) -> int:
    """
    Persists a single prediction record into the audit log database.
    """
    init_db()
    db = SessionLocal()
    try:
        log_entry = TransactionAuditLog(
            timestamp=datetime.utcnow(),
            amount=prediction_result.get("amount", 0.0),
            time_offset=prediction_result.get("time", 0.0),
            verdict=prediction_result.get("verdict", "UNKNOWN"),
            risk_level=prediction_result.get("risk_level", "UNKNOWN"),
            fraud_probability=prediction_result.get("fraud_probability", 0.0),
            threshold_used=prediction_result.get("threshold_used", 0.5),
            prediction_class=prediction_result.get("prediction", 0),
            raw_payload=payload
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        return log_entry.id
    except Exception as e:
        db.rollback()
        print(f"[Database Error] Failed to log prediction: {e}")
        return -1
    finally:
        db.close()


def get_recent_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Queries recent prediction audit logs.
    """
    init_db()
    db = SessionLocal()
    try:
        logs = db.query(TransactionAuditLog).order_by(TransactionAuditLog.timestamp.desc()).limit(limit).all()
        return [
            {
                "id": log.id,
                "timestamp": log.timestamp.isoformat(),
                "amount": log.amount,
                "time_offset": log.time_offset,
                "verdict": log.verdict,
                "risk_level": log.risk_level,
                "fraud_probability": log.fraud_probability,
                "prediction_class": log.prediction_class
            }
            for log in logs
        ]
    finally:
        db.close()
