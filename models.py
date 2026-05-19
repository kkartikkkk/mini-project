"""SQLAlchemy ORM models."""

from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean, Float
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database import Base
import enum


class UserRole(str, enum.Enum):
    user = "user"
    admin = "admin"
    employee = "employee"


class ComplaintStatus(str, enum.Enum):
    Open = "Open"
    In_Progress = "In Progress"
    Escalated = "Escalated"
    Resolved = "Resolved"


class ComplaintPriority(str, enum.Enum):
    Low = "Low"
    Medium = "Medium"
    High = "High"
    Critical = "Critical"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    email = Column(String(200), unique=True, index=True, nullable=False)
    hashed_password = Column(String(200), nullable=False)
    role = Column(String(20), default="user", nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    complaints = relationship("Complaint", back_populates="owner")


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(String(20), unique=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    complaint_text = Column(Text, nullable=False)
    cleaned_text = Column(Text, nullable=True)
    category = Column(String(80), nullable=True)
    priority = Column(String(20), default="Medium")
    status = Column(String(30), default="Open")
    resolution_note = Column(Text, nullable=True)
    internal_note = Column(Text, nullable=True)        # Admin-only private note
    channel = Column(String(40), default="Web Form")
    sla_breached = Column(Boolean, default=False)       # True if open > 3 days
    satisfaction_rating = Column(Integer, nullable=True)  # 1–5 stars from user
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    owner = relationship("User", back_populates="complaints")
