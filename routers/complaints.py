"""Complaint routes for end-users."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime, timezone

from database import get_db
import models, schemas, auth as auth_utils
from ml_service import classify_complaint, get_resolution_advice

router = APIRouter(prefix="/api/complaints", tags=["Complaints"])


def _generate_id(db: Session) -> str:
    count = db.query(models.Complaint).count()
    return f"CMP{str(count + 1).zfill(5)}"


@router.post("/", response_model=schemas.ComplaintOut, status_code=201)
def submit_complaint(
    data: schemas.ComplaintCreate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth_utils.get_current_user),
):
    if not data.complaint_text.strip():
        raise HTTPException(status_code=400, detail="Complaint text cannot be empty")

    category, priority = classify_complaint(data.complaint_text)
    resolution_note = get_resolution_advice(category, priority, data.complaint_text)

    complaint = models.Complaint(
        complaint_id=_generate_id(db),
        user_id=current_user.id,
        complaint_text=data.complaint_text,
        category=category,
        priority=priority,
        status="Open",
        resolution_note=resolution_note,
        channel=data.channel or "Web Form",
        sla_breached=False,
    )
    db.add(complaint)
    db.commit()
    db.refresh(complaint)
    return complaint


@router.get("/my", response_model=schemas.ComplaintListOut)
def get_my_complaints(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth_utils.get_current_user),
):
    query = db.query(models.Complaint).filter(models.Complaint.user_id == current_user.id)
    total = query.count()
    items = query.order_by(models.Complaint.created_at.desc()).offset(skip).limit(limit).all()
    return {"total": total, "items": items}


@router.get("/{complaint_id}", response_model=schemas.ComplaintOut)
def get_complaint(
    complaint_id: str,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth_utils.get_current_user),
):
    c = db.query(models.Complaint).filter(models.Complaint.complaint_id == complaint_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if c.user_id != current_user.id and current_user.role not in ("admin", "employee"):
        raise HTTPException(status_code=403, detail="Access denied")
    return c


@router.post("/{complaint_id}/rate", response_model=schemas.ComplaintOut)
def rate_complaint(
    complaint_id: str,
    data: schemas.ComplaintRate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(auth_utils.get_current_user),
):
    """User rates a resolved complaint 1–5 stars."""
    if not 1 <= data.rating <= 5:
        raise HTTPException(status_code=400, detail="Rating must be between 1 and 5")

    c = db.query(models.Complaint).filter(models.Complaint.complaint_id == complaint_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if c.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You can only rate your own complaints")
    if c.status != "Resolved":
        raise HTTPException(status_code=400, detail="Only resolved complaints can be rated")
    if c.satisfaction_rating is not None:
        raise HTTPException(status_code=400, detail="You have already rated this complaint")

    c.satisfaction_rating = data.rating
    db.commit()
    db.refresh(c)
    return c
