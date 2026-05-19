"""Admin routes: complaints, SLA, analytics, CSV export, user management."""

import csv
import io
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Optional, List

from database import get_db
import models, schemas, auth as auth_utils

router = APIRouter(prefix="/api/admin", tags=["Admin"])


# ── All Complaints ─────────────────────────────────────────────────────────────
@router.get("/complaints", response_model=schemas.ComplaintListOut)
def list_all_complaints(
    skip: int = 0,
    limit: int = 20,
    status: Optional[str] = None,
    priority: Optional[str] = None,
    category: Optional[str] = None,
    sla_breached: Optional[bool] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    query = db.query(models.Complaint)
    if status:
        query = query.filter(models.Complaint.status == status)
    if priority:
        query = query.filter(models.Complaint.priority == priority)
    if category:
        query = query.filter(models.Complaint.category == category)
    if sla_breached is not None:
        query = query.filter(models.Complaint.sla_breached == sla_breached)
    if search:
        query = query.filter(models.Complaint.complaint_text.contains(search))
    total = query.count()
    items = query.order_by(
        models.Complaint.sla_breached.desc(),
        models.Complaint.created_at.desc()
    ).offset(skip).limit(limit).all()
    return {"total": total, "items": items}


# ── Update Complaint ──────────────────────────────────────────────────────────
@router.patch("/complaints/{complaint_id}", response_model=schemas.ComplaintOut)
def update_complaint(
    complaint_id: str,
    data: schemas.ComplaintUpdate,
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    c = db.query(models.Complaint).filter(models.Complaint.complaint_id == complaint_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Complaint not found")

    if data.status is not None:
        c.status = data.status
        if data.status == "Resolved":
            c.resolved_at = datetime.now(timezone.utc)
            c.sla_breached = False  # clear breach on resolve
    if data.priority is not None:
        c.priority = data.priority
    if data.resolution_note is not None:
        c.resolution_note = data.resolution_note
    if data.internal_note is not None:
        c.internal_note = data.internal_note

    db.commit()
    db.refresh(c)
    return c


# ── Manual SLA Check ──────────────────────────────────────────────────────────
@router.post("/sla/check")
def run_sla_check(
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    """Manually trigger SLA check — auto-runs in background every hour."""
    from main import check_sla_breaches
    escalated, breached = check_sla_breaches(db)
    return {"message": f"SLA check done. {breached} breached, {escalated} auto-escalated."}


# ── Analytics ─────────────────────────────────────────────────────────────────
@router.get("/analytics", response_model=schemas.AnalyticsSummary)
def get_analytics(
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    total = db.query(models.Complaint).count()

    def count_by(field, value):
        return db.query(models.Complaint).filter(field == value).count()

    cat_rows = (
        db.query(models.Complaint.category, func.count(models.Complaint.id))
        .group_by(models.Complaint.category)
        .all()
    )
    category_breakdown = {row[0] or "Unknown": row[1] for row in cat_rows}

    # Average satisfaction rating
    avg_row = db.query(func.avg(models.Complaint.satisfaction_rating)).filter(
        models.Complaint.satisfaction_rating.isnot(None)
    ).scalar()
    avg_satisfaction = round(float(avg_row), 2) if avg_row else None

    recent = (
        db.query(models.Complaint)
        .order_by(models.Complaint.created_at.desc())
        .limit(10)
        .all()
    )

    return {
        "total_complaints": total,
        "open_count": count_by(models.Complaint.status, "Open"),
        "in_progress_count": count_by(models.Complaint.status, "In Progress"),
        "escalated_count": count_by(models.Complaint.status, "Escalated"),
        "resolved_count": count_by(models.Complaint.status, "Resolved"),
        "critical_priority": count_by(models.Complaint.priority, "Critical"),
        "high_priority": count_by(models.Complaint.priority, "High"),
        "medium_priority": count_by(models.Complaint.priority, "Medium"),
        "low_priority": count_by(models.Complaint.priority, "Low"),
        "sla_breached_count": count_by(models.Complaint.sla_breached, True),
        "avg_satisfaction": avg_satisfaction,
        "category_breakdown": category_breakdown,
        "recent_complaints": recent,
    }


# ── Export CSV ────────────────────────────────────────────────────────────────
@router.get("/export")
def export_complaints_csv(
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    """Download all complaints as a CSV file."""
    complaints = db.query(models.Complaint).order_by(models.Complaint.created_at.desc()).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Complaint ID", "User", "Email", "Category", "Priority", "Status",
        "SLA Breached", "Satisfaction Rating", "Channel",
        "Complaint Text", "Resolution Note", "Created At", "Resolved At"
    ])
    for c in complaints:
        writer.writerow([
            c.complaint_id,
            c.owner.name if c.owner else "",
            c.owner.email if c.owner else "",
            c.category or "",
            c.priority,
            c.status,
            "Yes" if c.sla_breached else "No",
            c.satisfaction_rating or "",
            c.channel or "",
            c.complaint_text,
            c.resolution_note or "",
            c.created_at.strftime("%Y-%m-%d %H:%M") if c.created_at else "",
            c.resolved_at.strftime("%Y-%m-%d %H:%M") if c.resolved_at else "",
        ])

    output.seek(0)
    filename = f"complaints_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# ── User Management ───────────────────────────────────────────────────────────
@router.get("/users", response_model=List[schemas.UserOut])
def list_users(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    return db.query(models.User).offset(skip).limit(limit).all()


@router.patch("/users/{user_id}/toggle", response_model=schemas.UserOut)
def toggle_user(
    user_id: int,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth_utils.require_admin),
):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot disable your own account")
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.is_active = not user.is_active
    db.commit()
    db.refresh(user)
    return user


@router.patch("/users/{user_id}/role", response_model=schemas.UserOut)
def change_role(
    user_id: int,
    role: str = Query(..., pattern="^(user|admin|employee)$"),
    db: Session = Depends(get_db),
    _: models.User = Depends(auth_utils.require_admin),
):
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.role = role
    db.commit()
    db.refresh(user)
    return user
