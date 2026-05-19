"""
Smart Complaint Handling System — FastAPI Backend
=================================================
Run:  python -m uvicorn main:app --port 8000
Docs: http://localhost:8000/docs
"""

import asyncio
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database import engine, Base, SessionLocal
import models  # noqa: F401
from routers import auth_router, complaints, admin

SLA_DAYS = 3  # Breach threshold


def check_sla_breaches(db):
    """
    Mark complaints as sla_breached if open/in-progress for > SLA_DAYS.
    Auto-escalate Critical/High breached complaints.
    Returns (escalated_count, breached_count).
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=SLA_DAYS)
    unresolved = db.query(models.Complaint).filter(
        models.Complaint.status.in_(["Open", "In Progress"]),
        models.Complaint.created_at <= cutoff,
    ).all()

    breached = 0
    escalated = 0
    for c in unresolved:
        if not c.sla_breached:
            c.sla_breached = True
            breached += 1
        # Auto-escalate High/Critical that are breached and still Open
        if c.status == "Open" and c.priority in ("Critical", "High"):
            c.status = "Escalated"
            c.resolution_note = (c.resolution_note or "") + \
                f"\n[AUTO-ESCALATED] SLA of {SLA_DAYS} days breached on " \
                f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC."
            escalated += 1

    if breached or escalated:
        db.commit()
        print(f"[SLA Scheduler] {breached} breached, {escalated} auto-escalated.")
    return escalated, breached


async def sla_scheduler():
    """Run SLA check every hour in the background."""
    while True:
        await asyncio.sleep(3600)  # every 1 hour
        db = SessionLocal()
        try:
            check_sla_breaches(db)
        except Exception as e:
            print(f"[SLA Scheduler] Error: {e}")
        finally:
            db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    print("Database tables created/verified ✓")
    # Run SLA check once on startup
    db = SessionLocal()
    try:
        check_sla_breaches(db)
    finally:
        db.close()
    # Start background scheduler
    task = asyncio.create_task(sla_scheduler())
    print(f"SLA scheduler started (threshold: {SLA_DAYS} days) ✓")
    yield
    task.cancel()


app = FastAPI(
    title="Smart Complaint Handling System",
    description="E-Commerce complaint management with NLP-powered classification",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(complaints.router)
app.include_router(admin.router)


@app.get("/", tags=["Health"])
def root():
    return {"message": "Smart Complaint Handling System API v2", "status": "running"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "sla_days": SLA_DAYS}
