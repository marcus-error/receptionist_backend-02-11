from typing import Optional
from fastapi import Depends, Query
from sqlalchemy import or_, desc
from sqlalchemy.orm import Session

from src.config.database import get_central_db, get_db
from src.middleware.auth_middleware import get_current_user, get_tenant_db
from src.models.appointment import Appointment
from src.models.call_log import CallLog
from src.models.user import User
from src.services.dashboard_service import DashboardService


def _get_org_id(user: Optional[User]) -> Optional[int]:
    if not user:
        return 1
    if user.role == "super_admin" and user.organization_id is None:
        return None
    return user.organization_id


def get_stats(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> dict:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_stats(organization_id=org_id)


def get_recent_calls(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> list:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_recent_calls(organization_id=org_id)


def get_status(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> dict:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_status(organization_id=org_id)


def get_insights(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> dict:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_insights(organization_id=org_id)


def get_overview(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> dict:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_overview(organization_id=org_id)


def get_upcoming_schedule(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> list:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_upcoming_schedule(organization_id=org_id)


def get_leads_summary(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> list:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_leads_summary(organization_id=org_id)


def get_staff_performance(
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> list:
    org_id = _get_org_id(current_user)
    return DashboardService(db).get_staff_performance(organization_id=org_id)


def search_dashboard(
    q: str = Query("", max_length=120),
    limit: int = Query(5, ge=1, le=20),
    current_user: User = Depends(get_current_user),
    tenant_db: Session = Depends(get_tenant_db),
    central_db: Session = Depends(get_central_db),
) -> dict:
    """
    Search calls, appointments, and users strictly within the authenticated user's organization.
    """
    term = (q or "").strip()
    if not term:
        return {"query": "", "calls": [], "appointments": [], "users": [], "total": 0}

    like_term = f"%{term}%"
    org_id = _get_org_id(current_user)
    is_super = current_user.role == "super_admin" and org_id is None

    # 1. Calls (caller name & phone number)
    calls_q = tenant_db.query(CallLog).filter(
        or_(
            CallLog.caller_name.ilike(like_term),
            CallLog.caller_phone.ilike(like_term),
        )
    )
    if not is_super:
        calls_q = calls_q.filter(CallLog.organization_id == org_id)
    calls = calls_q.order_by(desc(CallLog.id)).limit(limit).all()

    # 2. Appointments (customer name & appointment details)
    appts_q = tenant_db.query(Appointment).filter(
        or_(
            Appointment.customer.ilike(like_term),
            Appointment.phone.ilike(like_term),
            Appointment.department.ilike(like_term),
            Appointment.staff.ilike(like_term),
            Appointment.service.ilike(like_term),
            Appointment.appointment_date.ilike(like_term),
            Appointment.appointment_time.ilike(like_term),
        )
    )
    if not is_super:
        appts_q = appts_q.filter(Appointment.organization_id == org_id)
    appts = appts_q.order_by(desc(Appointment.id)).limit(limit).all()

    # 3. Users (name & email)
    users_q = central_db.query(User).filter(
        or_(
            User.name.ilike(like_term),
            User.email.ilike(like_term),
        )
    )
    if not is_super:
        users_q = users_q.filter(User.organization_id == org_id)
    users = users_q.order_by(desc(User.id)).limit(limit).all()

    call_route = "/super-admin/calls" if current_user.role == "super_admin" else "/admin/live-calls"
    user_route = "/super-admin/admins" if current_user.role == "super_admin" else "/admin/user-management"

    call_results = [
        {
            "type": "call",
            "id": c.id,
            "title": c.caller_name or c.caller_phone or "Unknown Caller",
            "subtitle": f"{c.caller_phone or ''} • {c.status or 'completed'}",
            "route": call_route,
        }
        for c in calls
    ]
    appt_results = [
        {
            "type": "appointment",
            "id": a.id,
            "title": a.customer or "Appointment",
            "subtitle": f"{a.appointment_date or ''} {a.appointment_time or ''} • {a.department or a.service or ''}".strip(" •"),
            "route": "/admin/appointments",
        }
        for a in appts
    ]
    user_results = [
        {
            "type": "user",
            "id": u.id,
            "title": u.name or u.email,
            "subtitle": f"{u.email} • {u.role}",
            "route": user_route,
        }
        for u in users
    ]

    total = len(call_results) + len(appt_results) + len(user_results)
    return {
        "query": term,
        "calls": call_results,
        "appointments": appt_results,
        "users": user_results,
        "total": total,
    }

