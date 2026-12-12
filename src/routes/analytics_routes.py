"""
Analytics API Routes for AI Receptionist.

Provides comprehensive analytics on:
- Conversation volume (Voice vs Chat channel breakdown)
- Sentiment and Emotion distribution
- Intent frequency and resolution rates
- Conversion metrics (Appointments booked, callbacks requested, handoffs)
- Paginated conversation session logs
"""

import logging
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, distinct, case, or_

from src.config.database import get_central_db, get_db
from src.middleware.auth_middleware import get_optional_current_user, resolve_tenant_org_id
from src.models.conversation_message import ConversationMessage
from src.models.call_log import CallLog
from src.models.appointment import Appointment
from src.models.staff import Staff
from src.models.tenant_database import TenantDatabase
from src.models.user import User
from src.services.tenant_db_service import get_tenant_db_for_org

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Conversation & Receptionist Analytics"])


def _resolve_analytics_db(
    organization_id: Optional[int],
    central_db: Session,
    current_user: Optional[User],
) -> tuple[int, Session, bool, bool]:
    """
    Resolve (effective_org_id, target_db, should_close_db, is_isolated_tenant_db).
    """
    org_id = resolve_tenant_org_id(current_user, organization_id) if current_user else int(organization_id or 1)
    reg = central_db.query(TenantDatabase).filter(TenantDatabase.organization_id == org_id).first()
    if reg is not None:
        return org_id, get_tenant_db_for_org(org_id, central_db=central_db), True, True
    return org_id, central_db, False, False


def _scope_messages_to_org(query, target_db: Session, org_id: int, is_isolated_tenant_db: bool):
    """Ensure ConversationMessage queries only include records owned by `org_id`."""
    if is_isolated_tenant_db:
        return query
    appt_ids = [
        r[0]
        for r in target_db.query(Appointment.id).filter(Appointment.organization_id == org_id).all()
    ]
    call_sids = [
        str(r[0])
        for r in target_db.query(CallLog.call_sid).filter(
            CallLog.organization_id == org_id, CallLog.call_sid.isnot(None)
        ).all()
        if r[0]
    ]
    allowed_sids = set(call_sids) | {f"sip_session_{sid}" for sid in call_sids}
    staff_ids = [
        r[0]
        for r in target_db.query(Staff.id).filter(Staff.organization_id == org_id).all()
    ]
    clauses = []
    if appt_ids:
        clauses.append(ConversationMessage.appointment_id.in_(appt_ids))
    if allowed_sids:
        clauses.append(ConversationMessage.session_id.in_(list(allowed_sids)))
    if staff_ids:
        clauses.append(ConversationMessage.doctor_id.in_(staff_ids))
    if not clauses:
        return query.filter(ConversationMessage.id == -1)
    return query.filter(or_(*clauses))


@router.get("/overview")
def get_analytics_overview(
    organization_id: Optional[int] = None,
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """
    Returns executive overview metrics scoped to the organization:
    - Total sessions (Voice vs Chat)
    - Total messages
    - Sentiment distribution (Positive / Neutral / Negative)
    - Appointments booked & conversion rate
    - Callbacks and human handoffs requested
    """
    org_id, target_db, should_close, is_isolated = _resolve_analytics_db(organization_id, db, current_user)
    cutoff = datetime.utcnow() - timedelta(days=days)

    try:
        # 1. Total Messages and Channel Breakdown
        msg_query = _scope_messages_to_org(
            target_db.query(ConversationMessage).filter(ConversationMessage.created_at >= cutoff),
            target_db,
            org_id,
            is_isolated,
        )

        total_messages = msg_query.count()

        # Distinct sessions count by channel
        sessions_by_channel = (
            _scope_messages_to_org(
                target_db.query(
                    ConversationMessage.channel,
                    func.count(distinct(ConversationMessage.session_id)).label("session_count")
                ).filter(ConversationMessage.created_at >= cutoff),
                target_db,
                org_id,
                is_isolated,
            )
            .group_by(ConversationMessage.channel)
            .all()
        )

        voice_sessions = 0
        chat_sessions = 0
        for row in sessions_by_channel:
            ch = (row[0] or "chat").lower()
            if "voice" in ch or "sip" in ch or "twilio" in ch:
                voice_sessions += row[1]
            else:
                chat_sessions += row[1]

        total_sessions = voice_sessions + chat_sessions

        # 2. Sentiment Breakdown
        sentiment_counts = (
            _scope_messages_to_org(
                target_db.query(
                    ConversationMessage.sentiment,
                    func.count(ConversationMessage.id)
                ).filter(
                    ConversationMessage.created_at >= cutoff,
                    ConversationMessage.sentiment.isnot(None)
                ),
                target_db,
                org_id,
                is_isolated,
            )
            .group_by(ConversationMessage.sentiment)
            .all()
        )

        sentiments = {"Positive": 0, "Neutral": 0, "Negative": 0}
        for s_name, count in sentiment_counts:
            if s_name in sentiments:
                sentiments[s_name] = count
            elif s_name:
                sentiments["Neutral"] += count

        # 3. Appointments Booked (from conversation confirmed flags + appointment table)
        confirmed_in_chat = (
            _scope_messages_to_org(
                target_db.query(func.count(distinct(ConversationMessage.appointment_id))).filter(
                    ConversationMessage.created_at >= cutoff,
                    ConversationMessage.booking_confirmed == True,
                    ConversationMessage.appointment_id.isnot(None)
                ),
                target_db,
                org_id,
                is_isolated,
            )
            .scalar() or 0
        )

        total_appointments = (
            target_db.query(func.count(Appointment.id))
            .filter(
                Appointment.organization_id == org_id,
                Appointment.created_at >= cutoff
            )
            .scalar() or 0
        )

        # 4. Handoffs and Callbacks
        handoffs_count = (
            _scope_messages_to_org(
                target_db.query(func.count(distinct(ConversationMessage.session_id))).filter(
                    ConversationMessage.created_at >= cutoff,
                    ConversationMessage.intent.in_(["transfer request", "human_handoff", "human_transfer"])
                ),
                target_db,
                org_id,
                is_isolated,
            )
            .scalar() or 0
        )

        callbacks_count = (
            _scope_messages_to_org(
                target_db.query(func.count(distinct(ConversationMessage.session_id))).filter(
                    ConversationMessage.created_at >= cutoff,
                    ConversationMessage.intent == "callback"
                ),
                target_db,
                org_id,
                is_isolated,
            )
            .scalar() or 0
        )

        return {
            "period_days": days,
            "total_sessions": total_sessions,
            "voice_sessions": voice_sessions,
            "chat_sessions": chat_sessions,
            "total_messages": total_messages,
            "sentiment_distribution": sentiments,
            "appointments_booked": max(confirmed_in_chat, total_appointments),
            "handoffs_requested": handoffs_count,
            "callbacks_requested": callbacks_count,
            "conversion_rate_pct": round((max(confirmed_in_chat, total_appointments) / max(1, total_sessions)) * 100, 1)
        }
    finally:
        if should_close:
            target_db.close()


@router.get("/intents")
def get_top_intents(
    organization_id: Optional[int] = None,
    limit: int = Query(10, ge=1, le=50),
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """Returns the most frequently triggered intents with their counts."""
    org_id, target_db, should_close, is_isolated = _resolve_analytics_db(organization_id, db, current_user)
    cutoff = datetime.utcnow() - timedelta(days=days)

    try:
        results = (
            _scope_messages_to_org(
                target_db.query(
                    ConversationMessage.intent,
                    func.count(ConversationMessage.id).label("count")
                ).filter(
                    ConversationMessage.created_at >= cutoff,
                    ConversationMessage.intent.isnot(None),
                    ConversationMessage.intent != ""
                ),
                target_db,
                org_id,
                is_isolated,
            )
            .group_by(ConversationMessage.intent)
            .order_by(func.count(ConversationMessage.id).desc())
            .limit(limit)
            .all()
        )

        return [{"intent": r[0], "count": r[1]} for r in results]
    finally:
        if should_close:
            target_db.close()


@router.get("/conversations")
def get_conversations_list(
    organization_id: Optional[int] = None,
    channel: Optional[str] = None,
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """
    Returns aggregated conversation sessions with turn count, dominant intent,
    sentiment, latest message snippet, and timestamps.
    """
    org_id, target_db, should_close, is_isolated = _resolve_analytics_db(organization_id, db, current_user)
    try:
        subq = _scope_messages_to_org(
            target_db.query(
                ConversationMessage.session_id,
                func.max(ConversationMessage.channel).label("channel"),
                func.count(ConversationMessage.id).label("message_count"),
                func.max(ConversationMessage.sentiment).label("sentiment"),
                func.max(ConversationMessage.created_at).label("last_activity"),
                func.min(ConversationMessage.created_at).label("started_at")
            ),
            target_db,
            org_id,
            is_isolated,
        ).group_by(ConversationMessage.session_id)

        if channel:
            subq = subq.filter(ConversationMessage.channel == channel)

        subq = subq.order_by(func.max(ConversationMessage.created_at).desc()).limit(limit).offset(offset).all()

        sessions_data = []
        for row in subq:
            sess_id = row[0]
            last_msg = (
                target_db.query(ConversationMessage)
                .filter(ConversationMessage.session_id == sess_id)
                .order_by(ConversationMessage.created_at.desc())
                .first()
            )
            primary_intent = last_msg.intent if last_msg else "general"

            sessions_data.append({
                "session_id": sess_id,
                "channel": row[1] or "chat",
                "message_count": row[2],
                "sentiment": row[3] or "Neutral",
                "primary_intent": primary_intent,
                "last_message": last_msg.message if last_msg else "",
                "started_at": row[5].isoformat() if row[5] else None,
                "last_activity": row[4].isoformat() if row[4] else None,
            })

        return {
            "total": len(sessions_data),
            "limit": limit,
            "offset": offset,
            "conversations": sessions_data
        }
    finally:
        if should_close:
            target_db.close()
