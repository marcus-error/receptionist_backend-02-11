from typing import List, Optional
from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.models.call_log import CallLog, CallType
from src.services.call_service import CallService
from src.validators.call_validator import CallLogCreate, CallLogOut


from src.middleware.auth_middleware import get_current_user, get_tenant_db, resolve_tenant_org_id
from src.models.user import User


class CallNoteRequest(BaseModel):
    note: str


def _get_target_org_id(user: User, requested_org_id: Optional[int] = None) -> int:
    return resolve_tenant_org_id(user, requested_org_id)


def list_calls(
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> List[CallLogOut]:
    org_id = _get_target_org_id(current_user, organization_id)
    return CallService(db).list_calls(organization_id=org_id)


def get_latest_call(
    call_type: Optional[CallType] = Query(None),
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> Optional[CallLogOut]:
    org_id = _get_target_org_id(current_user, organization_id)
    return CallService(db).get_latest_call(call_type, organization_id=org_id)


def create_call(
    payload: CallLogCreate,
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_tenant_db)
) -> CallLogOut:
    org_id = _get_target_org_id(current_user, organization_id)
    return CallService(db).create_call(payload, organization_id=org_id)


def get_active_call_for_org(
    call_type: Optional[CallType] = Query(None),
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_tenant_db),
) -> Optional[dict]:
    """
    Recover the currently active SIP call session for the authenticated organization
    (used on page refresh / WebSocket reconnect so timer and conversation never reset).
    """
    org_id = _get_target_org_id(current_user, organization_id)
    from src.services.sip_call_handler import get_all_active_calls

    target_type = call_type.value if call_type else None
    sessions = get_all_active_calls()
    matching = None
    for s in sessions.values():
        s_org = getattr(s, "organization_id", None)
        if current_user.role != "super_admin" or organization_id is not None:
            if s_org != org_id:
                continue
        if target_type and getattr(s.call_type, "value", str(s.call_type)) != target_type:
            continue
        matching = s
        break

    if matching:
        answered_dt = getattr(matching, "answered_at", None)
        start_ms = int(answered_dt.timestamp() * 1000) if answered_dt else None
        return {
            "id": getattr(matching, "db_call_id", None) or matching.call_sid,
            "db_call_id": getattr(matching, "db_call_id", None),
            "call_sid": matching.call_sid,
            "organization_id": getattr(matching, "organization_id", org_id),
            "caller_phone": matching.caller_phone,
            "caller_name": matching.caller_name,
            "call_type": getattr(matching.call_type, "value", "Inbound"),
            "status": "on-hold" if getattr(matching, "is_on_hold", False) else "in-progress",
            "answered_at": answered_dt.isoformat() if answered_dt else None,
            "start_time": start_ms,
            "created_at": answered_dt.isoformat() if answered_dt else None,
            "is_on_hold": bool(getattr(matching, "is_on_hold", False)),
            "is_muted": bool(getattr(matching, "is_muted", False)),
            "messages": list(getattr(matching, "_messages", []) or []),
            "intent": getattr(matching, "last_intent", None),
            "emotion": getattr(matching, "last_emotion", None),
            "language": getattr(matching, "conversation_language", None),
            "rag_source": getattr(matching, "last_rag_source", None),
        }

    # Fallback: check if DB has an active in-progress call for this org
    active_db = (
        db.query(CallLog)
        .filter(
            CallLog.organization_id == org_id,
            CallLog.status.in_(["in-progress", "answered", "ringing", "on-hold"]),
        )
        .order_by(CallLog.id.desc())
        .first()
    )
    if not active_db:
        return None
    ans = active_db.answered_at or active_db.created_at
    return {
        "id": active_db.id,
        "db_call_id": active_db.id,
        "call_sid": active_db.call_sid,
        "organization_id": active_db.organization_id,
        "caller_phone": active_db.caller_phone,
        "caller_name": active_db.caller_name,
        "call_type": active_db.call_type.value if hasattr(active_db.call_type, "value") else str(active_db.call_type),
        "status": active_db.status,
        "answered_at": ans.isoformat() if ans else None,
        "start_time": int(ans.timestamp() * 1000) if ans else None,
        "created_at": active_db.created_at.isoformat() if active_db.created_at else None,
        "is_on_hold": active_db.status == "on-hold",
        "is_muted": False,
        "messages": active_db.messages,
        "intent": active_db.intent,
        "emotion": active_db.emotion,
        "language": active_db.language,
        "rag_source": active_db.rag_source,
    }


def save_call_note(
    call_id: str,
    payload: CallNoteRequest,
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_tenant_db),
) -> dict:
    org_id = _get_target_org_id(current_user, organization_id)
    query = db.query(CallLog).filter(CallLog.organization_id == org_id)
    if call_id.isdigit():
        call = query.filter((CallLog.id == int(call_id)) | (CallLog.call_sid == call_id)).first()
    else:
        call = query.filter(CallLog.call_sid == call_id).first()
    if not call:
        raise HTTPException(status_code=404, detail="Call record not found")
    existing = (call.notes or "").strip()
    new_note = payload.note.strip()
    call.notes = f"{existing}\n{new_note}".strip() if existing else new_note
    db.commit()
    db.refresh(call)
    return {"status": "success", "call_id": call.id, "notes": call.notes}


def toggle_call_hold(
    call_id: str,
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
) -> dict:
    org_id = _get_target_org_id(current_user, organization_id)
    from src.services.sip_call_handler import get_active_call
    session = get_active_call(call_id)
    if not session:
        raise HTTPException(status_code=404, detail="Active call session not found")
    if getattr(session, "organization_id", None) != org_id and current_user.role != "super_admin":
        raise HTTPException(status_code=403, detail="Forbidden: cross-tenant call access denied")
    session.is_on_hold = not bool(getattr(session, "is_on_hold", False))
    return {"status": "success", "call_sid": session.call_sid, "is_on_hold": session.is_on_hold}


def toggle_call_mute(
    call_id: str,
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
) -> dict:
    org_id = _get_target_org_id(current_user, organization_id)
    from src.services.sip_call_handler import get_active_call
    session = get_active_call(call_id)
    if not session:
        raise HTTPException(status_code=404, detail="Active call session not found")
    if getattr(session, "organization_id", None) != org_id and current_user.role != "super_admin":
        raise HTTPException(status_code=403, detail="Forbidden: cross-tenant call access denied")
    session.is_muted = not bool(getattr(session, "is_muted", False))
    return {"status": "success", "call_sid": session.call_sid, "is_muted": session.is_muted}
