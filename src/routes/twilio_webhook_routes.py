import base64
import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from typing import Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from src.config.database import get_central_db
from src.config.env import settings
from src.models.call_log import CallLog, CallType
from src.models.tenant_database import TenantDatabase
from src.models.twilio_config import TwilioConfig
from src.services.call_service import CallService
from src.services.tenant_db_service import tenant_db_manager
from src.sockets.socket_manager import emit_to_tenant
from src.utils.security import decrypt_secret

router = APIRouter(prefix="/webhooks/twilio", tags=["Twilio Webhooks"])


def _iso_now():
    return datetime.now(timezone.utc).isoformat()


def compute_twilio_signature(url: str, params: dict, auth_token: str) -> str:
    """Compute standard Twilio HMAC-SHA1 request signature."""
    s = url
    for k in sorted(params.keys()):
        s += f"{k}{params[k]}"
    digest = hmac.new(auth_token.encode("utf-8"), s.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("utf-8")


def _external_request_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    path = request.url.path
    query = f"?{request.url.query}" if request.url.query else ""
    return f"{proto}://{host}{path}{query}"


def _verify_twilio_request(request: Request, params: dict, auth_token: Optional[str]) -> None:
    """Reject disabled Twilio webhooks and validate X-Twilio-Signature when enabled."""
    twilio_globally_enabled = bool(getattr(settings, "TWILIO_ENABLED", False))
    effective_token = (auth_token or "").strip() or (
        (getattr(settings, "TWILIO_AUTH_TOKEN", None) or "").strip() if twilio_globally_enabled else ""
    )
    if not twilio_globally_enabled and not effective_token:
        raise HTTPException(status_code=403, detail="Twilio webhooks are disabled")

    enforce = (
        twilio_globally_enabled
        or bool(effective_token)
        or getattr(settings, "APP_ENV", "development") == "production"
        or os.getenv("TWILIO_VALIDATE_SIGNATURE", "").lower() == "true"
    )
    if not enforce:
        return
    if not effective_token:
        raise HTTPException(status_code=403, detail="Twilio auth token unavailable for signature verification")
    sig = request.headers.get("x-twilio-signature") or request.headers.get("X-Twilio-Signature") or ""
    if not sig:
        raise HTTPException(status_code=403, detail="Missing X-Twilio-Signature header")

    ext_url = _external_request_url(request)
    expected = compute_twilio_signature(ext_url, params, effective_token)
    if not hmac.compare_digest(sig, expected):
        # Also test direct request.url in case proxy headers differ
        direct_expected = compute_twilio_signature(str(request.url), params, effective_token)
        if not hmac.compare_digest(sig, direct_expected):
            raise HTTPException(status_code=403, detail="Invalid Twilio webhook signature")


def _resolve_twilio_tenant(
    central_db: Session,
    to_number: Optional[str] = None,
    call_sid: Optional[str] = None,
) -> Tuple[Optional[int], Optional[str], Session, bool]:
    """
    Resolve (organization_id, plain_auth_token, tenant_db_session, should_close_tenant_db)
    from trusted TwilioConfig / CallLog records. Never defaults to an arbitrary org.
    """
    def _find_cfg(sdb: Session):
        if to_number:
            clean = str(to_number).strip().lstrip("+")
            cfg = sdb.query(TwilioConfig).filter(
                (TwilioConfig.twilio_number == to_number)
                | (TwilioConfig.twilio_number == clean)
                | (TwilioConfig.twilio_number == f"+{clean}")
            ).first()
            if cfg:
                return cfg
        return None

    def _find_call(sdb: Session):
        if call_sid:
            return sdb.query(CallLog).filter(CallLog.call_sid == call_sid).first()
        return None

    # 1. Check active tenant databases first
    regs = central_db.query(TenantDatabase).filter(TenantDatabase.status == "active").all()
    for reg in regs:
        try:
            tdb = tenant_db_manager.get_tenant_session(reg.organization_id, central_db=central_db)
        except Exception:
            continue
        cfg = _find_cfg(tdb)
        call = _find_call(tdb) if not cfg else None
        if cfg or call:
            oid = (cfg.organization_id if cfg else call.organization_id) or reg.organization_id
            if not cfg:
                cfg = tdb.query(TwilioConfig).filter(TwilioConfig.organization_id == oid).first()
            tok = (decrypt_secret(cfg.auth_token) or cfg.auth_token) if (cfg and cfg.auth_token) else None
            return oid, tok, tdb, True
        tdb.close()

    # 2. Check central DB (legacy org #1)
    cfg = _find_cfg(central_db)
    call = _find_call(central_db) if not cfg else None
    if cfg or call:
        oid = (cfg.organization_id if cfg else call.organization_id)
        if not cfg and oid:
            cfg = central_db.query(TwilioConfig).filter(TwilioConfig.organization_id == oid).first()
        tok = (decrypt_secret(cfg.auth_token) or cfg.auth_token) if (cfg and cfg.auth_token) else None
        return oid, tok, central_db, False

    return None, None, central_db, False


async def _emit_call_update(event: str, payload: dict, org_id: Optional[int]):
    """Emit a real-time call event strictly to the owning organization's room."""
    if org_id is not None:
        payload["organization_id"] = org_id
    await emit_to_tenant(event, payload, org_id)
    if event == "incoming-call":
        await emit_to_tenant("incoming_call", payload, org_id)


@router.post("/incoming")
async def incoming_call(request: Request, central_db: Session = Depends(get_central_db)):
    """Twilio incoming-call webhook: verify signature, resolve tenant, create call session."""
    form_data = await request.form()
    params = {k: str(v) for k, v in form_data.items()}

    call_sid = form_data.get("CallSid")
    caller_phone = form_data.get("From", "Unknown")
    caller_name = form_data.get("CallerName") or "Unknown"
    to_number = form_data.get("To") or form_data.get("Called")

    if not call_sid:
        raise HTTPException(status_code=400, detail="Twilio CallSid is required")

    org_id, auth_token, target_db, should_close = _resolve_twilio_tenant(
        central_db, to_number=to_number, call_sid=call_sid
    )
    try:
        if org_id is None:
            raise HTTPException(status_code=403, detail="Unrecognized Twilio destination number")
        _verify_twilio_request(request, params, auth_token)

        call_service = CallService(target_db)
        existing = call_service.repo.get_by_sid(call_sid)
        if existing:
            call = existing
        else:
            call = call_service.create_from_twilio({
                "call_sid": call_sid,
                "organization_id": org_id,
                "caller_phone": caller_phone,
                "caller_name": caller_name,
                "call_type": CallType.INBOUND,
                "status": "ringing",
                "duration": "00:00",
                "messages": "[]",
                "receptionist_state": "incoming-call",
            })

        event_payload = {
            "call_id": call.id,
            "call_sid": call_sid,
            "organization_id": org_id,
            "caller_phone": caller_phone,
            "caller_name": caller_name,
            "status": "ringing",
            "event": "incoming-call",
            "timestamp": _iso_now(),
        }
        await _emit_call_update("incoming-call", event_payload, org_id)

        host = request.headers.get("host")
        if not host:
            raise HTTPException(status_code=400, detail="Request host is required")

        twiml_response = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Start>
        <Recording
            recordingStatusCallback="https://{host}/api/webhooks/twilio/recording"
            recordingStatusCallbackMethod="POST"
            recordingStatusCallbackEvent="completed" />
    </Start>
    <Say>Connecting you to the AI receptionist.</Say>
    <Connect>
        <Stream url="wss://{host}/api/ws/twilio-stream" />
    </Connect>
</Response>'''
        return Response(content=twiml_response, media_type="application/xml")
    finally:
        if should_close:
            target_db.close()


@router.post("/status")
async def call_status(request: Request, central_db: Session = Depends(get_central_db)):
    """Persist Twilio lifecycle status and emit strictly to the owning organization."""
    form_data = await request.form()
    params = {k: str(v) for k, v in form_data.items()}
    call_sid = form_data.get("CallSid")
    call_status = form_data.get("CallStatus")
    duration = form_data.get("CallDuration")
    to_number = form_data.get("To") or form_data.get("Called")

    if not call_sid:
        raise HTTPException(status_code=400, detail="Twilio CallSid is required")

    org_id, auth_token, target_db, should_close = _resolve_twilio_tenant(
        central_db, to_number=to_number, call_sid=call_sid
    )
    try:
        if org_id is None:
            raise HTTPException(status_code=403, detail="Unrecognized Twilio call/organization")
        _verify_twilio_request(request, params, auth_token)

        call_service = CallService(target_db)
        update_data = {"status": call_status or "unknown"}
        if duration:
            total_seconds = int(duration)
            update_data["duration"] = f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"

        call = call_service.update_from_twilio(call_sid, update_data)
        await _emit_call_update("call_status_update", {
            "call_id": call.id if call else None,
            "call_sid": call_sid,
            "organization_id": org_id,
            "status": update_data["status"],
            "duration": update_data.get("duration", "00:00"),
            "timestamp": _iso_now(),
        }, org_id)
        return {"status": "success"}
    finally:
        if should_close:
            target_db.close()


@router.post("/transcript")
async def save_transcript(request: Request, central_db: Session = Depends(get_central_db)):
    """Save a transcript/message and emit strictly to the owning organization."""
    body = await request.json()
    call_sid = body.get("call_sid") or body.get("CallSid")
    if not call_sid:
        raise HTTPException(status_code=400, detail="call_sid is required")

    org_id, auth_token, target_db, should_close = _resolve_twilio_tenant(central_db, call_sid=call_sid)
    try:
        if org_id is None:
            raise HTTPException(status_code=404, detail="Call session not found")
        _verify_twilio_request(request, {k: str(v) for k, v in body.items()}, auth_token)

        message = {
            "timestamp": body.get("timestamp") or _iso_now(),
            "speaker": body.get("speaker") or body.get("role") or "user",
            "text": body.get("text") or body.get("transcript") or "",
        }
        call_service = CallService(target_db)
        call = call_service.repo.get_by_sid(call_sid)
        if not call:
            raise HTTPException(status_code=404, detail="Call session not found")

        try:
            messages = json.loads(call.messages or "[]")
            if not isinstance(messages, list):
                messages = []
        except (TypeError, json.JSONDecodeError):
            messages = []

        messages.append(message)
        update = {
            "messages": json.dumps(messages),
            "caller_said": "\n".join(
                f"{m.get('speaker', 'user')}: {m.get('text', '')}" for m in messages
            ),
        }
        updated = call_service.update_from_twilio(call_sid, update)
        await _emit_call_update("transcript_update", {
            "call_id": updated.id,
            "call_sid": call_sid,
            "organization_id": org_id,
            "message": message,
            "messages": messages,
            "timestamp": _iso_now(),
        }, org_id)
        return {"status": "success", "call_id": updated.id, "messages": messages}
    finally:
        if should_close:
            target_db.close()


@router.post("/recording")
async def call_recording(request: Request, central_db: Session = Depends(get_central_db)):
    """Persist the completed Twilio recording URL and emit strictly to the owning organization."""
    form_data = await request.form()
    params = {k: str(v) for k, v in form_data.items()}
    call_sid = form_data.get("CallSid")
    recording_url = form_data.get("RecordingUrl")
    recording_status = form_data.get("RecordingStatus")
    to_number = form_data.get("To") or form_data.get("Called")

    if not call_sid:
        raise HTTPException(status_code=400, detail="Twilio CallSid is required")

    org_id, auth_token, target_db, should_close = _resolve_twilio_tenant(
        central_db, to_number=to_number, call_sid=call_sid
    )
    try:
        if org_id is None:
            raise HTTPException(status_code=403, detail="Unrecognized Twilio call/organization")
        _verify_twilio_request(request, params, auth_token)

        call_service = CallService(target_db)
        call = call_service.update_from_twilio(call_sid, {"recording_url": recording_url})
        await _emit_call_update("recording_update", {
            "call_id": call.id if call else None,
            "call_sid": call_sid,
            "organization_id": org_id,
            "recording_url": recording_url,
            "recording_status": recording_status or "completed",
            "timestamp": _iso_now(),
        }, org_id)
        return {"status": "success"}
    finally:
        if should_close:
            target_db.close()
