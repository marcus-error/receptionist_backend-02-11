import logging
from typing import Any, Dict, Optional
from urllib.parse import parse_qs

import socketio

# Create a globally accessible Socket.IO server
# async_mode='asgi' is used to integrate with FastAPI
sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')

# The ASGI application that will be mounted in FastAPI
socket_app = socketio.ASGIApp(sio)

logger = logging.getLogger(__name__)

# Maps Socket.IO session ID -> {"user_id": int, "organization_id": Optional[int], "role": str}
_sid_tenant_map: Dict[str, Dict[str, Any]] = {}


def _extract_token_from_handshake(environ: dict, auth: Optional[dict]) -> Optional[str]:
    if isinstance(auth, dict) and auth.get("token"):
        tok = str(auth["token"]).strip()
        if tok.lower().startswith("bearer "):
            tok = tok[7:].strip()
        return tok or None

    auth_hdr = environ.get("HTTP_AUTHORIZATION") or ""
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip() or None

    qs = parse_qs(environ.get("QUERY_STRING", ""))
    if "token" in qs and qs["token"]:
        return qs["token"][0].strip() or None
    return None


def get_sid_tenant_info(sid: str) -> Optional[Dict[str, Any]]:
    return _sid_tenant_map.get(sid)


async def emit_to_tenant(event: str, payload: Any, organization_id: Optional[int]) -> None:
    """
    Emit a Socket.IO event strictly to the authenticated rooms for `organization_id`.
    Never broadcasts tenant data to other organisations.
    """
    if organization_id is None:
        return
    room = f"org_{int(organization_id)}"
    await sio.emit(event, payload, room=room)


@sio.event
async def connect(sid, environ, auth=None):
    token = _extract_token_from_handshake(environ or {}, auth)
    if not token:
        logger.warning(f"[SOCKET_AUTH_DENIED] sid={sid} reason=missing_token")
        return False

    from src.config.jwt import decode_access_token
    from src.config.database import SessionLocal
    from src.models.user import User

    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        logger.warning(f"[SOCKET_AUTH_DENIED] sid={sid} reason=invalid_token")
        return False

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == int(payload["sub"])).first()
        if not user or not bool(getattr(user, "is_active", 0)):
            logger.warning(f"[SOCKET_AUTH_DENIED] sid={sid} reason=user_not_found")
            return False

        token_org = payload.get("organization_id")
        if user.role != "super_admin" and token_org is not None and user.organization_id is not None:
            if int(token_org) != int(user.organization_id):
                logger.warning(f"[SOCKET_AUTH_DENIED] sid={sid} reason=org_mismatch")
                return False

        _sid_tenant_map[sid] = {
            "user_id": user.id,
            "organization_id": user.organization_id,
            "role": user.role,
        }

        if user.organization_id is not None:
            await sio.enter_room(sid, f"org_{int(user.organization_id)}")
        if user.role == "super_admin":
            await sio.enter_room(sid, "super_admin")

        logger.info(f"[SOCKET_CONNECTED] sid={sid} user_id={user.id} org_id={user.organization_id} role={user.role}")
        return True
    except Exception as exc:
        logger.warning(f"[SOCKET_AUTH_ERROR] sid={sid} err={exc}")
        return False
    finally:
        db.close()


@sio.event
async def disconnect(sid):
    _sid_tenant_map.pop(sid, None)
    print(f"Socket.IO client disconnected: {sid}")


async def _handle_manual_room_join(sid, data):
    """Deny cross-tenant manual room/channel subscription attempts."""
    info = _sid_tenant_map.get(sid)
    if not info:
        return {"ok": False, "error": "Unauthorized"}
    requested_room = data.get("room") if isinstance(data, dict) else (str(data) if data else "")
    allowed_room = f"org_{int(info['organization_id'])}" if info.get("organization_id") is not None else None
    if info.get("role") == "super_admin" or (allowed_room and requested_room == allowed_room):
        if requested_room:
            await sio.enter_room(sid, requested_room)
        return {"ok": True, "room": requested_room}
    logger.warning(f"[SOCKET_ROOM_DENIED] sid={sid} user_org={info.get('organization_id')} requested_room={requested_room}")
    return {"ok": False, "error": "Forbidden: cross-tenant room subscription denied"}


@sio.on("join_room")
async def on_join_room(sid, data):
    return await _handle_manual_room_join(sid, data)


@sio.on("subscribe")
async def on_subscribe(sid, data):
    return await _handle_manual_room_join(sid, data)


def _authorize_call_for_sid(sid: str, call_sid: Optional[str]) -> bool:
    info = _sid_tenant_map.get(sid)
    if not info:
        return False
    if info.get("role") == "super_admin":
        return True
    if not call_sid:
        return False
    try:
        from src.services.sip_call_handler import get_active_call
        session = get_active_call(call_sid)
        if not session:
            return False
        sess_org = getattr(session, "organization_id", None)
        return sess_org is not None and int(sess_org) == int(info.get("organization_id"))
    except Exception:
        return False


@sio.on("HANGUP_CALL")
async def handle_hangup_call(sid, data):
    call_id = None
    if isinstance(data, dict):
        call_id = data.get("call_id") or data.get("call_sid")
    elif isinstance(data, str):
        call_id = data

    if not _authorize_call_for_sid(sid, call_id):
        logger.warning(f"[SOCKET_TENANT_DENIED] sid={sid} event=HANGUP_CALL call_id={call_id}")
        return

    print(f"[CALL_HANGUP_REQUESTED] call_id={call_id} source=WEB_UI sid={sid}")
    await sio.emit("HANGUP_ACCEPTED", {"type": "HANGUP_ACCEPTED", "call_id": call_id}, room=sid)
    print(f"[CALL_HANGUP_ACCEPTED] call_id={call_id}")
    if call_id:
        from src.services.sip_call_handler import terminate_call
        await terminate_call(call_id, reason="LOCAL_HANGUP")


@sio.on("hangup_call")
async def handle_hangup_call_lower(sid, data):
    await handle_hangup_call(sid, data)


@sio.event
async def accept_call(sid, data):
    call_sid = data.get("call_sid") if isinstance(data, dict) else None
    if not _authorize_call_for_sid(sid, call_sid):
        logger.warning(f"[SOCKET_TENANT_DENIED] sid={sid} event=accept_call call_sid={call_sid}")
        return
    logger.info(f"Socket.IO client {sid} accepted call: {call_sid}")
    org_id = (_sid_tenant_map.get(sid) or {}).get("organization_id")
    if call_sid:
        try:
            from src.services.sip_call_handler import get_active_call
            session = get_active_call(call_sid)
            if session:
                session.human_attended = True
                org_id = getattr(session, "organization_id", org_id)
                logger.info(f"[SIP CALL] Call {call_sid} marked as human_attended = True.")
        except Exception as exc:
            logger.warning(f"Error updating session human_attended state: {exc}")
    await emit_to_tenant("call_status_update", {"call_sid": call_sid, "status": "in-progress", "organization_id": org_id}, org_id)


@sio.event
async def decline_call(sid, data):
    call_sid = data.get("call_sid") if isinstance(data, dict) else None
    if not _authorize_call_for_sid(sid, call_sid):
        logger.warning(f"[SOCKET_TENANT_DENIED] sid={sid} event=decline_call call_sid={call_sid}")
        return
    logger.info(f"Socket.IO client {sid} declined/ended call: {call_sid}")
    from src.services.sip_call_handler import terminate_call
    await terminate_call(call_sid, reason="LOCAL_HANGUP")
    await sio.emit("call_status_update", {"call_sid": call_sid, "status": "completed"}, room=sid)


@sio.event
async def user_mic_chunk(sid, data):
    """Relay browser microphone audio to active SIP call session RTP stream."""
    if isinstance(data, dict):
        call_sid = data.get("call_sid")
        audio_b64 = data.get("audio")
        if call_sid and audio_b64:
            if not _authorize_call_for_sid(sid, call_sid):
                return
            try:
                from src.services.sip_call_handler import get_active_call, convert_tts_to_pyvoip_pcm8, write_audio_paced
                import base64
                import threading
                session = get_active_call(call_sid)
                if session and session.audio_send_callback:
                    audio_bytes = base64.b64decode(audio_b64)
                    pcm8_bytes = convert_tts_to_pyvoip_pcm8(audio_bytes)
                    if pcm8_bytes:
                        threading.Thread(
                            target=write_audio_paced,
                            args=(session.audio_send_callback, pcm8_bytes),
                            daemon=True,
                        ).start()
            except Exception as exc:
                logger.warning(f"Error processing browser mic chunk: {exc}")
