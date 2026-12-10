"""
Security Test Suite: Multi-Tenant Live Calls & AI Monitor Isolation (Org A vs Org B).
"""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.app import fastapi_app
from src.config.database import Base, get_central_db, get_db
from src.models.call_log import CallLog, CallType
from src.models.sip_config import SipConfig
from src.services.sip_call_handler import register_call, terminate_call, unregister_call
from src.services.tenant_db_service import tenant_db_manager
from src.sockets import socket_manager


@pytest.fixture()
def security_env(tmp_path):
    central_db_file = tmp_path / "central.db"
    central_engine = create_engine(
        f"sqlite:///{central_db_file}".replace("\\", "/"),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=central_engine)
    CentralSession = sessionmaker(autocommit=False, autoflush=False, bind=central_engine)

    tenants_dir = tmp_path / "tenants"
    tenants_dir.mkdir(parents=True, exist_ok=True)
    orig_tenant_dir = tenant_db_manager._tenant_dir
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(tenants_dir)

    def _override_db():
        db = CentralSession()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_central_db] = _override_db
    fastapi_app.dependency_overrides[get_db] = _override_db

    with patch("src.services.tenant_db_service.SessionLocal", CentralSession):
        yield {
            "CentralSession": CentralSession,
            "client": TestClient(fastapi_app),
        }

    fastapi_app.dependency_overrides.clear()
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(orig_tenant_dir)
    central_engine.dispose()


def _signup(client: TestClient, name: str, admin_name: str, email: str):
    r = client.post(
        "/api/v1/organizations/signup",
        json={
            "name": name,
            "organization_type": "Healthcare",
            "admin_name": admin_name,
            "admin_email": email,
            "admin_password": "Password123!",
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_two_org_live_calls_transcripts_audio_and_socket_isolation(security_env):
    client: TestClient = security_env["client"]
    CentralSession = security_env["CentralSession"]

    org_a = _signup(client, "Alpha Org", "Alice", "alice@alpha-sec.example.com")
    org_b = _signup(client, "Beta Org", "Bob", "bob@beta-sec.example.com")

    org_a_id = org_a["organization"]["id"]
    org_b_id = org_b["organization"]["id"]
    token_a = org_a["access_token"]
    token_b = org_b["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Insert separate SIP configs and CallLogs in each org's isolated DB
    tdb_a = tenant_db_manager.get_tenant_session(org_a_id)
    tdb_b = tenant_db_manager.get_tenant_session(org_b_id)
    try:
        tdb_a.add(SipConfig(organization_id=org_a_id, sip_username="alpha_sip", did_number="18001110001", is_active=True))
        call_a = CallLog(
            call_sid="sip_in_a_1",
            organization_id=org_a_id,
            caller_phone="+919800000001",
            caller_name="Alpha Caller",
            call_type=CallType.INBOUND,
            status="in-progress",
            caller_said="I want to book for Alpha",
            ai_response="Welcome to Alpha Org",
            recording_url="/api/v1/recordings/1/audio",
        )
        tdb_a.add(call_a)
        tdb_a.commit()
        tdb_a.refresh(call_a)

        tdb_b.add(SipConfig(organization_id=org_b_id, sip_username="beta_sip", did_number="18002220002", is_active=True))
        call_b = CallLog(
            call_sid="sip_in_b_1",
            organization_id=org_b_id,
            caller_phone="+919800000002",
            caller_name="Beta Caller",
            call_type=CallType.INBOUND,
            status="in-progress",
            caller_said="I want to book for Beta",
            ai_response="Welcome to Beta Org",
        )
        tdb_b.add(call_b)
        tdb_b.commit()
        tdb_b.refresh(call_b)
    finally:
        tdb_a.close()
        tdb_b.close()

    # 1. Verify API call history, dashboard, and recordings isolation
    calls_a = client.get("/api/v1/calls", headers=headers_a).json()
    calls_b = client.get("/api/v1/calls", headers=headers_b).json()
    assert [c["call_sid"] for c in calls_a] == ["sip_in_a_1"]
    assert [c["call_sid"] for c in calls_b] == ["sip_in_b_1"]

    recent_a = client.get("/api/v1/dashboard/recent-calls", headers=headers_a).json()
    recent_b = client.get("/api/v1/dashboard/recent-calls", headers=headers_b).json()
    assert len(recent_a) == 1 and recent_a[0]["caller_name"] == "Alpha Caller"
    assert len(recent_b) == 1 and recent_b[0]["caller_name"] == "Beta Caller"

    # Cross-tenant API access with Org A's session targeting Org B must return 403
    assert client.get(f"/api/v1/calls?organization_id={org_b_id}", headers=headers_a).status_code == 403
    assert client.get(f"/api/v1/calls/active?organization_id={org_b_id}", headers=headers_a).status_code == 403
    assert client.get(f"/api/v1/recordings?organization_id={org_b_id}", headers=headers_a).status_code == 403

    # Unresolved /sip/inbound without DID/org must be rejected rather than defaulting to org 1
    unresolved = client.post("/api/v1/telephony/sip/inbound", json={"event": "call_start", "caller_phone": "+919999999999"})
    assert unresolved.status_code == 200
    assert unresolved.json()["status"] == "rejected"

    # 2. Verify Socket.IO room isolation, manual join denial, and live AI/STT/audio emit isolation
    emitted_events = []

    async def _fake_emit(event, data=None, room=None, **kwargs):
        emitted_events.append({"event": event, "data": data, "room": room})

    entered_rooms = []

    async def _fake_enter_room(sid, room):
        entered_rooms.append((sid, room))

    session_a = SimpleNamespace(
        call_sid="sip_in_a_1",
        session_id="sess_a_1",
        organization_id=org_a_id,
        caller_phone="+919800000001",
        caller_name="Alpha Caller",
        call_type=CallType.INBOUND,
        answered_at=datetime.now(timezone.utc),
        _messages=[],
        stop=AsyncMock(),
    )
    register_call(session_a)

    try:
        with patch("src.config.database.SessionLocal", CentralSession), \
             patch.object(socket_manager.sio, "emit", side_effect=_fake_emit), \
             patch.object(socket_manager.sio, "enter_room", side_effect=_fake_enter_room):

            async def _run_socket_checks():
                # Unauthenticated connect rejected
                assert await socket_manager.connect("sid_unauth", {}, None) is False

                # Org A & Org B connect and enter ONLY their own org rooms
                assert await socket_manager.connect("sid_a", {}, {"token": token_a}) is True
                assert await socket_manager.connect("sid_b", {}, {"token": token_b}) is True
                assert ("sid_a", f"org_{org_a_id}") in entered_rooms
                assert ("sid_b", f"org_{org_b_id}") in entered_rooms
                assert ("sid_b", f"org_{org_a_id}") not in entered_rooms

                # Org B tries manually joining Org A's room -> denied
                join_res = await socket_manager.on_join_room("sid_b", {"room": f"org_{org_a_id}"})
                assert join_res["ok"] is False
                sub_res = await socket_manager.on_subscribe("sid_b", {"room": f"org_{org_a_id}"})
                assert sub_res["ok"] is False

                # Emit live call events (transcript, AI response, AI audio monitor, call ended) for Org A
                await socket_manager.emit_to_tenant("transcript_event", {"call_sid": "sip_in_a_1", "text": "Alpha STT"}, org_a_id)
                await socket_manager.emit_to_tenant("ai_response", {"call_sid": "sip_in_a_1", "text": "Alpha AI"}, org_a_id)
                await socket_manager.emit_to_tenant("ai_audio_chunk", {"call_sid": "sip_in_a_1", "audio_base64": "AAAA"}, org_a_id)
                await terminate_call("sip_in_a_1", reason="TEST_END")

                # Org B attempting to control Org A's call via Socket.IO is denied
                assert socket_manager._authorize_call_for_sid("sid_b", "sip_in_a_1") is False

                # Disconnect cleans up sid mapping
                await socket_manager.disconnect("sid_a")
                await socket_manager.disconnect("sid_b")
                assert socket_manager.get_sid_tenant_info("sid_a") is None

            asyncio.run(_run_socket_checks())
    finally:
        unregister_call("sip_in_a_1")

    # Every single emitted event must target ONLY org_a's room (never None / global, never org_b)
    assert len(emitted_events) >= 4
    for ev in emitted_events:
        assert ev["room"] == f"org_{org_a_id}"
        assert ev["room"] != f"org_{org_b_id}"
        assert ev["room"] is not None
