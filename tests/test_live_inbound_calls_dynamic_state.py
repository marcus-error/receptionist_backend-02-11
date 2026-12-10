"""Tests for Live Inbound Calls dynamic state, authoritative timer, recovery, controls, and tenant isolation."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.app import fastapi_app
from src.config.database import Base, get_central_db, get_db
from src.models.call_log import CallLog, CallType
from src.services.tenant_db_service import tenant_db_manager


@pytest.fixture()
def livecall_env(tmp_path):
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
        yield {"client": TestClient(fastapi_app)}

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


def test_live_call_recovery_no_static_defaults_controls_and_isolation(livecall_env):
    client: TestClient = livecall_env["client"]
    org_a = _signup(client, "Alpha Health", "Alice", "alice@alpha-live.example.com")
    org_b = _signup(client, "Beta Health", "Bob", "bob@beta-live.example.com")

    org_a_id = org_a["organization"]["id"]
    org_b_id = org_b["organization"]["id"]
    headers_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    # 1. No active call -> GET /calls/active returns null
    empty_active = client.get("/api/v1/calls/active", headers=headers_a)
    assert empty_active.status_code == 200
    assert empty_active.json() is None

    # 2. CallLog model defaults must not hardcode "02:14", "General Inquiry", "Neutral", "English", "Active Knowledge Base"
    created = client.post(
        "/api/v1/calls",
        headers=headers_a,
        json={"caller_phone": "+919876543210", "caller_name": "Priya", "call_type": "Inbound"},
    )
    assert created.status_code == 201, created.text
    c_json = created.json()
    assert c_json["duration"] == "00:00"
    assert c_json["intent"] is None
    assert c_json["emotion"] is None
    assert c_json["language"] is None
    assert c_json["rag_source"] is None

    # 3. Save call note & verify cross-tenant isolation
    note_res = client.post(
        f"/api/v1/calls/{c_json['id']}/note",
        headers=headers_a,
        json={"note": "Caller asked for cardiology slot"},
    )
    assert note_res.status_code == 200
    assert "cardiology slot" in note_res.json()["notes"]

    cross_note = client.post(
        f"/api/v1/calls/{c_json['id']}/note",
        headers=headers_b,
        json={"note": "Unauthorized note"},
    )
    assert cross_note.status_code == 404

    # 4. Active SIP session recovery preserves authoritative answered_at and tenant isolation
    answered_ts = datetime.now(timezone.utc) - timedelta(seconds=42)
    fake_session_a = SimpleNamespace(
        call_sid="sip_in_alpha_99",
        db_call_id=c_json["id"],
        organization_id=org_a_id,
        caller_phone="+919876543210",
        caller_name="Priya",
        call_type=CallType.INBOUND,
        answered_at=answered_ts,
        is_on_hold=False,
        is_muted=False,
        _messages=[{"role": "customer", "text": "Hello, I need an appointment"}],
        last_intent="appointment_booking",
        last_emotion="calm",
        conversation_language="en",
        last_rag_source="Hospital_Guide.pdf",
    )
    with patch("src.services.sip_call_handler.get_all_active_calls", return_value={"sip_in_alpha_99": fake_session_a}), \
         patch("src.services.sip_call_handler.get_active_call", return_value=fake_session_a):
        active_a = client.get("/api/v1/calls/active?call_type=Inbound", headers=headers_a)
        assert active_a.status_code == 200
        a_data = active_a.json()
        assert a_data["call_sid"] == "sip_in_alpha_99"
        assert a_data["start_time"] == int(answered_ts.timestamp() * 1000)
        assert a_data["intent"] == "appointment_booking"
        assert a_data["rag_source"] == "Hospital_Guide.pdf"

        # Org B must NOT see Org A's active call
        active_b = client.get("/api/v1/calls/active?call_type=Inbound", headers=headers_b)
        assert active_b.status_code == 200
        assert active_b.json() is None

        # Hold & Mute toggle for Org A succeed; Org B denied with 403
        hold_a = client.post("/api/v1/calls/sip_in_alpha_99/hold", headers=headers_a)
        assert hold_a.status_code == 200 and hold_a.json()["is_on_hold"] is True
        mute_a = client.post("/api/v1/calls/sip_in_alpha_99/mute", headers=headers_a)
        assert mute_a.status_code == 200 and mute_a.json()["is_muted"] is True

        hold_b = client.post("/api/v1/calls/sip_in_alpha_99/hold", headers=headers_b)
        assert hold_b.status_code == 403
