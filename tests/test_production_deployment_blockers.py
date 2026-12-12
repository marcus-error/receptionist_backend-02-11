import asyncio
import base64
import hashlib
import hmac
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker


def test_integration_aware_security_and_whatsapp_no_hardcoded_token(monkeypatch):
    """
    Blocker 1:
    - Unconfigured Twilio (TWILIO_ENABLED=False) must NOT fail production security validation.
    - Enabled Twilio (TWILIO_ENABLED=True) requires TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN.
    - WhatsApp webhook verification never falls back to hardcoded 'receptionist_verify_token_2026'.
    """
    from src.config.env import Settings
    from src.app import app

    s_no_twilio = Settings(
        APP_ENV="production",
        API_AUTH_ENABLED=True,
        API_SECRET_KEY="x" * 32,
        JWT_SECRET_KEY="y" * 32,
        CREDENTIAL_ENCRYPTION_ENABLED=True,
        TOKEN_ENCRYPTION_KEY="z" * 32,
        WEBHOOK_VALIDATION_ENABLED=True,
        WHATSAPP_VERIFY_TOKEN="prod_wa_token_123",
        TWILIO_ENABLED=False,
        TWILIO_VALIDATE_SIGNATURE=True,
        TWILIO_ACCOUNT_SID=None,
        TWILIO_AUTH_TOKEN=None,
    )
    s_no_twilio.validate_production_security()

    s_twilio_missing = Settings(
        APP_ENV="production",
        API_AUTH_ENABLED=True,
        API_SECRET_KEY="x" * 32,
        JWT_SECRET_KEY="y" * 32,
        CREDENTIAL_ENCRYPTION_ENABLED=True,
        TOKEN_ENCRYPTION_KEY="z" * 32,
        WEBHOOK_VALIDATION_ENABLED=True,
        WHATSAPP_VERIFY_TOKEN="prod_wa_token_123",
        TWILIO_ENABLED=True,
        TWILIO_VALIDATE_SIGNATURE=True,
        TWILIO_ACCOUNT_SID=None,
        TWILIO_AUTH_TOKEN=None,
    )
    with pytest.raises(RuntimeError, match="TWILIO_AUTH_TOKEN"):
        s_twilio_missing.validate_production_security()

    client = TestClient(app)
    # Disabled Twilio webhook must be rejected
    r_tw = client.post("/api/v1/webhooks/twilio/incoming", data={"CallSid": "CA123", "To": "+15550001111"})
    assert r_tw.status_code == 403

    # WhatsApp verify must reject old hardcoded fallback token when env is unset
    monkeypatch.delenv("WHATSAPP_VERIFY_TOKEN", raising=False)
    r_wa_unset = client.get(
        "/api/v1/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "receptionist_verify_token_2026", "hub.challenge": "1234"},
    )
    assert r_wa_unset.status_code == 503

    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "real_secret_wa_token")
    r_wa_ok = client.get(
        "/api/v1/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "real_secret_wa_token", "hub.challenge": "9876"},
    )
    assert r_wa_ok.status_code == 200
    assert r_wa_ok.json() == 9876


def test_tenant_migration_dependency_order_and_circular_fk_deferred_linking(tmp_path):
    """
    Blocker 2 & 3:
    - Appointments must migrate before Leads, Leads before LeadActivities.
    - Circular Lead <-> CallLog foreign keys must succeed with PRAGMA foreign_keys=ON
      via transactional deferred linking without disabling FK checks.
    - Tenant stays unavailable until migration & verification succeed, and failed migration marks status='failed'.
    """
    from src.config.database import Base
    from src.models.appointment import Appointment
    from src.models.call_log import CallLog, CallType
    from src.models.lead import Lead, LeadActivity
    from src.models.organization import Organization
    from src.models.tenant_database import TenantDatabase
    from src.services.tenant_db_service import TenantDatabaseError, tenant_db_manager
    from src.services.tenant_migration_service import migrate_organization_to_tenant_db

    central_engine = create_engine(f"sqlite:///{tmp_path / 'central.db'}", connect_args={"check_same_thread": False})

    @event.listens_for(central_engine, "connect")
    def _fk_on(conn, _):
        c = conn.cursor()
        c.execute("PRAGMA foreign_keys=ON")
        c.close()

    Base.metadata.create_all(bind=central_engine)
    CentralSession = sessionmaker(bind=central_engine)
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(tmp_path / "tenants")

    cdb = CentralSession()
    try:
        cdb.add(Organization(id=10, name="Migration Org"))
        cdb.commit()
        cdb.add(Appointment(id=100, organization_id=10, customer="Alice", phone="9876543210", department="Sales", staff="Demo Team", appointment_date="2026-12-20", appointment_time="10:00 AM"))
        cdb.commit()
        cdb.add(Lead(id=200, organization_id=10, name="Alice", phone="9876543210", appointment_id=100, call_log_id=None))
        cdb.commit()
        cdb.add(CallLog(id=300, call_sid="sip_mig_300", organization_id=10, caller_phone="9876543210", call_type=CallType.INBOUND, lead_id=200))
        cdb.commit()
        # Complete circular link in central DB
        lead_row = cdb.query(Lead).filter(Lead.id == 200).first()
        lead_row.call_log_id = 300
        cdb.add(LeadActivity(id=400, organization_id=10, lead_id=200, event_type="call", title="Initial Call"))
        cdb.commit()

        with patch("src.services.tenant_db_service.settings.DATABASE_URL", f"sqlite:///{tmp_path / 'central.db'}"):
            res = migrate_organization_to_tenant_db(cdb, 10)
            assert res["all_verified"] is True
            assert res["tables"]["appointments"]["destination_count"] == 1
            assert res["tables"]["leads"]["destination_count"] == 1
            assert res["tables"]["lead_activities"]["destination_count"] == 1
            assert res["tables"]["call_logs"]["destination_count"] == 1

            reg = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == 10).first()
            assert reg.status == "active"

            tdb = tenant_db_manager.get_tenant_session(10, central_db=cdb)
            try:
                t_lead = tdb.query(Lead).filter(Lead.id == 200).first()
                t_call = tdb.query(CallLog).filter(CallLog.id == 300).first()
                assert t_lead.appointment_id == 100
                assert t_lead.call_log_id == 300
                assert t_call.lead_id == 200
                assert t_lead.organization_id == 10
            finally:
                tdb.close()

            # Simulate failed migration state -> tenant must be unavailable
            reg.status = "failed"
            cdb.commit()
            tenant_db_manager.clear_cache(10)
            with pytest.raises(TenantDatabaseError):
                tenant_db_manager.get_tenant_session(10, central_db=cdb)

            # Safe idempotent retry restores active state without duplicating rows
            retry_res = migrate_organization_to_tenant_db(cdb, 10)
            assert retry_res["all_verified"] is True
            cdb.refresh(reg)
            assert reg.status == "active"
    finally:
        cdb.close()


def test_privileged_provisioning_required_in_production_and_registration_rollback(tmp_path):
    """
    Blocker 4:
    - Production MySQL/PostgreSQL provisioning requires PROVISIONING_DATABASE_URL (normal app account cannot CREATE USER).
    - Public registration rolls back org, user, subscription, and tenant_database records on provisioning failure.
    """
    from src.config.database import Base
    from src.models.organization import Organization
    from src.models.subscription import Subscription
    from src.models.tenant_database import TenantDatabase
    from src.models.user import User
    from src.services.auth_service import AuthService
    from src.services.tenant_db_service import TenantDatabaseError, tenant_db_manager

    central_engine = create_engine(f"sqlite:///{tmp_path / 'reg_central.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=central_engine)
    CentralSession = sessionmaker(bind=central_engine)

    org = Organization(id=55, name="Prod Tenant")
    with patch("src.services.tenant_db_service.settings.APP_ENV", "production"), \
         patch("src.services.tenant_db_service.settings.DATABASE_URL", "postgresql://app_user:pw@localhost:5432/central"), \
         patch("src.services.tenant_db_service.settings.PROVISIONING_DATABASE_URL", None):
        with pytest.raises(TenantDatabaseError, match="PROVISIONING_DATABASE_URL"):
            tenant_db_manager._build_tenant_connection_spec(org)

    cdb = CentralSession()
    try:
        payload = MagicMock(name="Jane", email="jane@example.com", password="Password123!", company_name="Jane Corp")
        payload.name = "Jane"
        with patch.object(tenant_db_manager, "provision_tenant_database", side_effect=TenantDatabaseError("Simulated DDL failure")):
            svc = AuthService(cdb)
            with pytest.raises(Exception) as exc_info:
                svc.register(payload)
            assert getattr(exc_info.value, "status_code", None) == 503

        assert cdb.query(Organization).count() == 0
        assert cdb.query(User).count() == 0
        assert cdb.query(Subscription).count() == 0
        assert cdb.query(TenantDatabase).count() == 0
    finally:
        cdb.close()


def test_socketio_connect_compat_tenant_rooms_and_transcript_isolation(tmp_path):
    """
    Blocker 6:
    - Socket.IO connect handler accepts (sid, environ, auth) and (sid, environ) with bearer/query token.
    - Joins authenticated tenant room org_<id> and rejects cross-tenant room joins.
    - emit_to_tenant emits strictly to room=org_<id> without global broadcasting.
    """
    from src.config.database import Base
    from src.config.jwt import create_access_token
    from src.models.organization import Organization
    from src.models.user import User
    from src.sockets import socket_manager

    engine = create_engine(f"sqlite:///{tmp_path / 'sio.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add_all([Organization(id=1, name="Org One"), Organization(id=2, name="Org Two")])
        db.add(User(id=11, name="U1", email="u1@org1.com", password_hash="x", role="admin", organization_id=1, is_active=1))
        db.commit()
    finally:
        db.close()

    tok1 = create_access_token({"sub": "11", "organization_id": 1, "role": "admin"})
    entered_rooms = []
    emitted = []

    async def fake_enter_room(sid, room):
        entered_rooms.append((sid, room))

    async def fake_emit(event, payload, room=None):
        emitted.append((event, payload, room))

    async def run_sio():
        with patch("src.config.database.SessionLocal", side_effect=lambda: Session()), \
             patch.object(socket_manager.sio, "enter_room", side_effect=fake_enter_room), \
             patch.object(socket_manager.sio, "emit", side_effect=fake_emit):
            ok = await socket_manager.connect("sid_1", {}, {"token": tok1})
            assert ok is True
            assert ("sid_1", "org_1") in entered_rooms

            # 2-arg compatibility via HTTP_AUTHORIZATION
            ok2 = await socket_manager.connect("sid_2", {"HTTP_AUTHORIZATION": f"Bearer {tok1}"})
            assert ok2 is True

            # Cross-tenant join rejected
            denied = await socket_manager.on_join_room("sid_1", {"room": "org_2"})
            assert denied["ok"] is False

            # Transcript emitted strictly to org_1 room
            await socket_manager.emit_to_tenant("transcript_event", {"text": "Hello", "organization_id": 1}, 1)
            assert emitted[-1] == ("transcript_event", {"text": "Hello", "organization_id": 1}, "org_1")

    asyncio.run(run_sio())
