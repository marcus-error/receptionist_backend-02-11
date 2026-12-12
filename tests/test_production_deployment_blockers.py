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


def test_whatsapp_integration_aware_production_startup_and_webhook_security(monkeypatch):
    """
    Production WhatsApp startup & webhook security:
    - WHATSAPP_ENABLED=False allows production startup without WHATSAPP_VERIFY_TOKEN.
    - WHATSAPP_ENABLED=True requires WHATSAPP_VERIFY_TOKEN at startup.
    - Disabled WhatsApp rejects POST /api/v1/whatsapp/webhook (403) and GET subscribe (503/403).
    - Enabled WhatsApp with WHATSAPP_APP_SECRET enforces X-Hub-Signature-256 on POST webhook.
    """
    from src.app import app
    from src.config.env import Settings

    s_wa_disabled = Settings(
        APP_ENV="production",
        API_AUTH_ENABLED=True,
        API_SECRET_KEY="x" * 32,
        JWT_SECRET_KEY="y" * 32,
        CREDENTIAL_ENCRYPTION_ENABLED=True,
        TOKEN_ENCRYPTION_KEY="z" * 32,
        WEBHOOK_VALIDATION_ENABLED=True,
        WHATSAPP_ENABLED=False,
        WHATSAPP_VERIFY_TOKEN=None,
        TWILIO_ENABLED=False,
    )
    s_wa_disabled.validate_production_security()

    s_wa_enabled_missing = Settings(
        APP_ENV="production",
        API_AUTH_ENABLED=True,
        API_SECRET_KEY="x" * 32,
        JWT_SECRET_KEY="y" * 32,
        CREDENTIAL_ENCRYPTION_ENABLED=True,
        TOKEN_ENCRYPTION_KEY="z" * 32,
        WEBHOOK_VALIDATION_ENABLED=True,
        WHATSAPP_ENABLED=True,
        WHATSAPP_VERIFY_TOKEN=None,
        TWILIO_ENABLED=False,
    )
    with pytest.raises(RuntimeError, match="WHATSAPP_VERIFY_TOKEN"):
        s_wa_enabled_missing.validate_production_security()

    client = TestClient(app)

    # Disabled WhatsApp rejects both GET and POST webhook requests
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    monkeypatch.delenv("WHATSAPP_VERIFY_TOKEN", raising=False)
    monkeypatch.delenv("WHATSAPP_APP_SECRET", raising=False)
    assert client.post("/api/v1/whatsapp/webhook", json={"entry": []}).status_code == 403
    assert client.get(
        "/api/v1/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "anything", "hub.challenge": "1"},
    ).status_code == 503

    # Enabled WhatsApp validates X-Hub-Signature-256 over body when WHATSAPP_APP_SECRET is set
    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "wa_prod_verify_secret")
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "wa_app_hmac_secret")
    payload = b'{"entry":[{"changes":[{"value":{"statuses":[{"id":"wamid.1","status":"delivered"}]}}]}]}'

    assert client.post(
        "/api/v1/whatsapp/webhook",
        content=payload,
        headers={"Content-Type": "application/json"},
    ).status_code == 403

    valid_sig = "sha256=" + hmac.new(b"wa_app_hmac_secret", payload, hashlib.sha256).hexdigest()
    ok_post = client.post(
        "/api/v1/whatsapp/webhook",
        content=payload,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
    )
    assert ok_post.status_code == 200
    assert ok_post.json()["received"] is True
    assert len(ok_post.json()["delivery_statuses"]) == 1


def test_bcrypt_passlib_password_compatibility():
    """Verify bcrypt==4.3.0 works with passlib==1.7.4 and auth_service password helpers."""
    import bcrypt
    from passlib.hash import bcrypt as passlib_bcrypt
    from src.services.auth_service import hash_password, verify_password

    assert bcrypt.__version__ == "4.3.0"

    pb_hash = passlib_bcrypt.hash("ProdSecret#2026")
    assert passlib_bcrypt.verify("ProdSecret#2026", pb_hash) is True
    assert passlib_bcrypt.verify("WrongPassword!", pb_hash) is False

    svc_hash = hash_password("ProdSecret#2026")
    assert verify_password("ProdSecret#2026", svc_hash) is True
    assert verify_password("WrongPassword!", svc_hash) is False


def test_complete_tenant_migration_crm_workflows_reminders_conversations_and_retry_safety(tmp_path):
    """
    Verify:
    - All CRM tables (crm_connections, crm_automation_rules, crm_field_mappings, crm_sync_settings, crm_sync_logs),
      workflow_logs, webhook_deliveries, department_staff, parent-scoped reminders, and parent-scoped
      conversation_messages migrate cleanly with complete row value, PK, FK, and ownership verification.
    - Unattributed orphan records are audited and never leaked across tenants.
    - Central data (including user_permissions, subscriptions, platform_audit_logs, historical records)
      is never deleted.
    - Retries do NOT overwrite newer tenant DB rows.
    - Reminders and Analytics endpoints resolve historical data strictly per organization.
    """
    from src.app import fastapi_app
    from src.config.database import Base, get_central_db, get_db
    from src.config.jwt import create_access_token
    from src.models.appointment import Appointment
    from src.models.audit_log import PlatformAuditLog
    from src.models.call_log import CallLog, CallType
    from src.models.conversation_message import ConversationMessage
    from src.models.crm import (
        CrmAutomationRules,
        CrmConnection,
        CrmFieldMapping,
        CrmSyncLog,
        CrmSyncSettings,
    )
    from src.models.department import Department, DepartmentStaff
    from src.models.permission import UserPermission
    from src.models.staff import Staff
    from src.models.subscription import Subscription
    from src.models.organization import Organization
    from src.models.tenant_database import TenantDatabase
    from src.models.user import User
    from src.models.webhook import Webhook, WebhookDelivery
    from src.models.workflow import Workflow, WorkflowExecutionLog
    from src.services.reminder_service import Reminder, ReminderChannel, ReminderStatus
    from src.services.tenant_db_service import tenant_db_manager
    from src.services.tenant_migration_service import (
        audit_central_storage,
        inventory_organization_data,
        migrate_organization_to_tenant_db,
    )

    central_engine = create_engine(
        f"sqlite:///{tmp_path / 'full_central.db'}".replace("\\", "/"),
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(central_engine, "connect")
    def _fk_on(conn, _):
        c = conn.cursor()
        c.execute("PRAGMA foreign_keys=ON")
        c.close()

    Base.metadata.create_all(bind=central_engine)
    CentralSession = sessionmaker(autocommit=False, autoflush=False, bind=central_engine)
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(tmp_path / "full_tenants")

    def _override_db():
        s = CentralSession()
        try:
            yield s
        finally:
            s.close()

    fastapi_app.dependency_overrides[get_central_db] = _override_db
    fastapi_app.dependency_overrides[get_db] = _override_db

    cdb = CentralSession()
    try:
        # Two organizations + central auth/permissions/subscriptions/audit
        cdb.add_all([
            Organization(id=10, name="Org Ten", organization_type="Software"),
            Organization(id=20, name="Org Twenty", organization_type="Healthcare"),
        ])
        cdb.commit()
        cdb.add_all([
            Subscription(id=1, organization_id=10, plan="Pro", status="active"),
            Subscription(id=2, organization_id=20, plan="Trial", status="active"),
            PlatformAuditLog(id=1, action="ORG_CREATED", entity_type="organization", entity_id=10),
        ])
        cdb.add_all([
            User(id=101, organization_id=10, name="Admin 10", email="a10@org10.com", password_hash="h", role="admin", is_active=1),
            User(id=201, organization_id=20, name="Admin 20", email="a20@org20.com", password_hash="h", role="admin", is_active=1),
        ])
        cdb.commit()
        cdb.add_all([
            UserPermission(id=1, user_id=101, permission_name="crm", enabled=1),
            UserPermission(id=2, user_id=101, permission_name="appointments", enabled=1),
            UserPermission(id=3, user_id=201, permission_name="crm", enabled=1),
        ])
        cdb.commit()

        # Departments + Staff + department_staff
        cdb.add_all([
            Department(id=11, organization_id=10, name="Sales"),
            Staff(id=21, organization_id=10, name="Dr. Ten", department="Sales"),
            Department(id=12, organization_id=20, name="Cardiology"),
            Staff(id=22, organization_id=20, name="Dr. Twenty", department="Cardiology"),
        ])
        cdb.commit()
        cdb.add(DepartmentStaff(id=31, organization_id=10, department_id=11, staff_id=21))

        # Appointments + Reminders (no organization_id on reminders)
        cdb.add_all([
            Appointment(id=501, organization_id=10, customer="Alice", customer_id="CUST-10", phone="9990001010", department="Sales", staff="Dr. Ten", appointment_date="2026-12-25", appointment_time="10:00 AM"),
            Appointment(id=502, organization_id=20, customer="Bob", customer_id="CUST-20", phone="9990002020", department="Cardiology", staff="Dr. Twenty", appointment_date="2026-12-25", appointment_time="11:00 AM"),
        ])
        cdb.commit()
        now_utc = datetime.now(timezone.utc)
        cdb.add_all([
            Reminder(id=601, appointment_id=501, channel=ReminderChannel.WHATSAPP, reminder_type="24h", scheduled_at=now_utc, status=ReminderStatus.SCHEDULED, recipient="9990001010"),
            Reminder(id=602, appointment_id=502, channel=ReminderChannel.EMAIL, reminder_type="1h", scheduled_at=now_utc, status=ReminderStatus.SCHEDULED, recipient="bob@org20.com"),
        ])

        # CallLogs + ConversationMessages (various parent paths + 1 orphan)
        cdb.add_all([
            CallLog(id=701, organization_id=10, call_sid="sip_call_10", caller_phone="9990001010", call_type=CallType.INBOUND),
            CallLog(id=702, organization_id=20, call_sid="sip_call_20", caller_phone="9990002020", call_type=CallType.INBOUND),
        ])
        cdb.commit()
        cdb.add_all([
            ConversationMessage(id=801, session_id="chat_10", role="user", message="Need demo", appointment_id=501, channel="chat"),
            ConversationMessage(id=802, session_id="sip_call_10", role="user", message="Hello org 10", channel="sip"),
            ConversationMessage(id=803, session_id="sip_session_sip_call_10", role="assistant", message="Hi org 10", channel="sip"),
            # Earlier turn in same session without appointment_id -> resolved transitively via chat_10
            ConversationMessage(id=804, session_id="chat_10", role="assistant", message="Sure what date?", channel="chat"),
            ConversationMessage(id=805, session_id="sip_call_20", role="user", message="Hello org 20", appointment_id=502, channel="sip"),
            ConversationMessage(id=806, session_id="orphan_ws_session", role="user", message="Orphan msg", channel="voice"),
        ])

        # Workflows + WorkflowExecutionLogs (including legacy NULL org_id resolved via workflow)
        cdb.add_all([
            Workflow(id=901, organization_id=10, name="Sync CRM", trigger_event="lead_captured", action_type="sync_crm"),
            Workflow(id=902, organization_id=20, name="Alert 20", trigger_event="emergency_call", action_type="notify_staff"),
        ])
        cdb.commit()
        cdb.add_all([
            WorkflowExecutionLog(id=911, workflow_id=901, organization_id=10, workflow_name="Sync CRM", trigger_event="lead_captured", action_type="sync_crm", status="success"),
            WorkflowExecutionLog(id=912, workflow_id=901, organization_id=None, workflow_name="Sync CRM Legacy", trigger_event="lead_captured", action_type="sync_crm", status="success"),
            WorkflowExecutionLog(id=913, workflow_id=902, organization_id=20, workflow_name="Alert 20", trigger_event="emergency_call", action_type="notify_staff", status="success"),
        ])

        # Webhooks + WebhookDeliveries
        cdb.add(Webhook(id=951, organization_id=10, webhook_uuid="wh-10", name="CRM Hook", type="outgoing", url="https://example.com/h", secret="sec10", events=["lead.created"]))
        cdb.commit()
        cdb.add(WebhookDelivery(id=961, webhook_id=951, organization_id=10, event="lead.created", event_id="evt_1", status="delivered"))

        # All 5 CRM tables for Org 10 + Org 20
        cdb.add_all([
            CrmConnection(id="conn-uuid-10", organization_id=10, provider="HubSpot", name="Org 10 HubSpot"),
            CrmConnection(id="conn-uuid-20", organization_id=20, provider="Salesforce", name="Org 20 SF"),
            CrmSyncSettings(id=1001, organization_id=10, sync_leads=True),
            CrmAutomationRules(id=1011, organization_id=10, appointment_booked=True),
            CrmFieldMapping(id=1021, organization_id=10, ai_field="caller_name", crm_field="firstname"),
            CrmFieldMapping(id=1022, organization_id=20, ai_field="caller_name", crm_field="LastName"),
            CrmSyncLog(id="log-uuid-10", organization_id=10, datetime="12 Dec 2026, 11:00 AM", record="Alice", type="Lead", crm="HubSpot", status="Success"),
        ])
        cdb.commit()

        with patch("src.services.tenant_db_service.settings.DATABASE_URL", f"sqlite:///{tmp_path / 'full_central.db'}"), \
             patch("src.services.tenant_db_service.SessionLocal", CentralSession):
            audit = audit_central_storage(cdb)
            assert audit["per_organization"][10]["attributed_reminders"] == 1
            assert audit["per_organization"][10]["attributed_conversation_messages"] == 4
            assert audit["per_organization"][20]["attributed_reminders"] == 1
            assert audit["per_organization"][20]["attributed_conversation_messages"] == 1
            assert audit["unattributed_conversation_messages"] == 1

            inv = inventory_organization_data(cdb, 10)
            assert inv["table_counts"]["crm_connections"] == 1
            assert inv["table_counts"]["crm_field_mappings"] == 1
            assert inv["table_counts"]["crm_sync_logs"] == 1
            assert inv["table_counts"]["workflow_logs"] == 2
            assert inv["table_counts"]["webhook_deliveries"] == 1
            assert inv["table_counts"]["department_staff"] == 1
            assert inv["table_counts"]["reminders"] == 1
            assert inv["table_counts"]["conversation_messages"] == 4

            res10 = migrate_organization_to_tenant_db(cdb, 10)
            assert res10["all_verified"] is True
            assert res10["tables"]["crm_connections"]["destination_count"] == 1
            assert res10["tables"]["crm_automation_rules"]["destination_count"] == 1
            assert res10["tables"]["crm_field_mappings"]["destination_count"] == 1
            assert res10["tables"]["crm_sync_settings"]["destination_count"] == 1
            assert res10["tables"]["crm_sync_logs"]["destination_count"] == 1
            assert res10["tables"]["workflow_logs"]["destination_count"] == 2
            assert res10["tables"]["webhook_deliveries"]["destination_count"] == 1
            assert res10["tables"]["department_staff"]["destination_count"] == 1
            assert res10["tables"]["reminders"]["destination_count"] == 1
            assert res10["tables"]["conversation_messages"]["destination_count"] == 4

            # Modify tenant CRM field mapping + add a newer mapping in tenant DB, then retry migration
            tdb10 = tenant_db_manager.get_tenant_session(10, central_db=cdb)
            try:
                existing_map = tdb10.query(CrmFieldMapping).filter(CrmFieldMapping.id == 1021).first()
                assert existing_map.crm_field == "firstname"
                existing_map.crm_field = "CustomFullName"
                tdb10.add(CrmFieldMapping(id=9999, organization_id=10, ai_field="company", crm_field="company_name"))
                tdb10.commit()
                # Confirm Org 20 and orphan data did NOT enter Org 10 DB
                assert tdb10.query(ConversationMessage).filter(ConversationMessage.id.in_([805, 806])).count() == 0
                assert tdb10.query(Reminder).filter(Reminder.id == 602).count() == 0
            finally:
                tdb10.close()

            retry10 = migrate_organization_to_tenant_db(cdb, 10)
            assert retry10["all_verified"] is True
            assert retry10["tables"]["crm_field_mappings"]["inserted"] == 0
            assert retry10["tables"]["crm_field_mappings"]["destination_count"] == 2

            tdb10_after = tenant_db_manager.get_tenant_session(10, central_db=cdb)
            try:
                assert tdb10_after.query(CrmFieldMapping).filter(CrmFieldMapping.id == 1021).first().crm_field == "CustomFullName"
                assert tdb10_after.query(CrmFieldMapping).filter(CrmFieldMapping.id == 9999).first() is not None
            finally:
                tdb10_after.close()

            # Verify central storage rows were NEVER deleted
            assert cdb.query(ConversationMessage).count() == 6
            assert cdb.query(Reminder).count() == 2
            assert cdb.query(UserPermission).count() == 3
            assert cdb.query(Subscription).count() == 2
            assert cdb.query(PlatformAuditLog).count() == 1
            assert cdb.query(CrmFieldMapping).count() == 2

            # Verify historical reminders & analytics access strictly per organization
            migrate_organization_to_tenant_db(cdb, 20)
            tok10 = create_access_token({"sub": "101", "organization_id": 10, "role": "admin"})
            tok20 = create_access_token({"sub": "201", "organization_id": 20, "role": "admin"})
            client = TestClient(fastapi_app)

            r_rem10 = client.get("/api/v1/reminders", headers={"Authorization": f"Bearer {tok10}"})
            assert r_rem10.status_code == 200
            assert r_rem10.json()["total"] == 1
            assert r_rem10.json()["results"][0]["id"] == 601

            r_rem20 = client.get("/api/v1/reminders", headers={"Authorization": f"Bearer {tok20}"})
            assert r_rem20.status_code == 200
            assert r_rem20.json()["total"] == 1
            assert r_rem20.json()["results"][0]["id"] == 602

            r_ana10 = client.get("/api/v1/analytics/overview", headers={"Authorization": f"Bearer {tok10}"})
            assert r_ana10.status_code == 200
            assert r_ana10.json()["total_messages"] == 4

            r_ana20 = client.get("/api/v1/analytics/overview", headers={"Authorization": f"Bearer {tok20}"})
            assert r_ana20.status_code == 200
            assert r_ana20.json()["total_messages"] == 1
    finally:
        fastapi_app.dependency_overrides.clear()
        tenant_db_manager.clear_cache()
        cdb.close()
        central_engine.dispose()


def test_provisioning_database_url_partial_existing_user_and_mismatch_recovery(tmp_path):
    """
    Validate PROVISIONING_DATABASE_URL handling:
    - MySQL syncs existing user credentials via ALTER USER and grants only DB-scoped privileges.
    - PostgreSQL handles existing roles/DBs via ALTER ROLE and ALTER DATABASE OWNER TO.
    - Dialects mismatch or credentials leak in exceptions are rejected and sanitized cleanly.
    """
    from src.models.organization import Organization
    from src.services.tenant_db_service import TenantDatabaseError, tenant_db_manager

    org = Organization(id=77, name="Prov & Co", organization_type="Tech", status="active")

    # 1. MySQL DDL statements include ALTER USER to heal credential mismatch
    mysql_sqls = []
    mock_conn = MagicMock()
    mock_conn.execute.side_effect = lambda stmt, *args, **kwargs: (mysql_sqls.append(str(stmt)), MagicMock())[1]
    mock_eng = MagicMock()
    mock_eng.begin.return_value.__enter__.return_value = mock_conn

    with patch("src.services.tenant_db_service.settings.APP_ENV", "production"), \
         patch("src.services.tenant_db_service.settings.DATABASE_URL", "mysql+pymysql://app_user:app_pw@db.internal:3306/central"), \
         patch("src.services.tenant_db_service.settings.PROVISIONING_DATABASE_URL", "mysql+pymysql://prov_admin:prov_pw@db.internal:3306/central"), \
         patch("src.services.tenant_db_service.create_engine", return_value=mock_eng):
        spec = tenant_db_manager._build_tenant_connection_spec(org, existing_db_name="callzenza_org_77_legacy")
        assert spec["db_name"] == "callzenza_org_77_legacy"
        assert spec["db_username"] == "cz_org_77"
        assert any("CREATE DATABASE IF NOT EXISTS `callzenza_org_77_legacy`" in s for s in mysql_sqls)
        assert any("CREATE USER IF NOT EXISTS 'cz_org_77'@'%'" in s for s in mysql_sqls)
        assert any("ALTER USER 'cz_org_77'@'%' IDENTIFIED BY" in s for s in mysql_sqls)
        assert any("ON `callzenza_org_77_legacy`.* TO 'cz_org_77'@'%'" in s for s in mysql_sqls)
        assert not any("ON *.*" in s for s in mysql_sqls)

    # 2. PostgreSQL handles existing role + existing partial DB
    pg_sqls = []
    pg_conn = MagicMock()
    pg_conn.execute.side_effect = lambda stmt, *args, **kwargs: (
        pg_sqls.append(str(stmt)),
        MagicMock(first=MagicMock(return_value=(1,))),
    )[1]
    pg_eng = MagicMock()
    pg_eng.connect.return_value.__enter__.return_value = pg_conn

    with patch("src.services.tenant_db_service.settings.APP_ENV", "production"), \
         patch("src.services.tenant_db_service.settings.DATABASE_URL", "postgresql+psycopg2://app_user:app_pw@db.internal:5432/central"), \
         patch("src.services.tenant_db_service.settings.PROVISIONING_DATABASE_URL", "postgresql+psycopg2://prov_admin:prov_pw@db.internal:5432/central"), \
         patch("src.services.tenant_db_service.create_engine", return_value=pg_eng):
        pg_spec = tenant_db_manager._build_tenant_connection_spec(org)
        assert pg_spec["db_driver"] == "postgresql"
        assert any('ALTER ROLE "cz_org_77" WITH LOGIN PASSWORD' in s for s in pg_sqls)
        assert any('ALTER DATABASE' in s and 'OWNER TO "cz_org_77"' in s for s in pg_sqls)

    # 3. Dialect mismatch rejected
    with patch("src.services.tenant_db_service.settings.APP_ENV", "production"), \
         patch("src.services.tenant_db_service.settings.DATABASE_URL", "mysql+pymysql://app:pw@db:3306/central"), \
         patch("src.services.tenant_db_service.settings.PROVISIONING_DATABASE_URL", "postgresql+psycopg2://prov:pw@db:5432/central"):
        with pytest.raises(TenantDatabaseError, match="does not match"):
            tenant_db_manager._build_tenant_connection_spec(org)

    # 4. Credentials sanitized from error strings
    failing_eng = MagicMock()
    failing_eng.begin.side_effect = RuntimeError("Could not connect to mysql+pymysql://prov_admin:VerySecretPw99@db:3306/central")
    with patch("src.services.tenant_db_service.settings.APP_ENV", "production"), \
         patch("src.services.tenant_db_service.settings.DATABASE_URL", "mysql+pymysql://app:pw@db:3306/central"), \
         patch("src.services.tenant_db_service.settings.PROVISIONING_DATABASE_URL", "mysql+pymysql://prov_admin:VerySecretPw99@db:3306/central"), \
         patch("src.services.tenant_db_service.create_engine", return_value=failing_eng):
        with pytest.raises(TenantDatabaseError) as exc_info:
            tenant_db_manager._build_tenant_connection_spec(org)
        assert "VerySecretPw99" not in str(exc_info.value)
        assert "***" in str(exc_info.value)
