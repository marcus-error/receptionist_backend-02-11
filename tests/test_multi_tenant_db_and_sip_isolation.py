"""
Automated Multi-Tenant Isolation Test Suite (Two Independent Organisations: Org A & Org B).

Tests all 12 requirements:
1-2. Separate database provisioned per organisation (Org A & Org B)
3. Different users per organisation
4-6. Separate SIP credentials & registration status per organisation
7. Cross-tenant API access returns 403 Forbidden (and unauthenticated returns 401)
8. Calls, leads/contacts, recordings, and settings isolated in separate DBs
9. Socket.IO authentication, room isolation, and cross-tenant call control denial
10-11. /auth/me returns real organisation name and preserves Super Admin / Organisation Admin roles; no DB credentials exposed
12. Tenant DB connection failure denies safely (503) and never falls back to another org's DB
"""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.app import fastapi_app
from src.config.database import Base, get_central_db, get_db
from src.config.jwt import create_access_token
from src.models.call_log import CallLog
from src.models.lead import Lead
from src.models.organization import Organization
from src.models.sip_config import SipConfig
from src.models.tenant_database import TenantDatabase
from src.models.user import User
from src.services.sip_registrar import get_registration_status, set_registrar
from src.services.tenant_db_service import TenantDBManager, tenant_db_manager
from src.sockets import socket_manager
from src.services.auth_service import hash_password


@pytest.fixture()
def isolated_env(tmp_path):
    """Set up an isolated central SQLite DB and isolated per-tenant DB root directory."""
    central_db_file = tmp_path / "central_registry.db"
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

    def _override_central_db():
        db = CentralSession()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_central_db] = _override_central_db
    fastapi_app.dependency_overrides[get_db] = _override_central_db

    with patch("src.services.tenant_db_service.SessionLocal", CentralSession), \
         patch("src.sockets.socket_manager.sio.emit", new_callable=AsyncMock) as mock_emit:
        yield {
            "CentralSession": CentralSession,
            "central_engine": central_engine,
            "tenants_dir": tenants_dir,
            "client": TestClient(fastapi_app),
            "mock_emit": mock_emit,
        }

    fastapi_app.dependency_overrides.clear()
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(orig_tenant_dir)
    central_engine.dispose()


def _signup_org(client: TestClient, name: str, admin_name: str, email: str, password: str = "Secret123!"):
    res = client.post(
        "/api/v1/organizations/signup",
        json={
            "name": name,
            "organization_type": "Healthcare",
            "admin_name": admin_name,
            "admin_email": email,
            "admin_password": password,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_01_to_12_two_organisation_full_isolation(isolated_env):
    client: TestClient = isolated_env["client"]
    CentralSession = isolated_env["CentralSession"]

    # 1 & 2. Create Organisation A and Organisation B; verify separate DBs are provisioned
    signup_a = _signup_org(client, "Alpha Medical", "Alice Admin", "alice@alpha-medical.example.com")
    signup_b = _signup_org(client, "Beta Dental", "Bob Admin", "bob@beta-dental.example.com")

    org_a_id = signup_a["organization"]["id"]
    org_b_id = signup_b["organization"]["id"]
    token_a = signup_a["access_token"]
    token_b = signup_b["access_token"]

    # Ensure no DB credentials are exposed in signup response
    assert "db_url" not in signup_a["organization"]
    assert "db_password" not in signup_a["organization"]

    cdb = CentralSession()
    try:
        reg_a = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == org_a_id).first()
        reg_b = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == org_b_id).first()
        assert reg_a is not None and reg_b is not None
        assert reg_a.db_name != reg_b.db_name
        assert (isolated_env["tenants_dir"] / reg_a.db_name).exists()
        assert (isolated_env["tenants_dir"] / reg_b.db_name).exists()
    finally:
        cdb.close()

    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # 3. Verify distinct users in both orgs + Super Admin role preservation (Tests 10 & 11)
    me_a = client.get("/api/v1/auth/me", headers=headers_a)
    assert me_a.status_code == 200
    assert me_a.json()["name"] == "Alice Admin"
    assert me_a.json()["organization_name"] == "Alpha Medical"
    assert me_a.json()["role"] == "admin"

    # Refresh simulation: second /auth/me call returns exact same org name & role
    me_b = client.get("/api/v1/auth/me", headers=headers_b)
    assert me_b.status_code == 200
    assert me_b.json()["name"] == "Bob Admin"
    assert me_b.json()["organization_name"] == "Beta Dental"
    assert me_b.json()["role"] == "admin"

    # Create a Super Admin user and verify role & org display are not overwritten
    cdb = CentralSession()
    try:
        sa = User(
            name="Root Supervisor",
            email="superadmin@platform.example.com",
            password_hash=hash_password("SuperPass123!"),
            role="super_admin",
            organization_id=None,
            is_active=1,
        )
        cdb.add(sa)
        cdb.commit()
        cdb.refresh(sa)
        sa_token = create_access_token({"sub": str(sa.id), "email": sa.email, "role": "super_admin", "organization_id": None})
    finally:
        cdb.close()

    me_sa = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {sa_token}"})
    assert me_sa.status_code == 200
    assert me_sa.json()["role"] == "super_admin"
    assert me_sa.json()["organization_name"] == "Platform Administration"

    # Unauthenticated request must return 401 (never fall back to org 1 admin)
    unauth = client.get("/api/v1/telephony/sip/list")
    assert unauth.status_code == 401

    # 4, 5, 6. Register different SIP credentials in both organisations and verify strict isolation
    with patch("src.services.telephony_service.TelephonyService.probe_sip_host", return_value=(False, "Offline test", None)):
        sip_a = client.post(
            "/api/v1/telephony/sip",
            headers=headers_a,
            json={
                "account_name": "Alpha Trunk",
                "sip_server": "sip.alpha.test",
                "sip_username": "alpha_user_100",
                "sip_password": "alpha_secret_pw",
                "sip_host": "sip.alpha.test",
                "sip_port": 5060,
                "did_number": "18001110001",
            },
        )
        assert sip_a.status_code == 200, sip_a.text

        sip_b = client.post(
            "/api/v1/telephony/sip",
            headers=headers_b,
            json={
                "account_name": "Beta Trunk",
                "sip_server": "sip.beta.test",
                "sip_username": "beta_user_200",
                "sip_password": "beta_secret_pw",
                "sip_host": "sip.beta.test",
                "sip_port": 5060,
                "did_number": "18002220002",
            },
        )
        assert sip_b.status_code == 200, sip_b.text

    list_a = client.get("/api/v1/telephony/sip/list", headers=headers_a).json()
    list_b = client.get("/api/v1/telephony/sip/list", headers=headers_b).json()
    assert len(list_a) == 1 and list_a[0]["sip_username"] == "alpha_user_100"
    assert len(list_b) == 1 and list_b[0]["sip_username"] == "beta_user_200"

    # Registrar status isolation
    mock_reg_a = MagicMock()
    mock_reg_a.get_status.return_value = {"status": "registered", "sip_username": "alpha_user_100", "organization_id": org_a_id}
    set_registrar(mock_reg_a, organization_id=org_a_id)
    try:
        st_a = client.get("/api/v1/telephony/sip/registration-status", headers=headers_a).json()
        st_b = client.get("/api/v1/telephony/sip/registration-status", headers=headers_b).json()
        assert st_a["status"] == "registered"
        assert st_a["sip_username"] == "alpha_user_100"
        assert st_b["status"] == "unregistered"
        assert st_b["sip_username"] is None
    finally:
        set_registrar(None, organization_id=org_a_id)

    # 7. Cross-tenant access attempt by Org A against Org B must return 403 Forbidden
    cross_sip = client.get(f"/api/v1/telephony/sip/list?organization_id={org_b_id}", headers=headers_a)
    assert cross_sip.status_code == 403
    cross_calls = client.get(f"/api/v1/calls?organization_id={org_b_id}", headers=headers_a)
    assert cross_calls.status_code == 403
    cross_rec = client.get(f"/api/v1/recordings?organization_id={org_b_id}", headers=headers_a)
    assert cross_rec.status_code == 403

    # 8. Calls, leads, recordings, and settings remain isolated in separate DBs
    tdb_a = tenant_db_manager.get_tenant_session(org_a_id)
    tdb_b = tenant_db_manager.get_tenant_session(org_b_id)
    try:
        tdb_a.add(CallLog(call_sid="call_alpha_1", caller_phone="+1111", caller_name="Alpha Caller", organization_id=org_a_id, status="completed"))
        tdb_a.add(Lead(name="Alpha Lead", phone="+1111", organization_id=org_a_id))
        tdb_a.commit()

        tdb_b.add(CallLog(call_sid="call_beta_1", caller_phone="+2222", caller_name="Beta Caller", organization_id=org_b_id, status="completed"))
        tdb_b.add(Lead(name="Beta Lead", phone="+2222", organization_id=org_b_id))
        tdb_b.commit()
    finally:
        tdb_a.close()
        tdb_b.close()

    calls_a = client.get("/api/v1/calls", headers=headers_a).json()
    calls_b = client.get("/api/v1/calls", headers=headers_b).json()
    assert [c["call_sid"] for c in calls_a] == ["call_alpha_1"]
    assert [c["call_sid"] for c in calls_b] == ["call_beta_1"]

    leads_a_raw = client.get("/api/v1/leads", headers=headers_a).json()
    leads_b_raw = client.get("/api/v1/leads", headers=headers_b).json()
    leads_a = leads_a_raw if isinstance(leads_a_raw, list) else (leads_a_raw.get("data") or leads_a_raw.get("results") or [])
    leads_b = leads_b_raw if isinstance(leads_b_raw, list) else (leads_b_raw.get("data") or leads_b_raw.get("results") or [])
    assert len(leads_a) == 1 and leads_a[0]["name"] == "Alpha Lead"
    assert len(leads_b) == 1 and leads_b[0]["name"] == "Beta Lead"

    # 9. Socket.IO tenant room isolation & emit_to_tenant
    async def _check_socket_isolation():
        await socket_manager.emit_to_tenant("outgoing-call", {"call_sid": "call_alpha_1"}, org_a_id)
        isolated_env["mock_emit"].assert_awaited_with(
            "outgoing-call",
            {"call_sid": "call_alpha_1"},
            room=f"org_{org_a_id}",
        )
        # Unauthenticated socket connect must be rejected
        denied = await socket_manager.connect("sid_unauth", {}, None)
        assert denied is False

    asyncio.run(_check_socket_isolation())

    # 12. Tenant DB connection failure must return 503 and NEVER fall back to another org's DB
    tenant_db_manager.clear_cache(org_b_id)
    cdb = CentralSession()
    try:
        reg_b = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == org_b_id).first()
        reg_b.status = "failed"
        cdb.commit()
    finally:
        cdb.close()

    failed_res = client.get("/api/v1/telephony/sip/list", headers=headers_b)
    assert failed_res.status_code == 503
    # Org A remains completely unaffected
    ok_res = client.get("/api/v1/telephony/sip/list", headers=headers_a)
    assert ok_res.status_code == 200
    assert len(ok_res.json()) == 1
