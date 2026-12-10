"""
Comprehensive Phase 1-10 Production Hardening & Multi-Tenant Architecture Test Suite.
Uses isolated temporary SQLite databases and mocked MySQL/PostgreSQL engines (never touches production DB).
"""
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.app import fastapi_app
from src.config.database import Base, get_central_db, get_db, init_db
from src.config.migrations import run_migrations
from src.models.appointment import Appointment
from src.models.call_log import CallLog, CallType
from src.models.knowledge_doc import KnowledgeDocStatus, KnowledgeDocument
from src.models.organization import Organization
from src.models.tenant_database import TenantDatabase
from src.models.twilio_config import TwilioConfig
from src.models.user import User
from src.routes.twilio_webhook_routes import compute_twilio_signature
from src.services.rag_service import rag_service
from src.services.tenant_db_service import TenantDatabaseError, tenant_db_manager
from src.services.tenant_migration_service import inventory_organization_data, migrate_organization_to_tenant_db


@pytest.fixture()
def isolated_env(tmp_path):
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
            "central_engine": central_engine,
            "tenants_dir": tenants_dir,
            "client": TestClient(fastapi_app),
        }

    fastapi_app.dependency_overrides.clear()
    tenant_db_manager.clear_cache()
    tenant_db_manager.set_tenant_root_dir(orig_tenant_dir)
    central_engine.dispose()


def test_phase1_production_startup_skips_schema_mods_and_migrations_versioned(tmp_path):
    db_file = tmp_path / "prod_test.db"
    test_eng = create_engine(f"sqlite:///{db_file}".replace("\\", "/"))

    with patch("src.config.database.settings.APP_ENV", "production"), \
         patch("src.config.database.engine", test_eng), \
         patch("src.config.database.Base.metadata.create_all", side_effect=AssertionError("Must not auto-create in production")):
        init_db()

    applied_first = run_migrations(target_engine=test_eng, dry_run=False)
    assert any(x.startswith("APPLIED: 0001_initial_tables") for x in applied_first)
    # Second run is a no-op
    applied_second = run_migrations(target_engine=test_eng, dry_run=False)
    assert applied_second == []
    test_eng.dispose()


def test_phase2_provisioning_idempotency_cache_invalidation_and_pg_mysql_specs(isolated_env):
    CentralSession = isolated_env["CentralSession"]
    cdb = CentralSession()
    try:
        org = Organization(name="Gamma Org", organization_type="Tech", status="active")
        cdb.add(org)
        cdb.commit()
        cdb.refresh(org)

        rec1 = tenant_db_manager.provision_tenant_database(org, cdb)
        rec2 = tenant_db_manager.provision_tenant_database(org, cdb)
        assert rec1.id == rec2.id
        assert rec1.status == "active"

        # Cache invalidation when tenant becomes failed/inactive
        factory = tenant_db_manager.get_tenant_session_factory(org.id, central_db=cdb)
        assert factory is not None
        rec1.status = "failed"
        cdb.commit()
        with pytest.raises(TenantDatabaseError):
            tenant_db_manager.get_tenant_session_factory(org.id, central_db=cdb)
    finally:
        cdb.close()

    # Verify PostgreSQL and MySQL provisioning use generated least-privilege credentials and URL-encoding
    dummy_org = Organization(id=42, name="Acme & Co", organization_type="General", status="active")
    mock_conn = MagicMock()
    mock_conn.execute.return_value.first.return_value = None
    mock_eng = MagicMock()
    mock_eng.begin.return_value.__enter__.return_value = mock_conn
    mock_eng.connect.return_value.__enter__.return_value = mock_conn

    with patch("src.services.tenant_db_service.settings.DATABASE_URL", "postgresql+psycopg2://root:root@db.local:5432/central"), \
         patch("src.services.tenant_db_service.create_engine", return_value=mock_eng):
        pg_spec = tenant_db_manager._build_tenant_connection_spec(dummy_org)
        assert pg_spec["db_driver"] == "postgresql"
        assert "cz_org_42" in pg_spec["db_url"]
        assert "root:root" not in pg_spec["db_url"]

    with patch("src.services.tenant_db_service.settings.DATABASE_URL", "mysql+pymysql://root:root@db.local:3306/central"), \
         patch("src.services.tenant_db_service.create_engine", return_value=mock_eng):
        mysql_spec = tenant_db_manager._build_tenant_connection_spec(dummy_org)
        assert mysql_spec["db_driver"] == "mysql"
        assert "cz_org_42" in mysql_spec["db_url"]
        assert "root:root" not in mysql_spec["db_url"]


def test_phase3_existing_customer_data_migration_and_unassigned_doc_safety(isolated_env):
    CentralSession = isolated_env["CentralSession"]
    cdb = CentralSession()
    try:
        org = Organization(name="Legacy Org", organization_type="Healthcare", status="active")
        cdb.add(org)
        cdb.commit()
        cdb.refresh(org)

        cdb.add(CallLog(id=77, organization_id=org.id, caller_phone="+911234567890", caller_name="Legacy Caller"))
        cdb.add(Appointment(id=88, organization_id=org.id, customer="Legacy Patient", phone="9112345678", department="General", staff="Dr. Legacy", appointment_date="2026-12-20", appointment_time="10:00 AM"))
        cdb.add(KnowledgeDocument(id=99, organization_id=org.id, title="Org Doc", file_type="TXT", content="Org info", scope="organization", status=KnowledgeDocStatus.INDEXED))
        cdb.add(KnowledgeDocument(id=100, organization_id=None, title="Platform Doc", file_type="TXT", content="Superadmin", scope="superadmin_assistant", status=KnowledgeDocStatus.INDEXED))
        cdb.commit()

        inv = inventory_organization_data(cdb, org.id)
        assert inv["table_counts"]["call_logs"] == 1
        assert inv["unassigned_knowledge_documents"] == 1

        mig = migrate_organization_to_tenant_db(cdb, org.id)
        assert mig["all_verified"] is True
        assert mig["tables"]["call_logs"]["destination_count"] == 1
        assert mig["tables"]["knowledge_documents"]["destination_count"] == 1

        # Confirm unassigned superadmin doc was NOT copied into tenant DB
        tdb = tenant_db_manager.get_tenant_session(org.id, central_db=cdb)
        try:
            assert tdb.query(KnowledgeDocument).filter(KnowledgeDocument.id == 100).first() is None
            assert tdb.query(CallLog).filter(CallLog.id == 77).first() is not None
        finally:
            tdb.close()
    finally:
        cdb.close()


def test_phase4_signup_rollback_on_provisioning_failure(isolated_env):
    client: TestClient = isolated_env["client"]
    CentralSession = isolated_env["CentralSession"]

    with patch.object(tenant_db_manager, "provision_tenant_database", side_effect=TenantDatabaseError("disk full")):
        res = client.post(
            "/api/v1/organizations/signup",
            json={
                "name": "Rollback Org",
                "organization_type": "Tech",
                "admin_name": "Fail Admin",
                "admin_email": "fail@rollback.example.com",
                "admin_password": "Password123!",
            },
        )
        assert res.status_code == 503

    cdb = CentralSession()
    try:
        assert cdb.query(Organization).filter(Organization.name == "Rollback Org").first() is None
        assert cdb.query(User).filter(User.email == "fail@rollback.example.com").first() is None
    finally:
        cdb.close()


def test_phase5_rag_rejects_unassigned_and_cross_tenant_docs(isolated_env):
    CentralSession = isolated_env["CentralSession"]
    cdb = CentralSession()
    try:
        doc_org1 = KnowledgeDocument(id=501, organization_id=1, title="Org1 Doc", file_type="TXT", ai_usage="Active", status=KnowledgeDocStatus.INDEXED, scope="organization")
        doc_unassigned = KnowledgeDocument(id=502, organization_id=None, title="Unassigned Doc", file_type="TXT", ai_usage="Active", status=KnowledgeDocStatus.INDEXED, scope="organization")
        cdb.add_all([doc_org1, doc_unassigned])
        cdb.commit()
    finally:
        cdb.close()

    with patch("src.config.database.SessionLocal", CentralSession):
        rag_service.clear_cache()
        assert rag_service._resolve_active_document_id(organization_id=2, document_id="501") is None
        assert rag_service._resolve_active_document_id(organization_id=2, document_id="502") is None
        assert rag_service._resolve_active_document_id(organization_id=1, document_id="501") == "501"


def test_phase7_twilio_secret_masking_and_webhook_signature_validation(isolated_env):
    client: TestClient = isolated_env["client"]
    signup = client.post(
        "/api/v1/organizations/signup",
        json={
            "name": "Twilio Org",
            "organization_type": "Tech",
            "admin_name": "Twilio Admin",
            "admin_email": "twilio@tw-org.example.com",
            "admin_password": "Password123!",
        },
    )
    assert signup.status_code == 201
    data = signup.json()
    org_id = data["organization"]["id"]
    headers = {"Authorization": f"Bearer {data['access_token']}"}

    # Save Twilio config and ensure auth_token is NEVER returned in API responses
    saved = client.post(
        "/api/v1/twilio/config",
        headers=headers,
        json={
            "account_sid": "AC1234567890",
            "auth_token": "super_secret_twilio_token",
            "twilio_number": "+15550001111",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["auth_token"] is None
    assert saved.json()["has_auth_token"] is True

    fetched = client.get("/api/v1/twilio/config", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["auth_token"] is None
    assert fetched.json()["has_auth_token"] is True

    # Webhook without valid X-Twilio-Signature must be rejected (403)
    bad_sig = client.post(
        "/api/v1/webhooks/twilio/incoming",
        data={"CallSid": "CA_111", "From": "+15559990000", "To": "+15550001111"},
    )
    assert bad_sig.status_code == 403

    # Webhook with valid X-Twilio-Signature succeeds and creates CallLog inside org's tenant DB
    params = {"CallSid": "CA_111", "From": "+15559990000", "To": "+15550001111"}
    sig = compute_twilio_signature("http://testserver/api/v1/webhooks/twilio/incoming", params, "super_secret_twilio_token")
    good_sig = client.post(
        "/api/v1/webhooks/twilio/incoming",
        data=params,
        headers={"X-Twilio-Signature": sig},
    )
    assert good_sig.status_code == 200
    assert "<Response>" in good_sig.text
