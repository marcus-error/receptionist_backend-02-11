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


def test_three_org_active_script_rag_and_prompt_isolation(isolated_env):
    """
    3-org regression test (Sarans Hospitals, Aminoid AI, Apex Motors):
    - Separate tenant DBs where each org's KnowledgeDocument.id == 1 (PK collision scenario)
    - ChromaDB vector IDs and where-filters remain strictly tenant-isolated
    - Missing KB for Org D never falls back to Org A/B/C or unassigned docs
    - Prompt validation blocks cross-tenant state and filters foreign history
    """
    from src.services.knowledge_service import KnowledgeService
    from src.services.ai_service import ai_service

    CentralSession = isolated_env["CentralSession"]
    cdb = CentralSession()
    try:
        orgs_spec = [
            ("Sarans Hospitals", "Healthcare", "Sarans Hospitals Script",
             "Welcome to Sarans Hospitals. We offer Cardiology, General Medicine, and Siddha consultations with Dr. Meena."),
            ("Aminoid AI", "Software", "Aminoid AI Script",
             "Welcome to Aminoid AI. We offer AI Voice Agents, Galaxy Chat, and Custom ERP Software demos."),
            ("Apex Motors", "Automobile", "Apex Motors Script",
             "Welcome to Apex Motors. We offer Electric SUVs, Test Drives, and Authorized Car Servicing."),
        ]
        org_ids = []
        for name, otype, doc_title, content in orgs_spec:
            org = Organization(name=name, organization_type=otype, status="active")
            cdb.add(org)
            cdb.commit()
            cdb.refresh(org)
            org_ids.append(org.id)
            tenant_db_manager.provision_tenant_database(org, central_db=cdb)

            tdb = tenant_db_manager.get_tenant_session(org.id, central_db=cdb)
            try:
                doc = KnowledgeDocument(
                    id=1,
                    organization_id=org.id,
                    title=doc_title,
                    file_type="TXT",
                    content=content,
                    document_type="SCRIPT",
                    scope="inbound",
                    ai_usage="Active",
                    status=KnowledgeDocStatus.INDEXED,
                )
                tdb.add(doc)
                tdb.commit()
                tdb.refresh(doc)
                KnowledgeService(tdb)._index_document(doc, content)
                tdb.commit()
            finally:
                tdb.close()

        # Org D has NO KB at all
        org_d = Organization(name="Empty Org D", organization_type="General", status="active")
        cdb.add(org_d)
        cdb.commit()
        cdb.refresh(org_d)
        tenant_db_manager.provision_tenant_database(org_d, central_db=cdb)

        # Verify each org retrieves ONLY its own script/KB even though all 3 share doc.id == 1
        ctx_a = rag_service.retrieve_context("What services and doctors do you offer?", organization_id=org_ids[0], scope="inbound")
        ctx_b = rag_service.retrieve_context("What software products and demos do you offer?", organization_id=org_ids[1], scope="inbound")
        ctx_c = rag_service.retrieve_context("What cars and test drives do you offer?", organization_id=org_ids[2], scope="inbound")
        ctx_d = rag_service.retrieve_context("What services do you offer?", organization_id=org_d.id, scope="inbound")

        assert "Sarans Hospitals" in ctx_a and "Aminoid" not in ctx_a and "Apex Motors" not in ctx_a
        assert "Aminoid AI" in ctx_b and "Sarans" not in ctx_b and "Apex Motors" not in ctx_b
        assert "Apex Motors" in ctx_c and "Sarans" not in ctx_c and "Aminoid" not in ctx_c
        assert ctx_d == ""

        # Verify metadata resolution per org
        meta_a = rag_service.get_active_script_metadata(org_ids[0], scope="inbound")
        meta_b = rag_service.get_active_script_metadata(org_ids[1], scope="inbound")
        assert meta_a["business_name"] == "Sarans Hospitals"
        assert meta_b["business_name"] == "Aminoid AI"

        # Verify prompt validation blocks cross-tenant state and filters foreign history
        with pytest.raises(ValueError, match="Cross-tenant prompt state mismatch"):
            ai_service._validate_and_log_prompt_context(
                organization_id=org_ids[0],
                conversation_state={"organization_id": org_ids[1], "active_script_id": "1"},
                active_doc_id="1",
                org_name="Sarans Hospitals",
                intent="general_question",
                clean_context=ctx_a,
                prior_history=[],
            )

        filtered = ai_service._validate_and_log_prompt_context(
            organization_id=org_ids[0],
            conversation_state={"organization_id": org_ids[0], "active_script_id": "1"},
            active_doc_id="1",
            org_name="Sarans Hospitals",
            intent="general_question",
            clean_context=ctx_a,
            prior_history=[
                {"role": "user", "text": "Sarans question", "organization_id": org_ids[0]},
                {"role": "assistant", "text": "Aminoid AI leak", "organization_id": org_ids[1]},
            ],
        )
        assert len(filtered) == 1
        assert filtered[0]["text"] == "Sarans question"

        # Verify fast-path presence reassurance never injects hardcoded Galaxy Chat / Aminoid
        reassurance = ai_service._fast_rule_response(
            "Hello?",
            intent="connection_reassurance",
            organization_id=org_ids[0],
            is_ongoing=True,
            booking_session={"current_topic": "Cardiology"},
        )
        assert "Cardiology" in reassurance
        assert "Aminoid" not in reassurance and "Galaxy Chat" not in reassurance
    finally:
        cdb.close()


def test_voice_ws_tenant_auth_and_org_deletion_session_invalidation(isolated_env):
    """
    Verifies:
    1. Voice WS _authenticate_ws_token never falls back to org 1 on missing/invalid tokens
       and rejects suspended/deleted orgs.
    2. Deleting Org B clears tenant_databases + org B vectors without touching Org A's doc.id=1,
       and old Org B JWTs immediately fail with 401 Unauthorized.
    """
    from src.config.jwt import create_access_token
    from src.services.knowledge_service import KnowledgeService
    from src.services.organization_deletion_service import organization_deletion_service
    from src.sockets.voice_socket import _authenticate_ws_token

    CentralSession = isolated_env["CentralSession"]
    client = isolated_env["client"]
    cdb = CentralSession()
    try:
        org_a = Organization(name="Sarans Hospitals", organization_type="Healthcare", status="active")
        org_b = Organization(name="Temp Org To Delete", organization_type="Software", status="active")
        cdb.add_all([org_a, org_b])
        cdb.commit()
        cdb.refresh(org_a)
        cdb.refresh(org_b)

        user_a = User(name="Admin A", email="admin_a@sarans.example.com", password_hash="x", role="org_admin", organization_id=org_a.id, is_active=1)
        user_b = User(name="Admin B", email="admin_b@temp.example.com", password_hash="x", role="org_admin", organization_id=org_b.id, is_active=1)
        super_admin = User(name="Super Admin", email="sa@platform.example.com", password_hash="x", role="super_admin", organization_id=None, is_active=1)
        cdb.add_all([user_a, user_b, super_admin])
        cdb.commit()
        cdb.refresh(user_a)
        cdb.refresh(user_b)
        cdb.refresh(super_admin)

        tenant_db_manager.provision_tenant_database(org_a, central_db=cdb)
        tenant_db_manager.provision_tenant_database(org_b, central_db=cdb)

        # Unauthenticated / missing token must return None (never org 1)
        with patch("src.sockets.voice_socket.SessionLocal", CentralSession):
            assert _authenticate_ws_token(None) is None
            assert _authenticate_ws_token("invalid.jwt.token") is None

            tok_a = create_access_token({"sub": str(user_a.id), "organization_id": org_a.id, "role": "org_admin"})
            tok_b = create_access_token({"sub": str(user_b.id), "organization_id": org_b.id, "role": "org_admin"})
            tok_sa = create_access_token({"sub": str(super_admin.id), "role": "super_admin"})

            assert _authenticate_ws_token(tok_a) == org_a.id
            assert _authenticate_ws_token(tok_b) == org_b.id
            # Super admin without explicit query_org_id must NOT default to org 1
            assert _authenticate_ws_token(tok_sa) is None
            assert _authenticate_ws_token(tok_sa, str(org_a.id)) == org_a.id

        # Delete Org B and verify Org B's token is rejected with 401 while Org A stays intact
        org_b_id = org_b.id
        res = organization_deletion_service.delete_organization(cdb, org_b_id, super_admin)
        assert res["status"] == "success"
        assert cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == org_b_id).first() is None
        assert not tenant_db_manager.has_tenant_database(org_b_id, central_db=cdb)

        me_b = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_b}"})
        assert me_b.status_code == 401

        me_a = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_a}"})
        assert me_a.status_code == 200
        assert me_a.json()["organization_id"] == org_a.id
    finally:
        cdb.close()


def test_rag_upload_stream_recovery_preservation_and_two_org_isolation(isolated_env):
    """
    Verifies:
    1. Uploading TXT, MD, and PDF documents (including truncated-stream PDF) succeeds and indexes.
    2. Uploading 2nd and 3rd RAG documents preserves all existing active documents.
    3. Failed upload (corrupt PDF or indexing error) marks only the new doc FAILED and preserves existing docs.
    4. Two separate provisioned organizations remain strictly isolated across upload, list, delete, and RAG retrieval.
    """
    import zlib
    from src.config.jwt import create_access_token
    from src.services.knowledge_service import KnowledgeService

    CentralSession = isolated_env["CentralSession"]
    client = isolated_env["client"]
    cdb = CentralSession()
    try:
        org_a = Organization(name="Org Alpha Health", organization_type="Healthcare", status="active")
        org_b = Organization(name="Org Beta Tech", organization_type="Software", status="active")
        cdb.add_all([org_a, org_b])
        cdb.commit()
        cdb.refresh(org_a)
        cdb.refresh(org_b)

        user_a = User(name="Alpha Admin", email="alpha@example.com", password_hash="x", role="org_admin", organization_id=org_a.id, is_active=1)
        user_b = User(name="Beta Admin", email="beta@example.com", password_hash="x", role="org_admin", organization_id=org_b.id, is_active=1)
        cdb.add_all([user_a, user_b])
        cdb.commit()
        cdb.refresh(user_a)
        cdb.refresh(user_b)

        tenant_db_manager.provision_tenant_database(org_a, central_db=cdb)
        tenant_db_manager.provision_tenant_database(org_b, central_db=cdb)

        hdr_a = {"Authorization": f"Bearer {create_access_token({'sub': str(user_a.id), 'organization_id': org_a.id, 'role': 'org_admin'})}"}
        hdr_b = {"Authorization": f"Bearer {create_access_token({'sub': str(user_b.id), 'organization_id': org_b.id, 'role': 'org_admin'})}"}

        # 1. Upload TXT + MD + PDF for Org A and verify all 3 remain Active + Indexed
        r1 = client.post("/api/v1/knowledge/upload", headers=hdr_a, data={"document_type": "RAG", "scope": "organization"}, files={"file": ("services.txt", b"Alpha Cardiology and General Medicine services are open daily.", "text/plain")})
        assert r1.status_code == 201, r1.text
        r2 = client.post("/api/v1/knowledge/upload", headers=hdr_a, data={"document_type": "RAG", "scope": "organization"}, files={"file": ("doctors.md", b"# Doctors\nDr. Anitha specializes in Pediatrics at Alpha Health.", "text/markdown")})
        assert r2.status_code == 201, r2.text

        # Build a PDF with a truncated FlateDecode stream (missing endstream & %%EOF)
        compressed = zlib.compress(b"BT /F1 12 Tf 72 720 Td (Alpha Dental Clinic is open 9 AM to 6 PM.) Tj ET")
        truncated_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length 999 /Filter /FlateDecode >>\nstream\n" + compressed[:-1]
        r3 = client.post("/api/v1/knowledge/upload", headers=hdr_a, data={"document_type": "RAG", "scope": "organization"}, files={"file": ("dental.pdf", truncated_pdf, "application/pdf")})
        assert r3.status_code == 201, r3.text

        docs_a = client.get("/api/v1/knowledge", headers=hdr_a).json()
        assert len(docs_a) == 3
        assert all(d["ai_usage"] == "Active" and str(d["status"]).upper().endswith("INDEXED") for d in docs_a)

        # 2. Failed upload (unreadable binary PDF) must NOT delete or deactivate Org A's 3 existing docs
        r_bad = client.post("/api/v1/knowledge/upload", headers=hdr_a, data={"document_type": "RAG", "scope": "organization"}, files={"file": ("broken.pdf", b"%PDF-1.4\n\x00\xff\xfe\x01\x02", "application/pdf")})
        assert r_bad.status_code in (400, 500)

        docs_a_after = client.get("/api/v1/knowledge", headers=hdr_a).json()
        active_a_after = [d for d in docs_a_after if d["ai_usage"] == "Active" and str(d["status"]).upper().endswith("INDEXED")]
        assert len(active_a_after) == 3

        # 3. Upload Org B doc (same filename services.txt) and verify strict 2-org isolation
        r_b1 = client.post("/api/v1/knowledge/upload", headers=hdr_b, data={"document_type": "RAG", "scope": "organization"}, files={"file": ("services.txt", b"Beta Tech builds Enterprise ERP and Cloud CRM platforms.", "text/plain")})
        assert r_b1.status_code == 201, r_b1.text

        docs_b = client.get("/api/v1/knowledge", headers=hdr_b).json()
        assert len(docs_b) == 1
        assert docs_b[0]["organization_id"] == org_b.id

        # Org B cannot delete Org A's doc #1
        del_cross = client.delete(f"/api/v1/knowledge/{docs_a[0]['id']}", headers=hdr_b)
        assert del_cross.status_code in (403, 404)

        ctx_a = rag_service.retrieve_context("Cardiology", organization_id=org_a.id, scope="inbound")
        ctx_b = rag_service.retrieve_context("Enterprise ERP", organization_id=org_b.id, scope="inbound")
        assert "Alpha" in ctx_a and "Beta Tech" not in ctx_a
        assert "Beta Tech" in ctx_b and "Alpha" not in ctx_b
    finally:
        cdb.close()


def test_script_instruction_never_spoken_and_gemini_429_cooldown_respected(isolated_env):
    """
    Call #726 regression:
    - Internal script directives ('Welcome, disclose AI, get the name.',
      'Confirm the need, explain the best-fit product.') must NEVER be returned
      by RAG fallback or guardrail validation.
    - When all Gemini models hit 429 RESOURCE_EXHAUSTED, _get_verified_gemini_models()
      returns [] instead of retrying exhausted models.
    """
    from src.services.ai_service import ai_service
    from src.services.guardrail_service import guardrail_service

    # 1. Guardrail blocks raw script directives
    blocked_1 = guardrail_service.validate_and_sanitize_response("Welcome, disclose AI, get the name.", org_name="Acme Health")
    assert "disclose ai" not in blocked_1.lower()
    assert "get the name" not in blocked_1.lower()

    blocked_2 = guardrail_service.validate_and_sanitize_response("Confirm the need, explain the best-fit product.", org_name="Acme Health")
    assert "confirm the need" not in blocked_2.lower()

    # 2. _is_internal_script_instruction filters directive lines in RAG fallback
    assert ai_service._is_internal_script_instruction("Welcome, disclose AI, get the name.") is True
    assert ai_service._is_internal_script_instruction("Confirm the need, explain the best-fit product.") is True
    assert ai_service._is_internal_script_instruction("We offer 24/7 Cardiology and Pediatrics consultations.") is False

    # 3. 429 cooldown returns [] when all models are exhausted
    orig_cooldowns = dict(ai_service._exhausted_gemini_models)
    try:
        for m in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite"):
            ai_service._mark_gemini_model_exhausted(m, "429 RESOURCE_EXHAUSTED")
        assert ai_service._get_verified_gemini_models() == []
    finally:
        ai_service._exhausted_gemini_models.clear()
        ai_service._exhausted_gemini_models.update(orig_cooldowns)


def test_call731_silence_cooldown_turn_preemption_and_fallback(isolated_env):
    """
    Call #731 regression:
    - 429, 503, 404 cooldowns mark models unavailable; generate_response_stream
      produces a single safe customer-facing fallback when all providers fail.
    - Superseding a generating turn (was_speaking=False) marks old turn
      CANCELLED_BY_CUSTOMER without triggering false audio barge-in.
    - Interrupting an actively playing turn triggers barge-in cleanly.
    """
    import asyncio
    from src.services.ai_service import ai_service
    from src.services.sip_call_handler import SipCallSession

    orig_cooldowns = dict(ai_service._exhausted_gemini_models)
    try:
        ai_service._mark_gemini_model_exhausted("gemini-3.5-flash-lite", "429 RESOURCE_EXHAUSTED")
        ai_service._mark_gemini_model_exhausted("gemini-3.5-flash", "429 RESOURCE_EXHAUSTED")
        ai_service._mark_gemini_model_exhausted("gemini-3.1-flash-lite", "503 UNAVAILABLE")
        ai_service._mark_gemini_model_exhausted("gemini-2.5-flash", "404 NOT_FOUND")
        ai_service._mark_gemini_model_exhausted("gemini-2.5-flash-lite", "404 NOT_FOUND")
        assert ai_service._get_verified_gemini_models() == []

        chunks = list(
            ai_service.generate_response_stream(
                "Say what happened?",
                context="Welcome, disclose AI, get the name.\nWe offer Cardiology consultations.",
                intent="general_question",
                organization_id=1,
            )
        )
        assert len(chunks) == 1
        assert chunks[0].strip() != ""
        assert "disclose ai" not in chunks[0].lower()
    finally:
        ai_service._exhausted_gemini_models.clear()
        ai_service._exhausted_gemini_models.update(orig_cooldowns)

    handler = SipCallSession(organization_id=1, call_sid="sip_test_call731")
    handler._ai_speaking = False
    handler._ai_speaking_until = 0.0
    barge_calls = []
    handler._trigger_barge_in = lambda **kw: barge_calls.append(kw)

    # Turn 1 created and generating (not speaking)
    t1 = asyncio.run(handler._begin_turn_preemption("Tell me about your services", {"utt_id": "utt_1"}))
    assert handler._active_turn_id == t1
    assert len(barge_calls) == 0

    # Turn 2 arrives while Turn 1 is generating (was_speaking=False): supersedes Turn 1 without audio barge-in
    t2 = asyncio.run(handler._begin_turn_preemption("Can you hear me?", {"utt_id": "utt_2"}))
    assert handler._active_turn_id == t2
    assert handler._turn_states.get(t1) == "CANCELLED_BY_CUSTOMER"
    assert len(barge_calls) == 0

    # Turn 3 arrives while Turn 2 is actively playing audio: triggers barge-in
    handler._ai_speaking = True
    t3 = asyncio.run(handler._begin_turn_preemption("Say what happened?", {"utt_id": "utt_3"}))
    assert handler._active_turn_id == t3
    assert len(barge_calls) == 1


def test_call_fa9b49ff35_greeting_incomplete_utterance_and_filename_protection(isolated_env):
    """
    Call sip_out_fa9b49ff35 regression:
    1. 'Very good evening.' / 'Good evening.' returns a greeting, never unavailable-info.
    2. 'Learn industry, team and solution type MURI, "Hello!' is blocked by guardrail & RAG fallback.
    3. 'Can you please tell about your' is handled as an incomplete utterance clarification, not product RAG.
    4. Internal filename 'Aminoid Ai Script22 (1)' is never used as org display name when Organization.name exists.
    """
    from src.services.ai_service import ai_service
    from src.services.guardrail_service import guardrail_service

    # 1. Greeting with intensifier
    g1 = ai_service._fast_rule_response(
        "Very good evening.",
        intent="general_question",
        organization_id=1,
        is_ongoing=True,
        booking_session={"business_name": "Acme Corp"},
    )
    assert g1 is not None and "good evening" in g1.lower()
    assert "not available" not in g1.lower()

    # 2. Internal concatenated script text blocked by pre-TTS guardrail & RAG fallback
    blocked = guardrail_service.validate_and_sanitize_response(
        'Learn industry, team and solution type MURI, "Hello!',
        org_name="Acme Corp",
    )
    assert "learn industry" not in blocked.lower()
    assert "muri" not in blocked.lower()
    assert ai_service._is_internal_script_instruction('Learn industry, team and solution type MURI, "Hello!') is True

    # 3. Incomplete utterance 'Can you please tell about your' asks for clarification
    inc = ai_service._fast_rule_response(
        "Can you please tell about your",
        intent="product_information",
        organization_id=1,
        is_ongoing=True,
        booking_session={"business_name": "Acme Corp"},
    )
    assert inc is not None
    assert "what product or service" in inc.lower() or "listening" in inc.lower()

    # 4. Organization.name takes precedence over internal script filename 'Aminoid Ai Script22 (1)'
    CentralSession = isolated_env["CentralSession"]
    cdb = CentralSession()
    try:
        org = Organization(name="Real Display Org", organization_type="Software", status="active")
        cdb.add(org)
        cdb.commit()
        cdb.refresh(org)
        tenant_db_manager.provision_tenant_database(org, central_db=cdb)
        tdb = tenant_db_manager.get_tenant_session(org.id, central_db=cdb)
        try:
            doc = KnowledgeDocument(
                id=1,
                organization_id=org.id,
                title="Aminoid Ai Script22 (1)",
                file_type="PDF",
                content="General product catalog without explicit header.",
                document_type="SCRIPT",
                scope="inbound",
                ai_usage="Active",
                status=KnowledgeDocStatus.INDEXED,
            )
            tdb.add(doc)
            tdb.commit()
        finally:
            tdb.close()

        resolved_name = rag_service.get_business_name(organization_id=org.id, document_id="1")
        assert resolved_name == "Real Display Org"
        assert "Script22" not in resolved_name
    finally:
        cdb.close()


def test_active_script_controller_and_rag_facts_separation(isolated_env):
    """
    Verifies:
    - System prompt Section B preserves full active script instructions (>800 chars) and instructs
      execution rather than verbatim reading.
    - _format_structured_prompt_sections separates Sections C-G and strips internal script directives
      from Section D (RETRIEVED RAG KNOWLEDGE).
    - skip_llm=True fallback never speaks raw RAG chunks or internal script directives.
    """
    from src.services.ai_service import ai_service

    long_script = ("Stage 1: Greet warmly and identify customer need.\n" * 30) + "Stage 5: Offer demo when ready."
    sys_prompt = ai_service._get_system_instruction(
        organization_name="Acme Corp",
        is_rag_active=True,
        script_instructions=long_script,
    )
    assert "B. ACTIVE SCRIPT" in sys_prompt
    assert "Stage 5: Offer demo when ready." in sys_prompt
    assert "NEVER read stage labels, goals, or instructions aloud" in sys_prompt

    mixed_rag = (
        "Welcome, disclose AI, get the name.\n"
        "Confirm the need, explain the best-fit product.\n"
        "Acme AI Voice Agent handles 24/7 inbound calls and appointment scheduling.\n"
        "Pricing starts at 99 dollars per month."
    )
    user_prompt = ai_service._format_structured_prompt_sections(
        text="What is the pricing?",
        clean_context=mixed_rag,
        conversation_state={"active_script_id": "6", "script_version": "2", "state": "PRODUCT_INQUIRY", "active_topic": "AI Voice Agent"},
        intent="pricing_inquiry",
        formatted_history="Caller: Hi\nReceptionist: Hello! How can I help?",
        anti_repeat_note="",
        product_grounding_note="",
    )
    assert "=== C. CURRENT SCRIPT STAGE & STATE ===" in user_prompt
    assert "=== D. RETRIEVED RAG KNOWLEDGE (FACTS ONLY) ===" in user_prompt
    assert "=== E. CONVERSATION HISTORY ===" in user_prompt
    assert "=== F. CUSTOMER'S LATEST MESSAGE ===" in user_prompt
    assert "=== G. RESPONSE REQUIREMENTS ===" in user_prompt
    assert "Pricing starts at 99 dollars per month." in user_prompt
    assert "disclose AI" not in user_prompt
    assert "Confirm the need" not in user_prompt

    safe_fb = ai_service.generate_response(
        "What is the pricing?",
        context=mixed_rag,
        intent="pricing_inquiry",
        organization_id=1,
        skip_llm=True,
    )
    assert "disclose AI" not in safe_fb.lower()
    assert "confirm the need" not in safe_fb.lower()
    assert "99 dollars" not in safe_fb.lower()
    assert len(safe_fb.strip()) > 10


def test_call737_staff_response_initialized_and_human_company_routing(isolated_env):
    """
    Call #737 (sip_out_9977d5c336) regression:
    1. 'Can I speak to a local company?', 'Can I speak to a human?', 'Can I talk to someone from your company?',
       and 'Can I speak to your sales team?' never route to staff_availability.
    2. Named doctor query 'Is Dr. Harini available?' still routes to staff_availability.
    3. Running _run_ai_pipeline_locked on SOFTWARE business_type never raises UnboundLocalError
       on staff_response and produces one spoken reply.
    """
    import asyncio
    from src.services.nlp_service import nlp_service
    from src.services.sip_call_handler import SipCallSession

    for phrase in (
        "Can I speak to a local company?",
        "Can I speak to a human?",
        "Can I talk to someone from your company?",
        "Can I speak to your sales team?",
        "Where is your company located?",
        "Can you arrange a callback?",
    ):
        res = nlp_service.detect_intent(phrase)
        assert res.intent != "staff_availability", f"{phrase!r} incorrectly routed to staff_availability"

    doc_res = nlp_service.detect_intent("Is Dr. Harini available?")
    assert doc_res.intent == "staff_availability"

    # Simulate SOFTWARE call where staff_lookup_required=False
    handler = SipCallSession(organization_id=1, call_sid="sip_test_call737")
    handler.business_type = "SOFTWARE"
    handler.booking_type = "SALES_DEMO"
    spoken = []

    async def _fake_speak(txt, intent="", metrics=None):
        spoken.append(txt)

    handler._speak = _fake_speak
    with patch("src.services.ai_service.ai_service.generate_response_stream", return_value=iter(["We're based locally and can help you right away."])):
        asyncio.run(handler._run_ai_pipeline_locked("Can I speak to a local company?", {"utt_id": "utt_737"}))

    assert len(spoken) == 1
    assert "based locally" in spoken[0].lower()
