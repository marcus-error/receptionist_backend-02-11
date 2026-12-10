"""Tests for Dashboard Search Bar and Notification Bell APIs with strict tenant isolation."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.app import fastapi_app
from src.config.database import Base, get_central_db, get_db
from src.models.appointment import Appointment
from src.models.call_log import CallLog
from src.models.notification_log import NotificationLog
from src.services.tenant_db_service import tenant_db_manager


@pytest.fixture()
def search_notif_env(tmp_path):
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


def test_dashboard_search_calls_appointments_users_and_isolation(search_notif_env):
    client: TestClient = search_notif_env["client"]
    org_a = _signup(client, "Alpha Clinic", "Alice Alpha", "alice@alpha-search.example.com")
    org_b = _signup(client, "Beta Clinic", "Bob Beta", "bob@beta-search.example.com")

    org_a_id = org_a["organization"]["id"]
    org_b_id = org_b["organization"]["id"]
    headers_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    tdb_a = tenant_db_manager.get_tenant_session(org_a_id)
    tdb_b = tenant_db_manager.get_tenant_session(org_b_id)
    try:
        tdb_a.add(CallLog(call_sid="c_a1", caller_name="Ravi Kumar", caller_phone="9876501234", organization_id=org_a_id, status="completed"))
        tdb_a.add(Appointment(customer="Meera Nair", phone="9876509999", department="Cardiology", staff="Dr. Rao", appointment_date="2026-12-15", appointment_time="10:30 AM", organization_id=org_a_id))
        tdb_a.commit()

        tdb_b.add(CallLog(call_sid="c_b1", caller_name="Zack Secret", caller_phone="9999988888", organization_id=org_b_id, status="completed"))
        tdb_b.add(Appointment(customer="Beta Patient", phone="9999977777", department="Dental", staff="Dr. Lee", appointment_date="2026-12-16", appointment_time="11:00 AM", organization_id=org_b_id))
        tdb_b.commit()
    finally:
        tdb_a.close()
        tdb_b.close()

    # 1. Search by caller phone number
    res_phone = client.get("/api/v1/dashboard/search", params={"q": "9876501234"}, headers=headers_a).json()
    assert len(res_phone["calls"]) == 1
    assert res_phone["calls"][0]["title"] == "Ravi Kumar"
    assert res_phone["calls"][0]["route"] == "/admin/live-calls"

    # 2. Search by customer name
    res_cust = client.get("/api/v1/dashboard/search", params={"q": "Ravi"}, headers=headers_a).json()
    assert len(res_cust["calls"]) == 1

    # 3. Search for an appointment
    res_appt = client.get("/api/v1/dashboard/search", params={"q": "Meera"}, headers=headers_a).json()
    assert len(res_appt["appointments"]) == 1
    assert res_appt["appointments"][0]["route"] == "/admin/appointments"

    # 4. Search for an existing user
    res_user = client.get("/api/v1/dashboard/search", params={"q": "Alice"}, headers=headers_a).json()
    assert len(res_user["users"]) == 1
    assert res_user["users"][0]["route"] == "/admin/user-management"

    # 5. Non-existing record
    res_none = client.get("/api/v1/dashboard/search", params={"q": "NoSuchRecordXYZ"}, headers=headers_a).json()
    assert res_none["total"] == 0

    # 6. Organisation isolation: Org A cannot find Org B's caller, appointment, or user
    res_cross = client.get("/api/v1/dashboard/search", params={"q": "Zack"}, headers=headers_a).json()
    assert res_cross["total"] == 0
    res_cross_user = client.get("/api/v1/dashboard/search", params={"q": "Bob"}, headers=headers_a).json()
    assert len(res_cross_user["users"]) == 0
    # Org B can see its own records
    res_b = client.get("/api/v1/dashboard/search", params={"q": "Zack"}, headers=headers_b).json()
    assert len(res_b["calls"]) == 1


def test_notifications_list_unread_mark_read_empty_and_isolation(search_notif_env):
    client: TestClient = search_notif_env["client"]
    CentralSession = search_notif_env["CentralSession"]

    org_a = _signup(client, "Alpha Clinic", "Alice Alpha", "alice@alpha-notif.example.com")
    org_b = _signup(client, "Beta Clinic", "Bob Beta", "bob@beta-notif.example.com")

    org_a_id = org_a["organization"]["id"]
    org_b_id = org_b["organization"]["id"]
    headers_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    # Empty state for Org A before any notifications exist
    empty_a = client.get("/api/v1/notification-logs", headers=headers_a).json()
    assert empty_a["logs"] == []
    assert empty_a["unread_count"] == 0

    cdb = CentralSession()
    try:
        n_a1 = NotificationLog(
            organization_id=org_a_id,
            appointment_id=10,
            recipient_type="customer",
            recipient_name="Meera Nair",
            channel="email",
            action="created",
            subject="Appointment Confirmed",
            message_body="Your appointment is confirmed for tomorrow.",
            status="sent",
            is_read=False,
        )
        n_b1 = NotificationLog(
            organization_id=org_b_id,
            appointment_id=20,
            recipient_type="customer",
            recipient_name="Beta Patient",
            channel="whatsapp",
            action="created",
            subject="Beta Secret Notification",
            message_body="Beta private message",
            status="sent",
            is_read=False,
        )
        cdb.add_all([n_a1, n_b1])
        cdb.commit()
        cdb.refresh(n_a1)
        cdb.refresh(n_b1)
        n_a1_id, n_b1_id = n_a1.id, n_b1.id
    finally:
        cdb.close()

    # Org A sees only its own notification & unread_count == 1
    res_a = client.get("/api/v1/notification-logs", headers=headers_a).json()
    assert len(res_a["logs"]) == 1
    assert res_a["logs"][0]["id"] == n_a1_id
    assert res_a["logs"][0]["is_read"] is False
    assert res_a["unread_count"] == 1

    # Org B's notification cannot be marked read by Org A
    cross_read = client.post(f"/api/v1/notification-logs/{n_b1_id}/read", headers=headers_a)
    assert cross_read.status_code == 404

    # Mark Org A's notification as read and verify persistence on refresh
    mark_res = client.post(f"/api/v1/notification-logs/{n_a1_id}/read", headers=headers_a)
    assert mark_res.status_code == 200
    assert mark_res.json()["is_read"] is True

    refreshed_a = client.get("/api/v1/notification-logs", headers=headers_a).json()
    assert refreshed_a["logs"][0]["is_read"] is True
    assert refreshed_a["unread_count"] == 0

    # Org B's unread notification remains untouched
    res_b = client.get("/api/v1/notification-logs", headers=headers_b).json()
    assert len(res_b["logs"]) == 1
    assert res_b["logs"][0]["id"] == n_b1_id
    assert res_b["unread_count"] == 1
