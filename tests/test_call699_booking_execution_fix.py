"""
Regression tests for Call #699 (sip_out_bfa88f883a) booking execution fix:
- Fixes NameError: name 'txt_lower' is not defined in _execute_db_booking()
- Verifies SALES_DEMO confirmation execution ("Yeah. Confirm.", "Please confirm.")
- Verifies real DB persistence, commit verification, real appointment_id return
- Verifies idempotent duplicate-confirmation & barge-in protection
- Verifies DB failure recovery and truthful failure messaging
- Verifies SALES_DEMO does not invoke doctor directory
"""
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config.database import Base
from src.models.appointment import Appointment, AppointmentStatus
from src.services.booking_state_service import BookingStateService, BookingSession, BookingState


def _make_sqlite_session_factory():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine), engine


def _future_iso_date(days_ahead: int = 2) -> str:
    return (datetime.now() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")


def _make_ready_sales_demo_session(session_id: str = "sip_out_bfa88f883a") -> BookingSession:
    sess = BookingSession(session_id=session_id, call_sid=session_id)
    sess.caller_phone = "9342319301"
    sess.organization_id = 1
    sess.booking_type = "SALES_DEMO"
    sess.business_type = "SOFTWARE"
    sess.business_name = "Aminoid AI"
    sess.date = _future_iso_date(2)
    sess.time = "11:00 AM"
    sess.patient_name = "Sanjay"
    sess.contact_number = "9342319301"
    sess.email = "sanjaykumar@gmail.com"
    sess.availability_verified = True
    sess.state = BookingState.WAITING_FOR_CONFIRMATION
    return sess


def test_1_execute_db_booking_ordinary_confirmation():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test1")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}):
        resp = svc._execute_db_booking(sess)

    assert sess.booking_confirmed is True
    assert sess.is_completed is True
    assert sess.state == BookingState.BOOKING_CONFIRMED
    assert isinstance(sess.appointment_id, int) and sess.appointment_id > 0
    assert f"#{sess.appointment_id}" in resp

    db = SessionFactory()
    try:
        row = db.query(Appointment).filter(Appointment.id == sess.appointment_id).first()
        assert row is not None
        assert row.customer == "Sanjay"
        assert row.status == AppointmentStatus.CONFIRMED
    finally:
        db.close()
        engine.dispose()


def test_2_cancellation_intent_check_with_defined_normalized_text():
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test2")
    # Must NOT raise NameError: name 'txt_lower' is not defined
    resp = svc._execute_db_booking(sess, request_text="Please cancel this")
    assert sess.booking_confirmed is False
    assert sess.appointment_id is None
    assert sess.state == BookingState.WAITING_FOR_CONFIRMATION
    assert "cancel" in resp.lower()


def test_3_yeah_confirm_executes_real_db_booking():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test3")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}):
        resp = svc.process_booking_turn("Yeah, confirm.", sess)

    assert sess.booking_confirmed is True
    assert sess.is_completed is True
    assert sess.state == BookingState.BOOKING_CONFIRMED
    assert sess.appointment_id is not None and sess.appointment_id > 0
    assert f"#{sess.appointment_id}" in resp
    engine.dispose()


def test_4_please_confirm_executes_real_db_booking():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test4")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}):
        resp = svc.process_booking_turn("Please confirm.", sess)

    assert sess.booking_confirmed is True
    assert sess.state == BookingState.BOOKING_CONFIRMED
    assert sess.appointment_id is not None and sess.appointment_id > 0
    assert f"#{sess.appointment_id}" in resp
    engine.dispose()


def test_5_and_9_duplicate_confirmation_is_idempotent_no_duplicate_db_rows():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test5")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}):
        resp1 = svc.process_booking_turn("Yeah. Confirm.", sess)
        first_id = sess.appointment_id
        resp2 = svc.process_booking_turn("Please confirm.", sess)
        resp3 = svc._execute_db_booking(sess, request_text="Confirm")

    assert first_id is not None and first_id > 0
    assert sess.appointment_id == first_id
    assert f"#{first_id}" in resp1
    assert f"#{first_id}" in resp2
    assert f"#{first_id}" in resp3

    db = SessionFactory()
    try:
        rows = db.query(Appointment).all()
        assert len(rows) == 1
    finally:
        db.close()
        engine.dispose()


def test_6_customer_interruption_during_booking_processing_preserves_state():
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test6")
    sess.state = BookingState.BOOKING_PROCESSING
    sess.booking_data["_booking_in_progress"] = True

    resp = svc.process_booking_turn("Please confirm.", sess)
    assert "one moment" in resp.lower() or "processing" in resp.lower()
    assert sess.patient_name == "Sanjay"
    assert sess.email == "sanjaykumar@gmail.com"
    assert sess.date is not None


def test_7_db_success_commits_and_returns_verified_id():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test7")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}):
        resp = svc._execute_db_booking(sess, request_text="Yeah. Confirm.")

    db = SessionFactory()
    try:
        row = db.query(Appointment).filter(Appointment.id == sess.appointment_id).first()
        assert row is not None
        assert row.email == "sanjaykumar@gmail.com"
        assert row.phone == "9342319301"
        assert row.staff == "Representative"
        assert row.department == "Sales Team"
        assert f"#{row.id}" in resp
    finally:
        db.close()
        engine.dispose()


def test_8_db_failure_retains_recoverable_details_and_returns_truthful_failure():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test8")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}), \
         patch("src.services.appointment_service.AppointmentService.create_appointment", side_effect=RuntimeError("DB write timeout")):
        resp = svc._execute_db_booking(sess, request_text="Yeah. Confirm.")

    assert sess.booking_confirmed is False
    assert sess.is_completed is False
    assert sess.appointment_id is None
    assert sess.state == BookingState.WAITING_FOR_CONFIRMATION
    assert sess.patient_name == "Sanjay"
    assert sess.email == "sanjaykumar@gmail.com"
    assert sess.contact_number == "9342319301"
    assert "issue" in resp.lower() or "saved your details" in resp.lower()
    assert "#" not in resp
    engine.dispose()


def test_10_booking_id_not_returned_if_persistence_returns_invalid_id():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test10")

    fake_appt = MagicMock()
    fake_appt.id = None

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}), \
         patch("src.services.appointment_service.AppointmentService.create_appointment", return_value=fake_appt):
        resp = svc._execute_db_booking(sess, request_text="Confirm")

    assert sess.booking_confirmed is False
    assert sess.is_completed is False
    assert sess.appointment_id is None
    assert "#" not in resp
    engine.dispose()


def test_11_sales_demo_does_not_invoke_doctor_directory():
    SessionFactory, engine = _make_sqlite_session_factory()
    svc = BookingStateService()
    sess = _make_ready_sales_demo_session("call699_test11")

    with patch("src.config.database.SessionLocal", SessionFactory), \
         patch("src.routes.availability_routes.get_current_business_datetime", return_value=datetime.now()), \
         patch("src.routes.availability_routes.get_available_slots", return_value={"available_slots": []}), \
         patch.object(svc, "validate_doctor_against_db", side_effect=AssertionError("Should not invoke doctor directory for SALES_DEMO")):
        resp = svc._execute_db_booking(sess, request_text="Please confirm.")

    assert sess.booking_confirmed is True
    assert "doctor" not in resp.lower()
    assert sess.appointment_id is not None and sess.appointment_id > 0
    engine.dispose()
