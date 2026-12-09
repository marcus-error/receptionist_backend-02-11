from types import SimpleNamespace
from unittest.mock import patch

from src.services.booking_state_service import BookingSession, BookingState, booking_state_service


def _make_hospital_session(call_sid: str = "call_hosp_684") -> BookingSession:
    sess = BookingSession(
        session_id=f"sess_{call_sid}",
        conversation_id=f"conv_{call_sid}",
        call_sid=call_sid,
        organization_id=1,
        business_type="HOSPITAL",
        booking_type="HOSPITAL_APPOINTMENT",
        business_name="Test Hospital",
    )
    sess.caller_phone = "+919876543210"
    return sess


def test_01_department_selection_general_medicine_advances_state():
    sess = _make_hospital_session()
    sess.state = BookingState.WAITING_FOR_DOCTOR
    sess.last_asked_field = "doctor"

    with patch("src.services.entity_validation_service.entity_validation_service") as mock_ev, \
         patch.object(booking_state_service, "get_organization_services_and_departments", return_value=["General Medicine", "Cardiology"]):
        mock_ev.validate_entity.return_value = SimpleNamespace(
            is_verified=True,
            is_role_category=False,
            is_ambiguous=False,
            entity_type="department",
            verified_name="General Medicine",
            role_or_specialty="General Medicine",
            staff_id=None,
            reason="matched_db_department",
        )
        booking_state_service.extract_slots("I need to consult a general medicine.", sess)

    assert sess.department == "General Medicine"
    assert sess.state != BookingState.WAITING_FOR_DOCTOR
    assert sess.state == BookingState.WAITING_FOR_DATE


def test_02_ambiguous_cancel_general_medicine_asks_clarification_and_handles_both_branches():
    # Branch A: change department
    sess = _make_hospital_session("call_cancel_dept")
    sess.state = BookingState.WAITING_FOR_DATE
    sess.department = "General Medicine"
    with patch.object(booking_state_service, "get_organization_services_and_departments", return_value=["General Medicine", "Cardiology"]):
        reply1 = booking_state_service.process_booking_turn("I need to cancel the general medicine.", sess)
    assert "cancel an existing appointment" in reply1.lower()
    assert "change the department" in reply1.lower()

    reply2 = booking_state_service.process_booking_turn("I would like to change the department", sess)
    assert sess.department is None
    assert sess.state == BookingState.WAITING_FOR_DOCTOR
    assert "which department" in reply2.lower()

    # Branch B: cancel existing appointment
    sess_b = _make_hospital_session("call_cancel_appt")
    with patch.object(booking_state_service, "get_organization_services_and_departments", return_value=["General Medicine"]):
        r1 = booking_state_service.process_booking_turn("I need to cancel the general medicine.", sess_b)
    assert "cancel an existing appointment" in r1.lower()
    r2 = booking_state_service.process_booking_turn("Cancel an existing appointment", sess_b)
    assert sess_b.booking_data.get("cancel_existing_confirmed_intent") is True
    assert "phone number or full name" in r2.lower()


def test_03_04_05_phone_confirmation_and_optional_email_skip_no_contamination():
    sess = _make_hospital_session("call_phone_email")
    sess.state = BookingState.COLLECTING_PHONE
    sess.booking_data["caller_id_suggested"] = True
    sess.last_asked_field = "contact_number"
    sess.patient_name = "Ravi Kumar"
    sess.date = "2026-12-10"
    sess.time = "3:00 PM"
    sess.doctor = "Dr. Meena"
    sess.doctor_id = 5
    sess.availability_verified = True

    # "No. You can use this number." confirms caller_phone and advances to COLLECTING_EMAIL
    reply_phone = booking_state_service.process_booking_turn("No. You can use this number.", sess)
    assert sess.contact_number == "+919876543210"
    assert sess.state == BookingState.COLLECTING_EMAIL
    assert "email" in reply_phone.lower()

    # Repeating "You can use this number" during COLLECTING_EMAIL must NOT contaminate email
    reply_repeat = booking_state_service.process_booking_turn("You can use this number.", sess)
    assert not sess.email
    assert "optional" in reply_repeat.lower()
    assert "skip" in reply_repeat.lower()

    # "You can proceed without email" skips email cleanly and advances to confirmation
    reply_skip = booking_state_service.process_booking_turn("You can proceed without email.", sess)
    assert sess.booking_data.get("email_declined") is True
    assert sess.email is None
    assert sess.state != BookingState.COLLECTING_EMAIL
    assert "email" not in reply_skip.lower() or "confirm" in reply_skip.lower()


def test_06_internal_label_appointment_duration_never_leaks_into_prompt():
    sess = _make_hospital_session("call_label_leak")
    sess.service = "Appointment Duration"
    sess.state = BookingState.BOOKING_STARTED
    reply = booking_state_service.process_booking_turn("I want to book an appointment", sess)
    assert "appointment duration" not in reply.lower()


def test_07_today_0630_pm_extracts_date_and_time():
    sess = _make_hospital_session("call_today_630")
    booking_state_service.extract_slots("Today is 06:30 PM.", sess)
    assert sess.date is not None
    assert sess.time == "6:30 PM"
