import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.services.nlp_service import (
    nlp_service,
    INTENT_DEMO_REJECTION,
    INTENT_DEMO_REQUEST,
    INTENT_PRODUCT_INFORMATION,
    INTENT_SERVICE_INFORMATION,
)
from src.services.booking_state_service import (
    booking_state_service,
    BookingSession,
    BookingState,
    is_valid_location_candidate,
    parse_spoken_location,
)


def test_1_feature_inquiry_intent_classification():
    """Test 1: Feature inquiry must be classified as product_info / service inquiry, not demo booking or staff lookup."""
    queries = [
        "Yeah. I want to know about our features. Please explain.",
        "Tell me about your AI Voice Agent features.",
        "No. I want to know about your AI engine features.",
        "Can you explain the features of your AI voice agent?",
        "What capabilities do you have?",
        "Tell me about your features",
        "Explain your voice agent features",
        "What features does your software have?",
    ]
    for q in queries:
        intent = nlp_service.detect_intent(q).intent
        assert intent in (INTENT_PRODUCT_INFORMATION, INTENT_SERVICE_INFORMATION, "product_information", "general_question"), (
            f"Query '{q}' misclassified as {intent}"
        )
        assert intent != "demo_booking", f"Query '{q}' should not be demo_booking"
        assert intent != "doctor_information", f"Query '{q}' should not be doctor_information"
        assert intent != "staff_lookup", f"Query '{q}' should not be staff_lookup"


def test_2_followup_ai_engine_does_not_activate_booking():
    """Test 2: Asking about AI engine or features during IDLE state must NOT activate demo booking."""
    session = BookingSession()
    assert session.state == BookingState.IDLE
    assert not session.is_active()

    # Caller asks about features
    booking_state_service.extract_slots("Yeah. I want to know about our features. Please explain.", session)
    assert session.state == BookingState.IDLE
    assert not session.is_active()
    assert not session.booking_consent

    # Follow-up asking about AI engine
    booking_state_service.extract_slots("No. I want to know about your AI engine features.", session)
    assert session.state == BookingState.IDLE
    assert not session.is_active()
    assert not session.booking_consent


def test_3_customer_rejects_demo():
    """Test 3: Customer rejects demo ('No. I don't want any demo.'). Classified as demo_rejection and resets booking session."""
    rejection_phrases = [
        "No. I don't want any demo.",
        "No, I don't want a demo.",
        "I don't want a demo",
        "No demo",
        "I just want information",
        "Don't book anything",
        "I am not looking to book an appointment",
    ]
    for phrase in rejection_phrases:
        intent = nlp_service.detect_intent(phrase).intent
        assert intent == INTENT_DEMO_REJECTION, f"Phrase '{phrase}' should be INTENT_DEMO_REJECTION, got {intent}"

    session = BookingSession()
    session.booking_consent = True
    session.state = BookingState.WAITING_FOR_DATE
    assert session.is_active()

    # Handle rejection via check_and_handle_intent_switch
    is_switch = booking_state_service.check_and_handle_intent_switch(session, INTENT_DEMO_REJECTION, "No. I don't want any demo.")
    assert is_switch is True
    assert session.booking_rejected is True
    assert session.booking_consent is False
    assert session.state == BookingState.IDLE
    assert not session.is_active()


def test_4_casual_date_mention_after_demo_rejection():
    """Test 4: Casual date mention ('Tomorrow is best for me.') after demo rejection must NOT trigger booking."""
    session = BookingSession()
    session.booking_rejected = True
    session.booking_consent = False
    session.state = BookingState.IDLE

    # Caller mentions a date
    booking_state_service.extract_slots("Tomorrow is best for me.", session)
    # Because booking_rejected is True and booking_consent is False, session remains inactive
    assert session.state == BookingState.IDLE
    assert not session.is_active()
    assert session.booking_rejected is True


def test_5_explicit_demo_request_activates_booking():
    """Test 5: Explicit demo request ('I would like to schedule a demo.') activates booking workflow."""
    demo_requests = [
        "I would like to schedule a demo.",
        "Can we book a demo for tomorrow?",
        "I want to book an appointment for a demo",
        "Please schedule a demo session for us",
    ]
    for req in demo_requests:
        intent = nlp_service.detect_intent(req).intent
        assert intent in (INTENT_DEMO_REQUEST, "appointment_booking", "callback"), f"Request '{req}' misclassified as {intent}"

    session = BookingSession()
    session.booking_consent = True
    session.state = BookingState.WAITING_FOR_DATE
    assert session.is_active()


def test_6_customer_changes_topic_during_booking():
    """Test 6: Customer changes topic during booking ('Actually, before that, can you explain your AI engine?')."""
    session = BookingSession()
    session.booking_consent = True
    session.state = BookingState.WAITING_FOR_DATE

    intent = nlp_service.detect_intent("Actually, before that, can you explain your AI engine?").intent
    is_switch = booking_state_service.check_and_handle_intent_switch(
        session,
        intent,
        "Actually, before that, can you explain your AI engine?"
    )
    assert is_switch is True
    # The session state is preserved so RAG answers the engine question without losing context
    assert session.state == BookingState.WAITING_FOR_DATE


def test_7_customer_cancels_booking():
    """Test 7: Customer cancels booking ('I don't want to book anymore.'). Exits booking immediately."""
    session = BookingSession()
    session.booking_consent = True
    session.state = BookingState.COLLECTING_PHONE

    is_switch = booking_state_service.check_and_handle_intent_switch(
        session,
        "appointment_cancellation",
        "I don't want to book anymore."
    )
    assert is_switch is True
    assert session.booking_rejected is True
    assert session.booking_consent is False
    assert session.state == BookingState.IDLE
    assert not session.is_active()


def test_8_name_introduction_does_not_trigger_correction_apology():
    """Test 8: Name introduction ('My name is Sanjay.') must NOT set name_just_corrected or trigger apology."""
    session = BookingSession()
    assert session.patient_name is None
    assert session.booking_data.get("name_just_corrected") is None

    booking_state_service.extract_slots("My name is Sanjay.", session)
    assert session.patient_name == "Sanjay"
    # Crucial fix: Must NOT flag as name_just_corrected!
    assert not session.booking_data.get("name_just_corrected", False)

    # Calling process_booking_turn should NOT say "Sorry, Sanjay. I've corrected your name."
    session.state = BookingState.COLLECTING_PHONE
    session.booking_consent = True
    resp = booking_state_service.process_booking_turn("My phone is 9876543210", session)
    assert "corrected your name" not in resp.lower()
    assert "sorry" not in resp.lower()


def test_9_location_validation_and_rejection():
    """Test 9: Location validation rejects single unrecognized phonetic tokens ('Shanay') while accepting valid cities."""
    # Invalid / hallucinated phonetic single tokens
    assert not is_valid_location_candidate("Shanay")
    assert not is_valid_location_candidate("shanay")
    assert not is_valid_location_candidate("Foobar")
    assert not is_valid_location_candidate("randomword")

    # Valid locations
    assert is_valid_location_candidate("Chennai")
    assert is_valid_location_candidate("chennai")
    assert is_valid_location_candidate("Bangalore")
    assert is_valid_location_candidate("Coimbatore")
    assert is_valid_location_candidate("Mumbai")
    assert is_valid_location_candidate("Anna Nagar")
    assert is_valid_location_candidate("Anna Nagar, Chennai")
    assert is_valid_location_candidate("MG Road, Bangalore")

    # parse_spoken_location with "My location is Shanay" vs "My location is Chennai"
    loc_shanay = parse_spoken_location("My location is Shanay.")
    assert loc_shanay is None, f"Expected None for 'Shanay', got {loc_shanay}"

    loc_chennai = parse_spoken_location("My location is Chennai.")
    assert loc_chennai == "Chennai", f"Expected 'Chennai', got {loc_chennai}"

    # Also check software demo workflow does not require location
    session = BookingSession()
    session.workflow_mode = "SOFTWARE"
    assert session.is_field_required("location") is False

    session_med = BookingSession()
    session_med.workflow_mode = "CLINIC"
    assert session_med.is_field_required("location") is True
