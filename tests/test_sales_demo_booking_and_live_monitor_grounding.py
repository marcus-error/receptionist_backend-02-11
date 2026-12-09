import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.murf_tts import murf_tts
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    result = None
    while True:
        try:
            yielded = coro.send(result)
        except StopIteration as stop:
            return stop.value
        if asyncio.iscoroutine(yielded):
            result = _drive_coro(yielded)
        elif hasattr(yielded, "__await__"):
            result = _drive_coro(yielded.__await__())
        else:
            result = yielded


def _make_demo_session(call_sid: str = "sip_out_cb1d6b9567") -> BookingSession:
    sess = BookingSession(
        session_id=f"sess_{call_sid}",
        conversation_id=f"conv_{call_sid}",
        call_sid=call_sid,
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
        business_name="Aminoid AI",
    )
    sess.state = BookingState.WAITING_FOR_TIME
    sess.date = "2026-12-10"
    sess.offered_slots = ["9:30 AM", "11:00 AM", "2:00 PM", "4:00 PM"]
    sess.last_asked_field = "time"
    return sess


def test_01_02_03_04_sales_demo_11am_extracted_as_time_never_doctor():
    for phrase in ("Please book 11AM.", "11 AM", "11:00 AM", "11", "Tomorrow at 11"):
        sess = _make_demo_session()
        reply = booking_state_service.process_booking_turn(phrase, sess)
        assert sess.time == "11:00 AM", f"Failed for phrase={phrase!r}: got time={sess.time!r}"
        assert sess.state != BookingState.WAITING_FOR_DOCTOR
        assert "doctor directory" not in reply.lower()
        assert sess.doctor is None
        assert sess.doctor_id is None


def test_05_invalid_demo_slot_rejected_without_doctor_directory():
    sess = _make_demo_session()
    sess.offered_slots = ["9:30 AM", "2:00 PM", "4:00 PM"]
    reply = booking_state_service.process_booking_turn("Please book 3:47 AM.", sess)
    assert sess.state != BookingState.WAITING_FOR_DOCTOR
    assert "doctor" not in reply.lower()


def test_06_medical_appointment_doctor_resolution_still_works():
    sess = BookingSession(
        session_id="sess_med_1",
        conversation_id="conv_med_1",
        call_sid="call_med_1",
        organization_id=1,
        business_type="HEALTHCARE",
        booking_type="MEDICAL_APPOINTMENT",
        business_name="City Clinic",
    )
    sess.state = BookingState.WAITING_FOR_DOCTOR
    with patch("src.services.entity_validation_service.entity_validation_service") as mock_ev:
        mock_ev.validate_entity.return_value = SimpleNamespace(
            is_verified=True,
            is_role_category=False,
            is_ambiguous=False,
            entity_type="doctor",
            verified_name="Dr. Arun Kumar",
            role_or_specialty="Cardiology",
            staff_id=42,
            reason="matched_db_staff",
        )
        booking_state_service.extract_slots("I want to see Dr. Arun Kumar", sess)
    assert sess.doctor == "Dr. Arun Kumar"
    assert sess.doctor_id == 42


def test_07_08_09_10_live_monitor_events_and_call_id_preserved():
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid="sip_out_cb1d6b9567", organization_id=1)

    emitted = []

    async def _fake_emit(event_name, payload, *a, **kw):
        emitted.append((event_name, payload))

    with patch("src.sockets.socket_manager.sio") as mock_sio:
        mock_sio.emit = AsyncMock(side_effect=_fake_emit)
        _drive_coro(sess._emit_transcript_typed("CUSTOMER_PARTIAL", "utt_101", "Please book"))
        _drive_coro(sess._emit_transcript_typed("CUSTOMER_FINAL", "utt_101", "Please book 11AM."))
        _drive_coro(sess._emit_transcript_typed("AI_RESPONSE", "utt_101", "Sure, 11:00 AM is available.", {"response_id": "resp_abc123"}))

    events_by_name = [e[0] for e in emitted]
    assert "transcript_event" in events_by_name
    ai_payloads = [p for name, p in emitted if name == "transcript_event" and p.get("event_type") == "AI_RESPONSE"]
    assert len(ai_payloads) == 1
    assert ai_payloads[0]["call_id"] == "sip_out_cb1d6b9567"
    assert ai_payloads[0]["call_sid"] == "sip_out_cb1d6b9567"
    assert ai_payloads[0]["response_id"] == "resp_abc123"


def test_11_12_active_script_and_kb_trace_logs_and_murf_preserved(caplog):
    from collections import deque

    class _SyncQueue:
        def __init__(self, *a, **kw):
            self._q = deque()
        def put_nowait(self, item):
            self._q.append(item)
        async def get(self):
            while not self._q:
                pass
            return self._q.popleft()

    fake_loop = SimpleNamespace(is_closed=lambda: False, is_running=lambda: True, call_soon_threadsafe=lambda fn, *a: fn(*a))
    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)
    async def _fake_wait_for(aw, timeout=None):
        return await aw

    with patch("src.services.sip_call_handler.DeepgramStreamingSession"), \
         patch("src.services.rag_service.rag_service") as mock_rag_init:
        mock_rag_init.get_active_script_metadata.return_value = {
            "active_script_id": "6",
            "active_script_name": "Aminoid Script",
            "script_version": "3",
            "business_name": "Aminoid AI",
            "business_type": "SOFTWARE",
            "booking_type": "SALES_DEMO",
        }
        mock_rag_init._resolve_active_document_id.return_value = "6"
        with caplog.at_level(logging.INFO):
            sess = SipCallSession(call_sid="sip_out_kb_1", organization_id=1, active_script_id="6")

    assert "[ACTIVE_SCRIPT_LOADED]" in caplog.text
    assert "[ACTIVE_SCRIPT_VERSION]" in caplog.text
    assert "[ACTIVE_KB_LOADED]" in caplog.text

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
