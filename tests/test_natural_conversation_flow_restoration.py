import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.config.database import SessionLocal
from src.models.call_log import CallLog
from src.models.conversation_message import ConversationMessage
from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.context_service import ConversationContextService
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


def _make_sip(call_sid: str = "call-nat-1"):
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid=call_sid, organization_id=1)
    sess.audio_send_callback = MagicMock()
    sess.pyvoip_call = None
    return sess


def test_01_02_05_06_greeting_voice_agent_then_erp_switch_and_reassurance():
    ctx_svc = ConversationContextService()
    c = ctx_svc.process_user_turn("call-a3eba73f19", "Hi.", intent="greeting", organization_id=1)
    c = ctx_svc.process_user_turn("call-a3eba73f19", "Tell me about AI Voice Agent.", intent="product_information", organization_id=1)
    assert c.active_topic == "AI Voice Agent"

    # Customer switches to ERP without explicit "switch to" keyword ("Do you have ERP?")
    c = ctx_svc.process_user_turn("call-a3eba73f19", "Do you have any ERP software?", intent="erp_inquiry", organization_id=1)
    assert c.active_topic == "ERP Software"

    # Reassurance ("Hello, are you there?") must preserve ERP Software, not revert to AI Voice Agent
    c = ctx_svc.process_user_turn("call-a3eba73f19", "Hello, are you there?", intent="connection_reassurance", organization_id=1)
    assert c.active_topic == "ERP Software"

    # Explicit topic correction ("No. We are discussing about ERP software.")
    c = ctx_svc.process_user_turn("call-a3eba73f19", "No. We are discussing about ERP software.", intent="erp_inquiry", organization_id=1)
    assert c.active_topic == "ERP Software"


def test_03_04_07_08_15_erp_hrms_never_activate_booking_and_demo_consent_isolated():
    bs = BookingSession(session_id="call-678-repro")
    # Simulate stale booking_consent from an earlier demo suggestion
    bs.booking_consent = True
    bs.state = BookingState.WAITING_FOR_DATE
    bs.patient_name = "Jamie"

    # ERP inquiry / correction must suspend stale booking without erasing valid customer name
    assert booking_state_service.check_and_handle_intent_switch(bs, "erp_inquiry", "No. We are discussing about ERP software.") is True
    assert bs.booking_consent is False
    assert bs.state == BookingState.IDLE
    assert bs.patient_name == "Jamie"

    # HRMS inquiry must also bypass booking
    bs.state = BookingState.WAITING_FOR_DATE
    bs.booking_consent = True
    assert booking_state_service.check_and_handle_intent_switch(bs, "hrms_inquiry", "Tell me about HRMS and payroll.") is True
    assert bs.booking_consent is False

    # Decline demo -> stays IDLE
    bs.state = BookingState.WAITING_FOR_DATE
    assert booking_state_service.check_and_handle_intent_switch(bs, "demo_rejection", "No demo please, just exploring.") is True
    assert bs.booking_rejected is True
    assert bs.state == BookingState.IDLE

    # Explicit agreement to schedule a demo activates booking cleanly
    bs2 = BookingSession(session_id="call-demo-yes")
    resp = booking_state_service.process_booking_turn("I would like to schedule a demo tomorrow at 10 AM", bs2)
    assert bs2.state in (BookingState.COLLECTING_PATIENT_NAME, BookingState.WAITING_FOR_DATE, BookingState.WAITING_FOR_TIME)
    assert resp


def test_09_10_11_conversation_history_persists_after_cleanup_and_reloads():
    sess = _make_sip("sip_out_persist_test")
    db = SessionLocal()
    try:
        cl = CallLog(
            call_sid="sip_out_persist_test",
            caller_phone="+919876543210",
            call_type="OUTBOUND",
            status="in_progress",
            organization_id=1,
            messages="[]",
        )
        db.add(cl)
        db.commit()
        db.refresh(cl)
        sess.db_call_id = cl.id
    finally:
        db.close()

    # Partial STT transcript must NOT be saved as a final message in DB
    _drive_coro(sess._emit_transcript_typed("CUSTOMER_PARTIAL", "utt_p1", "We are", {"language": "en"}))
    sess._log_to_db("user", "No. We are discussing about ERP software.", "erp_inquiry", turn_id=1, utt_id="utt_108")
    sess._log_to_db("assistant", "Certainly. Our ERP solution helps manage operations.", "erp_inquiry", turn_id=1, utt_id="utt_108", response_id="resp_108")

    # Simulate call cleanup clearing in-memory context
    ctx_svc = ConversationContextService()
    ctx_svc.process_user_turn("sip_out_persist_test", "No. We are discussing about ERP software.", intent="erp_inquiry")
    ctx_svc.clear_context("sip_out_persist_test")

    # Reload from fresh DB session (simulating backend restart)
    db2 = SessionLocal()
    try:
        reloaded = db2.query(CallLog).filter(CallLog.call_sid == "sip_out_persist_test").first()
        msgs = json.loads(reloaded.messages)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["call_id"] == "sip_out_persist_test"
        assert msgs[0]["utterance_id"] == "utt_108"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["response_id"] == "resp_108"

        cm_rows = db2.query(ConversationMessage).filter(ConversationMessage.session_id == sess.session_id).all()
        assert len(cm_rows) >= 2
        assert all(r.message != "We are" for r in cm_rows)

        # Clean up test DB rows
        db2.query(ConversationMessage).filter(ConversationMessage.session_id == sess.session_id).delete()
        db2.query(CallLog).filter(CallLog.call_sid == "sip_out_persist_test").delete()
        db2.commit()
    finally:
        db2.close()


def test_12_13_14_single_trigger_streaming_and_barge_in_plus_murf_preserved():
    sess = _make_sip("call-nat-12")
    assert sess._claim_ai_trigger("utt_single") is True
    assert sess._claim_ai_trigger("utt_single") is False

    t1 = _drive_coro(sess._begin_turn_preemption("First?", {"utt_id": "utt_1"}))
    sess._ai_speaking = True
    sess._trigger_barge_in("customer_barge_in", new_turn_id=t1 + 1, utt_id="utt_2")
    assert sess._get_turn_state(t1) == "INTERRUPTED"

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
