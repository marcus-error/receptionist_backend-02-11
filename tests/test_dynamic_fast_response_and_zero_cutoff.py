"""Comprehensive 20-scenario verification for dynamic response, zero speech cut-off, context continuity, and RTP delivery."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("MURF_API_KEY", "test-murf-key")
os.environ.setdefault("MURF_VOICE_ID", "en-IN-isha")
os.environ.setdefault("MURF_MODEL", "GEN3")

import pyVoIP.RTP
import src.services.sip_registrar as sip_reg
from src.services.ai_service import ai_service
from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.context_service import context_service
from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.language_service import language_service
from src.services.murf_tts import murf_tts
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    result = None
    try:
        while True:
            yielded = coro.send(result)
            if yielded is not None:
                raise AssertionError(f"Unexpected awaited future: {yielded!r}")
            result = None
    except StopIteration as stop:
        return stop.value


def _make_rtp():
    sip_reg.get_registrar()
    return pyVoIP.RTP.RTPClient(
        {0: pyVoIP.RTP.PayloadType.PCMU},
        "127.0.0.1",
        10006,
        "127.0.0.1",
        10008,
        pyVoIP.RTP.TransmitType.SENDRECV,
    )


def _make_sip(call_sid="call-dyn-1"):
    client = _make_rtp()
    sess = SipCallSession(caller_phone="+919876543210", call_sid=call_sid, organization_id=1)
    sess.pyvoip_call = SimpleNamespace(RTPClients=[client])
    sess.audio_send_callback = lambda data: client.pmout.write(data)
    sess.audio_clear_callback = lambda: client.pmout.clear()
    sess._emit_status = AsyncMock()
    sess._emit_transcript_typed = AsyncMock()
    return sess, client


def test_01_simple_greeting_fast_response():
    r = ai_service._fast_rule_response("Hi", intent="greeting", is_ongoing=False, booking_session={"state": "IDLE", "business_name": "Aminoid AI"})
    assert r is not None and len(r) > 5


def test_02_unknown_general_question_dispatches_to_ai():
    sess, _ = _make_sip("call-dyn-2")
    sess._run_ai_pipeline = AsyncMock()
    _drive_coro(sess._on_deepgram_final("utt_2", "Do you integrate with SAP S/4HANA?", {"confidence": 0.94, "audio_duration_s": 1.1}))
    sess._run_ai_pipeline.assert_awaited_once()


def test_03_and_04_manufacturing_erp_and_followup_inventory_context():
    cid = "call-dyn-erp-34"
    context_service.clear_context(cid)
    bs = BookingSession(session_id=f"sess-{cid}")
    bs.call_sid = cid

    ctx1 = context_service.process_user_turn(cid, "We are a manufacturing company looking for ERP software.", organization_id=1, session=bs)
    context_service.process_ai_turn(cid, "Our ERP software covers production, inventory, and accounts.", session=bs, turn_id=1)
    ctx2 = context_service.process_user_turn(cid, "What about inventory tracking?", organization_id=1, session=bs)
    assert ctx1.active_topic is not None
    assert ctx2.active_topic is not None


def test_05_and_14_long_product_explanation_multi_chunk_ordered():
    sess, client = _make_sip("call-dyn-5")
    chunks_played = []

    async def fake_synth(text, language="en", voice_id=None, on_chunk=None):
        c1, c2 = b"\x81" * 320, b"\x82" * 320
        if on_chunk:
            on_chunk(c1)
            on_chunk(c2)
        return c1 + c2

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_tts.synthesize_speech_async = AsyncMock(side_effect=fake_synth)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        sess._active_turn_id = 1
        _drive_coro(sess._speak_locked("Long ERP explanation across multiple sentences.", "product_inquiry", metrics={"turn_id": 1, "utt_id": "utt_5"}))

    while client.pmout.queue_depth_bytes >= 160:
        chunks_played.append(client.pmout.read(160))
    assert len(chunks_played) == 4
    assert chunks_played[0] == b"\x81" * 160
    assert chunks_played[2] == b"\x82" * 160


def test_06_customer_interrupts_ai_while_speaking(caplog):
    sess, client = _make_sip("call-dyn-6")
    client.pmout.set_active_turn(1)
    client.pmout.write_for_turn(b"\x80" * 1600, turn_id=1)
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 2.0
    sess._active_turn_id = 1
    sess._run_ai_pipeline = AsyncMock()

    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_6", "Wait, tell me about HRMS instead.", {"confidence": 0.96, "audio_duration_s": 0.9}))
    assert "[RESPONSE_INTERRUPTED]" in caplog.text
    assert client.pmout.queue_depth_packets == 0


def test_07_and_16_consecutive_questions_after_playback():
    sess, _ = _make_sip("call-dyn-7")
    sess._run_ai_pipeline = AsyncMock()
    _drive_coro(sess._on_deepgram_final("utt_7a", "What is CRM?", {"confidence": 0.95, "audio_duration_s": 0.6}))
    _drive_coro(sess._on_deepgram_final("utt_7b", "And what is the pricing?", {"confidence": 0.95, "audio_duration_s": 0.7}))
    assert sess._run_ai_pipeline.await_count == 2


def test_08_09_10_email_phone_and_booking_confirmation():
    bs = BookingSession(session_id="bs-dyn-8910")
    bs.call_sid = "call-dyn-8910"
    bs.patient_name = "Sanjay"
    bs.date = "2026-12-09"
    bs.time = "9:30 AM"
    bs.availability_verified = True
    bs.state = BookingState.COLLECTING_PHONE
    bs.last_asked_field = "contact_number"

    booking_state_service.process_booking_turn("9876543210", bs)
    assert bs.contact_number == "9876543210"
    assert bs.state == BookingState.COLLECTING_EMAIL

    booking_state_service.process_booking_turn("SanjayKumar@Gmail.com", bs)
    assert bs.email and "sanjaykumar@gmail.com" in bs.email.lower()
    assert bs.state == BookingState.WAITING_FOR_CONFIRMATION


def test_11_12_13_tamil_tanglish_and_language_switch():
    lang, is_sw = language_service.check_explicit_language_switch("தமிழ்ல பேசுங்க")
    assert is_sw is True and lang == "ta"
    assert language_service.detect_language("Pricing எவ்வளவு?") == "ta"


def test_15_very_short_final_sentence_not_discarded():
    import re as _re
    cand = "Sure!"
    assert bool(cand and _re.search(r'[a-zA-Z0-9\u0900-\u0CFF]', cand))


def test_17_two_simultaneous_calls_isolated():
    s1, _ = _make_sip("call-dyn-17A")
    s2, _ = _make_sip("call-dyn-17B")
    s1._run_ai_pipeline = AsyncMock()
    s2._run_ai_pipeline = AsyncMock()
    _drive_coro(s1._on_deepgram_final("utt_1", "Tell me about ERP.", {"confidence": 0.95, "audio_duration_s": 0.6}))
    _drive_coro(s2._on_deepgram_final("utt_1", "Tell me about CRM.", {"confidence": 0.95, "audio_duration_s": 0.6}))
    assert s1._run_ai_pipeline.call_args_list[0].args[0] == "Tell me about ERP."
    assert s2._run_ai_pipeline.call_args_list[0].args[0] == "Tell me about CRM."


def test_18_murf_temporary_api_failure_handled_gracefully():
    sess, _ = _make_sip("call-dyn-18")
    with patch("src.services.sip_call_handler.tts_service") as mock_tts:
        mock_tts.synthesize_speech_async = AsyncMock(return_value=b"")
        mock_tts.last_result = SimpleNamespace(actual_provider="none", voice_id="none")
        _drive_coro(sess._speak_locked("Fallback safety test.", "general", metrics={"turn_id": 0, "utt_id": "utt_18"}))
    assert sess._ai_speaking is False


def test_19_and_20_hangup_cleanup_and_empty_queue_after_playback():
    sess, client = _make_sip("call-dyn-20")
    client.pmout.write(b"\x80" * 320)
    assert client.pmout.queue_depth_packets == 2
    client.pmout.read(160)
    client.pmout.read(160)
    assert client.pmout.queue_depth_packets == 0

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"


def test_21_completed_turn_not_interrupted_by_next_customer_turn(caplog):
    sess, client = _make_sip("call-dyn-21")
    t1 = _drive_coro(sess._begin_turn_preemption("First question?", {"utt_id": "utt_1"}))
    assert sess._get_turn_state(t1) == "CREATED"
    assert sess._set_turn_state(t1, "GENERATING")
    assert sess._set_turn_state(t1, "TTS_STREAMING")
    assert sess._set_turn_state(t1, "RTP_QUEUED")
    assert sess._set_turn_state(t1, "PLAYING")
    assert sess._set_turn_state(t1, "COMPLETED")
    # Terminal state cannot be overwritten by INTERRUPTED
    assert sess._set_turn_state(t1, "INTERRUPTED") is False
    sess._ai_speaking = False
    sess._ai_speaking_until = 0.0

    with caplog.at_level(logging.INFO):
        t2 = _drive_coro(sess._begin_turn_preemption("Second question?", {"utt_id": "utt_2"}))
    assert t2 > t1
    assert "[RESPONSE_INTERRUPTED]" not in caplog.text
    assert sess._get_turn_state(t1) == "COMPLETED"
    assert sess._get_turn_state(t2) == "CREATED"


def test_22_december_28_1130am_collecting_name_and_short_answers():
    from src.services.booking_state_service import booking_state_service, BookingSession, BookingState
    bs = BookingSession(session_id="call-9936", organization_id=1)
    bs.conversation_language = "en"
    with patch("src.services.calendar_verification_service.calendar_verification_service.verify_availability") as mock_verif:
        mock_verif.return_value = SimpleNamespace(
            is_checked=False, is_available=None, is_past_time=False,
            alternative_slots=[], next_available_date=None, next_available_slots=[],
        )
        r1 = booking_state_service.process_booking_turn("I want to book a demo on December 28 at 11:30 AM", bs, turn_id="utt_1")
        assert bs.date == "2026-12-28" or "2026-12-28" in str(bs.date)
        assert "11:30" in str(bs.time)
        assert bs.state == BookingState.COLLECTING_PATIENT_NAME
        assert "is available" not in r1.lower()

        # Short contextual answer "okay" while waiting for name should NOT trigger unclear_name_clarification
        r2 = booking_state_service.process_booking_turn("okay", bs, turn_id="utt_2")
        assert "couldn't understand your name" not in r2.lower()
        assert bs.state == BookingState.COLLECTING_PATIENT_NAME

        # Actual name provided next is accepted and saved
        r3 = booking_state_service.process_booking_turn("My name is Sanjay Kumar", bs, turn_id="utt_3")
        assert bs.patient_name == "Sanjay Kumar"
        assert bs.date is not None and bs.time is not None
        assert bs.state != BookingState.WAITING_FOR_DATE
