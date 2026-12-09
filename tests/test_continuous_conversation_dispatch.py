"""Regression tests for accepted-final AI dispatch, booking continuity, question classification, and turn isolation."""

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

from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.deepgram_stt_service import DeepgramStreamingSession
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


def _make_sip_session(call_sid="call-cont-1"):
    sess = SipCallSession.__new__(SipCallSession)
    sess.call_sid = call_sid
    sess.session_id = f"sess-{call_sid}"
    sess.organization_id = 1
    sess.active_script_id = None
    sess.business_type = "GENERAL"
    sess.current_lang = "en"
    sess.preferred_response_language = "en"
    sess.stt_language_confidence = 0.99
    sess.language_code = "en"
    sess.detected_language = "English"
    sess.detected_utterance_language = "en"
    sess.ai_response_language = "en"
    sess.transcript_language = "en"
    sess.language_switch_requested = False
    sess.human_attended = False
    sess.booking_session = BookingSession(session_id=sess.session_id)
    sess.booking_session.call_sid = call_sid
    sess.ended = False
    sess._processing = False
    sess._ai_speaking = False
    sess._last_ai_speak_end_time = 0.0
    sess._ai_speaking_until = 0.0
    sess._last_ai_text = ""
    sess._last_ai_sentences = []
    sess._recent_ai_phrases = deque(maxlen=8)
    sess._recent_ai_texts = deque(maxlen=10)
    sess._messages = []
    sess._turn_counter = 0
    sess._active_turn_id = 0
    sess._interrupted_turn_ids = set()
    sess._barge_in_event = MagicMock()
    sess._barge_in_event.is_set.return_value = False
    sess._barge_in_event.clear = MagicMock()
    sess._processed_utt_ids = deque(maxlen=50)
    sess._utt_states = {}
    sess._ai_triggered_utt_ids = {}
    sess._emitted_final_utts = set()
    sess._held_stt_fragment = None
    sess._held_stt_task = None
    sess._consecutive_final_buffer = None
    sess._last_accepted_final_norm = ""
    sess._last_accepted_final_time = 0.0
    sess._last_accepted_utt_id = None
    sess._synthesized_turn_chunks = {}
    sess._current_active_utt_id = None
    sess.selected_tts_provider = "murf"
    sess.selected_tts_voice = "en-IN-isha"
    sess.actual_tts_provider = "murf"
    sess.actual_tts_voice = "en-IN-isha"
    sess.audio_clear_callback = MagicMock()
    sess._is_turn_stale = lambda tid: (tid is not None and tid != sess._active_turn_id) or (tid in sess._interrupted_turn_ids)
    sess._is_ai_echo = lambda text: False
    sess._emit_transcript_typed = AsyncMock()
    sess._triggered = []

    async def fake_pipeline(text, metrics=None):
        sess._triggered.append((metrics.get("utt_id"), text))
        return None

    sess._run_ai_pipeline = AsyncMock(side_effect=fake_pipeline)
    return sess


def _metrics(conf=0.99):
    return {"language": "en", "audio_duration_s": 0.8, "confidence": conf}


def test_01_customer_provides_email_during_booking_dispatches_ai(caplog):
    sess = _make_sip_session("sip_out_0dfc028345")
    sess.booking_session.state = BookingState.COLLECTING_EMAIL
    sess.booking_session.last_asked_field = "email"

    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_108", "My email address is SanjayKumar@Gmail.com.", _metrics(0.99)))

    assert sess._triggered == [("utt_108", "My email address is SanjayKumar@Gmail.com.")]
    assert "[STT_FINAL_ACCEPTED]" in caplog.text
    assert "[STT_AI_TRIGGER]" in caplog.text
    assert "[AI_DISPATCH_STARTED]" in caplog.text


def test_02_phone_number_advances_booking_to_email_collection(caplog):
    bs = BookingSession(session_id="bs-phone-email-2")
    bs.call_sid = "call-pe-2"
    bs.patient_name = "Sanjay"
    bs.date = "2026-12-09"
    bs.time = "9:30 AM"
    bs.state = BookingState.COLLECTING_PHONE
    bs.last_asked_field = "contact_number"

    with caplog.at_level(logging.INFO):
        resp = booking_state_service.process_booking_turn("9876543210", bs)

    assert bs.contact_number == "9876543210"
    assert bs.state == BookingState.COLLECTING_EMAIL
    assert "email" in resp.lower()
    assert "[BOOKING_FIELD_EXTRACTED]" in caplog.text
    assert "[BOOKING_STATE_ADVANCED]" in caplog.text


def test_03_valid_email_advances_booking_to_confirmation(caplog):
    bs = BookingSession(session_id="bs-email-conf-3")
    bs.call_sid = "call-ec-3"
    bs.patient_name = "Sanjay"
    bs.contact_number = "9876543210"
    bs.date = "2026-12-09"
    bs.time = "9:30 AM"
    bs.availability_verified = True
    bs.state = BookingState.COLLECTING_EMAIL
    bs.last_asked_field = "email"

    with caplog.at_level(logging.INFO):
        resp = booking_state_service.process_booking_turn("My email address is SanjayKumar@Gmail.com.", bs)

    assert bs.email and "sanjaykumar@gmail.com" in bs.email.lower()
    assert bs.state == BookingState.WAITING_FOR_CONFIRMATION
    assert "confirm" in resp.lower() or "schedule" in resp.lower() or "sanjay" in resp.lower()
    assert "[BOOKING_FIELD_EXTRACTED]" in caplog.text


def test_04_did_you_catch_that_not_held_and_dispatches_immediately(caplog):
    assert DeepgramStreamingSession._is_complete_conversational_question("Did you catch that?") is True
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Did you catch that?") is False

    sess = _make_sip_session("call-did-catch-4")
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_109", "Did you catch that?", _metrics(0.97)))

    assert sess._triggered == [("utt_109", "Did you catch that?")]
    assert "[STT_FRAGMENT_HELD]" not in caplog.text
    assert "[STT_VALID_QUESTION_ACCEPTED]" in caplog.text
    assert "[STT_AI_TRIGGER]" in caplog.text


def test_05_and_06_single_dispatch_and_duplicate_final_ignored(caplog):
    sess = _make_sip_session("call-dup-56")
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_200", "Book a demo tomorrow.", _metrics()))
        _drive_coro(sess._on_deepgram_final("utt_200", "Book a demo tomorrow.", _metrics()))

    assert len(sess._triggered) == 1
    assert "[STT_DUPLICATE_FINAL_IGNORED]" in caplog.text


def test_07_cancelled_previous_turn_does_not_cancel_next_turn():
    sess = _make_sip_session("call-turn-7")
    t1 = _drive_coro(sess._begin_turn_preemption("First turn", {"utt_id": "u1"}))
    t2 = _drive_coro(sess._begin_turn_preemption("Second turn", {"utt_id": "u2"}))

    assert t1 != t2
    assert sess._is_turn_stale(t1) is True
    assert sess._is_turn_stale(t2) is False


def test_08_held_single_word_fragment_released_after_timeout(caplog):
    sess = _make_sip_session("call-hold-8")
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_hold", "to", _metrics()))
        assert sess._triggered == []
        _drive_coro(sess._release_held_stt_fragment("utt_hold", 0.0))

    assert sess._triggered == [("utt_hold", "to")]
    assert "[STT_HOLD_TIMEOUT_RELEASED]" in caplog.text


def test_09_complete_questions_not_held():
    for q in ("Did you catch that?", "You are calling from?", "Where are you calling from?", "Who are you calling for?"):
        assert DeepgramStreamingSession._is_complete_conversational_question(q) is True
        assert DeepgramStreamingSession._is_incomplete_trailing_clause(q) is False


def test_10_two_simultaneous_calls_isolated():
    s1 = _make_sip_session("call-sim-1")
    s2 = _make_sip_session("call-sim-2")
    _drive_coro(s1._on_deepgram_final("utt_1", "My email is a@b.com", _metrics()))
    _drive_coro(s2._on_deepgram_final("utt_1", "Did you catch that?", _metrics()))

    assert s1._triggered == [("utt_1", "My email is a@b.com")]
    assert s2._triggered == [("utt_1", "Did you catch that?")]


def test_11_barge_in_still_works(caplog):
    sess = _make_sip_session("call-barge-11")
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 2.0
    sess._active_turn_id = 1
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_b", "Stop, change time to 11 AM.", _metrics()))
    assert "[BARGE_IN_TRIGGERED]" in caplog.text


def test_12_and_13_murf_voice_and_model_preserved():
    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
