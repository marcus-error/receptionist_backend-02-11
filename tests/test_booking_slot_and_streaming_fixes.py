"""Tests for booking slot/phone validation, anti-loop time prompt, ULAW chunk streaming guard, and Indian telephony keywords."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("MURF_API_KEY", "test-murf-key")
os.environ.setdefault("MURF_VOICE_ID", "en-IN-isha")
os.environ.setdefault("MURF_MODEL", "GEN3")

from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.tts_service import TTSService


def test_01_name_sunday_does_not_set_appointment_date():
    sess = BookingSession(session_id="bs-sun-1")
    sess.caller_phone = "+919342319301"
    sess.state = BookingState.COLLECTING_PATIENT_NAME
    sess.last_asked_field = "patient_name"
    booking_state_service.extract_slots("My name is Sunday", sess)
    assert sess.date is None


def test_02_mid_flow_name_correction_updates_name_and_clears_sunday_date():
    sess = BookingSession(session_id="bs-corr-2")
    sess.caller_phone = "+919342319301"
    sess.patient_name = "Sunday"
    sess.caller_name = "Sunday"
    sess.date = "Sunday, Dec 13"
    sess.state = BookingState.WAITING_FOR_TIME
    sess.last_asked_field = "time"

    resp = booking_state_service.process_booking_turn("No, my name is Sanjay", sess)
    assert "Sanjay" in (sess.patient_name or "")
    assert "corrected your name" in resp.lower()
    assert sess.date is None


def test_03_anti_loop_time_prompt_escalates_on_second_repeat():
    sess = BookingSession(session_id="bs-loop-3")
    sess.caller_phone = "+919342319301"
    sess.state = BookingState.WAITING_FOR_TIME
    sess.last_asked_field = "time"
    sess._recent_ai_prompts = ["Which time slot would work best for you?"]

    r1 = booking_state_service._dedup_and_vary_prompt(sess, "Which time slot would work best for you?", "en")
    assert r1 == "Which time slot would work best for you?"

    r2 = booking_state_service._dedup_and_vary_prompt(sess, "Which time slot would work best for you?", "en")
    assert "9:00 AM, 9:30 AM, or 10:00 AM tomorrow" in r2


def test_04_nine_digit_phone_stays_in_collecting_phone_without_stale_overwrite():
    sess = BookingSession(session_id="bs-phone-4")
    sess.caller_phone = "9342319301"
    sess.patient_name = "Sanjay"
    sess.email = "sanjay@gmail.com"
    sess.date = "2026-12-09"
    sess.time = "10:00 AM"
    sess.state = BookingState.COLLECTING_PHONE
    sess.last_asked_field = "contact_number"

    resp = booking_state_service.process_booking_turn("9092 49453", sess)
    assert sess.state == BookingState.COLLECTING_PHONE
    assert "10-digit" in resp
    assert sess.contact_number != "9342319301"


def test_05_tts_on_chunk_only_wired_for_ulaw_8000_and_deepgram_boosts_indian_terms(monkeypatch):
    dg = DeepgramStreamingSession(call_id="dg-kw-5", model="nova-3")
    url = dg._build_ws_url(include_keyterms=True)
    for term in ("Aminoid", "Sanjay", "tomorrow", "HRMS", "Payroll"):
        assert term in url

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    TTSService._murf_disabled_until = 0.0
    TTSService._murf_consecutive_failures = 0
    svc = TTSService()
    svc.provider = "murf"
    cb = MagicMock()
    with patch("src.services.murf_tts.MurfTTSService.synthesize", return_value=b"\x80" * 160) as mock_synth, \
         patch("src.services.cache_service.cache_service.get", return_value=None), \
         patch("src.config.env.get_dynamic_env_value", side_effect=lambda k, d="": {"MURF_API_KEY": "test-key", "MURF_STREAM_FORMAT": "PCM", "MURF_SAMPLE_RATE": "8000", "TTS_PROVIDER": "murf"}.get(k, d)), \
         patch("src.services.language_service.language_service.get_tts_voice_and_model", return_value=("en-IN-isha", "GEN3", "murf")):
        svc.synthesize_speech_with_metadata("Unique PCM check 123", language="en", on_chunk=cb)
        assert mock_synth.call_args.kwargs["on_chunk"] is None

    with patch("src.services.murf_tts.MurfTTSService.synthesize", return_value=b"\x80" * 160) as mock_synth, \
         patch("src.services.cache_service.cache_service.get", return_value=None), \
         patch("src.config.env.get_dynamic_env_value", side_effect=lambda k, d="": {"MURF_API_KEY": "test-key", "MURF_STREAM_FORMAT": "ULAW", "MURF_SAMPLE_RATE": "8000", "TTS_PROVIDER": "murf"}.get(k, d)), \
         patch("src.services.language_service.language_service.get_tts_voice_and_model", return_value=("en-IN-isha", "GEN3", "murf")):
        svc.synthesize_speech_with_metadata("Unique ULAW check 456", language="en", on_chunk=cb)
        assert mock_synth.call_args.kwargs["on_chunk"] is cb


def test_06_gemini_models_afc_disabled_and_fast_short_ack():
    from src.services.ai_service import ai_service

    models = ai_service._get_verified_gemini_models()
    assert "gemini-flash-lite-latest" not in models
    assert any(m in models for m in ("gemini-2.5-flash", "gemini-2.5-flash-lite"))

    cfg = ai_service._build_gemini_config("gemini-2.5-flash", "You are helpful.")
    if hasattr(cfg, "automatic_function_calling") and cfg.automatic_function_calling is not None:
        assert cfg.automatic_function_calling.disable is True

    fast = ai_service._fast_rule_response(
        "Yeah. Hi.",
        intent="greeting",
        is_ongoing=True,
        booking_session={"state": "IDLE", "business_name": "Aminoid AI"},
        conversation_language="en",
    )
    assert fast is not None and "Aminoid AI" in fast
