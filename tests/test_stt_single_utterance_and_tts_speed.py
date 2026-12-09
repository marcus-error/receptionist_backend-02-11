"""Tests for single-utterance STT aggregation, cross-utt_id merging, and TTS first-audio speed."""

from __future__ import annotations

import logging
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("MURF_API_KEY", "test-murf-key")
os.environ.setdefault("MURF_VOICE_ID", "en-IN-isha")
os.environ.setdefault("MURF_MODEL", "GEN3")

from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    """Drive a coroutine without creating an asyncio event loop (WinError 10106 safe)."""
    result = None
    try:
        while True:
            yielded = coro.send(result)
            if yielded is not None:
                raise AssertionError(f"Unexpected awaited future in unit test: {yielded!r}")
            result = None
    except StopIteration as stop:
        return stop.value


def _make_dg_session():
    partials = []
    finals = []

    async def on_partial(utt_id, text, duration_s=0.0, detected_lang=""):
        partials.append((utt_id, text, duration_s, detected_lang))

    async def on_final(utt_id, text, metrics):
        finals.append((utt_id, text, metrics))

    sess = DeepgramStreamingSession(
        call_id="call-dg-1",
        on_partial=on_partial,
        on_final=on_final,
    )
    sess.language = "en"
    return sess, partials, finals


def _make_sip_session(call_sid="call-sip-1"):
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
    sess.ended = False
    sess._processing = False
    sess._ai_speaking = False
    sess._last_ai_speak_end_time = 0.0
    sess._last_ai_text = ""
    sess._last_ai_sentences = []
    sess._recent_ai_phrases = deque(maxlen=8)
    sess._recent_ai_texts = deque(maxlen=10)
    sess._messages = []
    sess.audio_send_callback = None
    sess._turn_counter = 0
    sess._barge_in_event = MagicMock()
    sess._barge_in_event.is_set.return_value = False
    sess._barge_in_event.clear = MagicMock()
    sess._active_turn_id = 0
    sess._processed_utt_ids = deque(maxlen=50)
    sess._utt_states = {}
    sess._ai_triggered_utt_ids = {}
    sess._emitted_final_utts = set()
    sess._held_stt_fragment = None
    sess._synthesized_turn_chunks = {}
    sess._current_active_utt_id = None
    sess.selected_tts_provider = "murf"
    sess.selected_tts_voice = "en-IN-isha"
    sess.actual_tts_provider = "murf"
    sess.actual_tts_voice = "en-IN-isha"
    sess._is_turn_stale = lambda turn_id: turn_id != sess._active_turn_id
    sess._is_ai_echo = lambda text: False

    emitted = []

    async def emit_typed(msg_type, utt_id, text, metadata=None):
        emitted.append((msg_type, utt_id, text))

    triggered = []

    async def trigger_pipeline(text, metrics=None):
        utt_id = (metrics or {}).get("utt_id")
        triggered.append((utt_id, text))
        return None

    sess._emit_transcript_typed = emit_typed
    sess._run_ai_pipeline = AsyncMock(side_effect=trigger_pipeline)
    sess._emitted = emitted
    sess._triggered = triggered
    return sess


def _dg_msg(transcript: str, is_final: bool = False, speech_final: bool = False, confidence: float = 0.95):
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "duration": 0.4,
        "channel": {
            "alternatives": [
                {"transcript": transcript, "confidence": confidence}
            ]
        },
    }


def _final_metrics(lang: str = "en"):
    return {"language": lang, "audio_duration_s": 0.4, "confidence": 0.95}


def test_01_multiple_partials_collapse_to_single_final(caplog):
    sess, partials, finals = _make_dg_session()

    def _noop_create_task(coro):
        coro.close()
        t = MagicMock()
        t.done.return_value = True
        return t

    with patch("src.services.deepgram_stt_service.asyncio.create_task", side_effect=_noop_create_task):
        with caplog.at_level(logging.INFO):
            _drive_coro(sess._handle_results_message(_dg_msg("Yeah.", is_final=False)))
            _drive_coro(sess._handle_results_message(_dg_msg("Yeah. Please tell.", is_final=False)))
            _drive_coro(sess._handle_results_message(_dg_msg("Yeah. Please tell me about pricing.", is_final=True, speech_final=True)))

    assert len(partials) == 2
    assert len(finals) == 1
    assert finals[0][1] == "Yeah. Please tell me about pricing."
    assert "[STT_PARTIAL_UPDATED]" in caplog.text


def test_02_short_pause_within_sentence_holds_and_merges(caplog):
    sess, partials, finals = _make_dg_session()
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._handle_results_message(_dg_msg("Yeah. Please tell", is_final=True, speech_final=True)))
        assert len(finals) == 0
        assert "[STT_INCOMPLETE_FRAGMENT_HELD]" in caplog.text

        _drive_coro(sess._handle_results_message(_dg_msg("me about pricing.", is_final=True, speech_final=True)))

    assert len(finals) == 1
    assert finals[0][1] == "Yeah. Please tell me about pricing."
    assert "[STT_CONTINUATION_MERGED]" in caplog.text


def test_03_separate_sentences_with_genuine_pause_stay_separate():
    sess, partials, finals = _make_dg_session()
    _drive_coro(sess._handle_results_message(_dg_msg("I want to book a demo.", is_final=True, speech_final=True)))
    _drive_coro(sess._handle_results_message(_dg_msg("Can you tell me the pricing?", is_final=True, speech_final=True)))

    assert len(finals) == 2
    assert finals[0][1] == "I want to book a demo."
    assert finals[1][1] == "Can you tell me the pricing?"
    assert finals[0][0] != finals[1][0]


def test_04_short_valid_yes_accepted_immediately():
    sess, partials, finals = _make_dg_session()
    _drive_coro(sess._handle_results_message(_dg_msg("Yes", is_final=True, speech_final=True)))
    assert len(finals) == 1
    assert finals[0][1] == "Yes"


def test_05_short_incomplete_fragment_and_continuation(caplog):
    sess, partials, finals = _make_dg_session()
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._handle_results_message(_dg_msg("So this is", is_final=True, speech_final=True)))
        assert len(finals) == 0
        _drive_coro(sess._handle_results_message(_dg_msg("about your AI receptionist.", is_final=True, speech_final=True)))

    assert len(finals) == 1
    assert finals[0][1] == "So this is about your AI receptionist."
    assert "[STT_INCOMPLETE_FRAGMENT_HELD]" in caplog.text
    assert "[STT_CONTINUATION_MERGED]" in caplog.text


def test_06_different_utt_ids_continuing_same_thought_merge_in_sip_handler(caplog):
    sip = _make_sip_session("call-merge-6")
    with caplog.at_level(logging.INFO):
        # Single-word incomplete fragment waits briefly for continuation; multi-word utterances fire immediately
        _drive_coro(sip._on_deepgram_final("utt-10", "to", _final_metrics()))
        assert len(sip._triggered) == 0
        assert sip._emitted[-1][0] == "CUSTOMER_PARTIAL"

        _drive_coro(sip._on_deepgram_final("utt-11", "book the demo for tomorrow.", _final_metrics()))

    assert len(sip._triggered) == 1
    assert sip._triggered[0] == ("utt-10", "to book the demo for tomorrow.")
    assert any(m == ("CUSTOMER_FINAL", "utt-10", "to book the demo for tomorrow.") for m in sip._emitted)
    assert "[STT_FINAL_ACCEPTED]" in caplog.text
    assert "[STT_AI_TRIGGER]" in caplog.text


def test_07_duplicate_final_ignored(caplog):
    sip = _make_sip_session("call-dup-7")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_final("utt-7", "Book a demo please.", _final_metrics()))
        _drive_coro(sip._on_deepgram_final("utt-7", "Book a demo please.", _final_metrics()))

    assert len(sip._triggered) == 1
    assert "[STT_DUPLICATE_FINAL_IGNORED]" in caplog.text


def test_08_late_interim_after_final_ignored():
    sip = _make_sip_session("call-late-8")
    _drive_coro(sip._on_deepgram_final("utt-8", "Hello, I need pricing.", _final_metrics()))
    _drive_coro(sip._on_deepgram_partial("utt-8", "Hello, I need", 0.2, "en"))

    partials_for_utt = [m for m in sip._emitted if m[0] == "CUSTOMER_PARTIAL" and m[1] == "utt-8"]
    finals_for_utt = [m for m in sip._emitted if m[0] == "CUSTOMER_FINAL" and m[1] == "utt-8"]
    assert partials_for_utt == []
    assert len(finals_for_utt) == 1


def test_09_same_words_in_separate_turns_accepted():
    sip = _make_sip_session("call-same-9")
    _drive_coro(sip._on_deepgram_final("utt-9a", "Yes", _final_metrics()))
    _drive_coro(sip._on_deepgram_final("utt-9b", "Yes", _final_metrics()))

    assert len(sip._triggered) == 2
    assert sip._triggered[0] == ("utt-9a", "Yes")
    assert sip._triggered[1] == ("utt-9b", "Yes")


def test_10_two_concurrent_calls_isolated():
    sip_a = _make_sip_session("call-A")
    sip_b = _make_sip_session("call-B")

    _drive_coro(sip_a._on_deepgram_final("utt-1", "to", _final_metrics()))
    _drive_coro(sip_b._on_deepgram_final("utt-1", "I need pricing.", _final_metrics()))
    _drive_coro(sip_a._on_deepgram_final("utt-2", "a follow up.", _final_metrics()))

    assert sip_b._triggered == [("utt-1", "I need pricing.")]
    assert sip_a._triggered == [("utt-1", "to a follow up.")]


def test_11_single_ai_trigger_per_completed_turn(caplog):
    sip = _make_sip_session("call-trigger-11")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_partial("utt-11", "Can you tell me", 0.2, "en"))
        _drive_coro(sip._on_deepgram_partial("utt-11", "Can you tell me the cost", 0.3, "en"))
        _drive_coro(sip._on_deepgram_final("utt-11", "Can you tell me the cost?", _final_metrics()))

    assert len(sip._triggered) == 1
    assert caplog.text.count("[STT_AI_TRIGGER]") == 1


def test_12_tts_first_sentence_and_first_audio_speed_and_dedup(caplog):
    from src.services.murf_tts import _get_murf_http_client

    client = _get_murf_http_client()
    assert client is not None

    sip = _make_sip_session("call-tts-12")
    sip._active_turn_id = 5
    sip._speak_lock = None
    sip._enqueuing_audio = False
    sip._play_pcm_or_ulaw = AsyncMock(return_value=120)

    synth_calls = []

    async def fake_synth(text, language="en", voice_id=None):
        synth_calls.append(text)
        return b"\xff" * 400

    def _noop_create_task(coro):
        coro.close()
        t = MagicMock()
        t.done.return_value = True
        return t

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(side_effect=fake_synth)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        with caplog.at_level(logging.INFO):
            metrics1 = {"turn_id": 5, "utt_id": "utt-12", "is_chunk": True, "chunk_idx": 0}
            _drive_coro(sip._speak_locked("Sure, I can help with that.", "general", metrics=metrics1))
            # Duplicate same (turn_id, chunk text) should hit per-turn chunk cache
            metrics_dup = {"turn_id": 5, "utt_id": "utt-12", "is_chunk": True, "chunk_idx": 1}
            _drive_coro(sip._speak_locked("Sure, I can help with that.", "general", metrics=metrics_dup))

    assert len(synth_calls) == 1
    assert "tts_first_audio" in metrics1
    assert "[TTS_FIRST_AUDIO_READY]" in caplog.text
    assert "provider=murf" in caplog.text
    assert "voice_id=en-IN-isha" in caplog.text


def test_13_barge_in_and_stale_turn_cancellation_intact(caplog):
    sip = _make_sip_session("call-barge-13")
    sip._active_turn_id = 9
    sip._barge_in_event.is_set.return_value = True
    sip._play_pcm_or_ulaw = AsyncMock()

    def _noop_create_task(coro):
        coro.close()
        t = MagicMock()
        t.done.return_value = True
        return t

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(return_value=b"\xff" * 400)
        with caplog.at_level(logging.INFO):
            _drive_coro(sip._speak_locked("Stale response", "general", metrics={"turn_id": 8}))

    mock_tts.synthesize_speech_async.assert_not_called()
    sip._play_pcm_or_ulaw.assert_not_called()
    assert "[STALE_RESPONSE_REJECTED]" in caplog.text


def test_14_booking_slot_payload_and_murf_credentials_preserved():
    from src.services.murf_tts import murf_tts

    key, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"

    sip = _make_sip_session("call-slot-14")
    # Even if an email or phone number happens to end with short words, it is accepted
    _drive_coro(sip._on_deepgram_final("utt-slot", "john@example.com", _final_metrics()))
    assert sip._triggered == [("utt-slot", "john@example.com")]
