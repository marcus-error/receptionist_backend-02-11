"""Regression tests for valid conversational questions, bounded hold timeout release, and adjacent duplicate Hello handling."""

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

from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    """Drive a coroutine synchronously without creating an asyncio event loop (WinError 10106 safe)."""
    result = None
    try:
        while True:
            yielded = coro.send(result)
            if yielded is not None:
                raise AssertionError(f"Unexpected awaited future in unit test: {yielded!r}")
            result = None
    except StopIteration as stop:
        return stop.value


def _make_dg_session(call_id="call-dg-silence"):
    partials = []
    finals = []

    async def on_partial(utt_id, text, duration_s=0.0, detected_lang=""):
        partials.append((utt_id, text, duration_s, detected_lang))

    async def on_final(utt_id, text, metrics):
        finals.append((utt_id, text, metrics))

    sess = DeepgramStreamingSession(
        call_id=call_id,
        on_partial=on_partial,
        on_final=on_final,
    )
    sess.language = "en"
    return sess, partials, finals


def _make_sip_session(call_sid="call-sip-silence"):
    sess = SipCallSession.__new__(SipCallSession)
    sess.call_sid = call_sid
    sess.session_id = f"sess-{call_sid}"
    sess.organization_id = 1
    sess.active_script_id = None
    sess.business_type = "GENERAL"
    sess.current_lang = "en"
    sess.preferred_response_language = "en"
    sess.stt_language_confidence = 0.95
    sess.language_code = "en"
    sess.detected_language = "English"
    sess.detected_utterance_language = "en"
    sess.ai_response_language = "en"
    sess.transcript_language = "en"
    sess.language_switch_requested = False
    sess.human_attended = False
    sess.booking_session = None
    sess.ended = False
    sess._trigger_barge_in = MagicMock()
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
    sess._held_stt_task = None
    sess._last_accepted_final_norm = ""
    sess._last_accepted_final_time = 0.0
    sess._last_accepted_utt_id = None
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


def _final_metrics(conf=0.95):
    return {"language": "en", "audio_duration_s": 0.5, "confidence": conf}


def _dg_msg(transcript: str, is_final: bool = True, speech_final: bool = True, confidence: float = 0.95):
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "duration": 0.5,
        "channel": {"alternatives": [{"transcript": transcript, "confidence": confidence}]},
    }


def test_01_you_are_calling_from_receives_ai_response(caplog):
    dg, _, finals = _make_dg_session("sip_out_7c26b26119")
    sip = _make_sip_session("sip_out_7c26b26119")
    with caplog.at_level(logging.INFO):
        _drive_coro(dg._handle_results_message(_dg_msg("You are calling from?", confidence=0.95)))
        assert len(finals) == 1
        utt_id, text, metrics = finals[0]
        _drive_coro(sip._on_deepgram_final(utt_id, text, metrics))

    assert sip._triggered == [(utt_id, "You are calling from?")]
    assert "[STT_VALID_QUESTION_ACCEPTED]" in caplog.text
    assert "[STT_AI_TRIGGER]" in caplog.text
    assert "[STT_FRAGMENT_HELD]" not in caplog.text


def test_02_where_are_you_calling_from_receives_ai_response(caplog):
    sip = _make_sip_session("call-where-2")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_final("utt-20", "Where are you calling from?", _final_metrics()))

    assert sip._triggered == [("utt-20", "Where are you calling from?")]
    assert "[STT_VALID_QUESTION_ACCEPTED]" in caplog.text


def test_03_who_are_you_calling_for_and_what_looking_for_receive_ai_response(caplog):
    sip = _make_sip_session("call-who-3")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_final("utt-30", "Who are you calling for?", _final_metrics()))
        _drive_coro(sip._on_deepgram_final("utt-31", "What are you looking for?", _final_metrics()))

    assert sip._triggered == [
        ("utt-30", "Who are you calling for?"),
        ("utt-31", "What are you looking for?"),
    ]
    assert caplog.text.count("[STT_VALID_QUESTION_ACCEPTED]") == 2


def test_04_please_tell_me_about_waits_briefly_for_continuation(caplog):
    sip = _make_sip_session("call-hold-4")
    with caplog.at_level(logging.INFO):
        # Single-word incomplete fragment waits briefly (300ms) for continuation
        _drive_coro(sip._on_deepgram_final("utt-40", "to", _final_metrics()))

    assert sip._triggered == []
    assert sip._held_stt_fragment is not None or sip._consecutive_final_buffer is not None
    assert sip._emitted[-1] == ("CUSTOMER_PARTIAL", "utt-40", "to")


def test_05_continuation_merged_into_one_customer_turn(caplog):
    sip = _make_sip_session("call-merge-5")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_final("utt-50", "to", _final_metrics()))
        _drive_coro(sip._on_deepgram_final("utt-51", "book a demo.", _final_metrics()))

    assert sip._triggered == [("utt-50", "to book a demo.")]
    assert sip._held_stt_fragment is None
    assert "[STT_CONTINUATION_RECEIVED]" in caplog.text or "[STT_CONSECUTIVE_FINAL_MERGED]" in caplog.text
    assert caplog.text.count("[STT_AI_TRIGGER]") == 1


def test_06_genuinely_incomplete_phrase_released_after_hold_timeout(caplog):
    sip = _make_sip_session("call-release-6")
    with caplog.at_level(logging.INFO):
        _drive_coro(sip._on_deepgram_final("utt-60", "to", _final_metrics()))
        assert sip._triggered == []
        # Trigger the bounded hold release callback as if 300ms timeout elapsed
        if sip._consecutive_final_buffer is not None:
            _drive_coro(sip._flush_consecutive_final_after_debounce("utt-60", 0.0))
        else:
            _drive_coro(sip._release_held_stt_fragment("utt-60", 0.0))

    assert sip._triggered == [("utt-60", "to")]
    assert sip._held_stt_fragment is None
    assert caplog.text.count("[STT_AI_TRIGGER]") == 1


def test_07_hello_receives_one_ai_response_not_duplicate_responses(caplog):
    # Layer 1: Deepgram session drops trailing duplicate "Hello?" even after reset_turn()
    dg, _, finals = _make_dg_session("call-hello-dg")
    with caplog.at_level(logging.INFO):
        _drive_coro(dg._handle_results_message(_dg_msg("Hello?")))
        dg.reset_turn(clear_audio_queue=False)
        _drive_coro(dg._handle_results_message(_dg_msg("Hello?")))

    assert len(finals) == 1
    assert finals[0][1] == "Hello?"
    assert "[STT_DUPLICATE_FINAL_IGNORED]" in caplog.text

    # Layer 2: SipCallSession drops adjacent duplicate "Hello?" across different utt_ids when turn active/speaking
    sip = _make_sip_session("call-hello-sip")
    sip._ai_speaking = True
    _drive_coro(sip._on_deepgram_final("utt-100", "Hello?", _final_metrics()))
    _drive_coro(sip._on_deepgram_final("utt-101", "Hello?", _final_metrics()))
    assert len(sip._triggered) == 1


def test_08_two_different_calls_remain_isolated():
    sip_a = _make_sip_session("call-iso-A")
    sip_b = _make_sip_session("call-iso-B")

    _drive_coro(sip_a._on_deepgram_final("utt-1", "to", _final_metrics()))
    _drive_coro(sip_b._on_deepgram_final("utt-1", "You are calling from?", _final_metrics()))
    _drive_coro(sip_a._on_deepgram_final("utt-2", "support hours.", _final_metrics()))

    assert sip_b._triggered == [("utt-1", "You are calling from?")]
    assert sip_a._triggered == [("utt-1", "to support hours.")]


def test_09_barge_in_and_existing_tts_playback_work(caplog):
    sip = _make_sip_session("call-tts-9")
    sip._active_turn_id = 4
    sip._speak_lock = None
    sip._enqueuing_audio = False
    sip.audio_send_callback = MagicMock()
    sip._play_pcm_or_ulaw = AsyncMock(return_value=100)

    def _noop_create_task(coro):
        coro.close()
        m = MagicMock()
        m.done.return_value = True
        return m

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(return_value=b"\xff" * 400)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        with caplog.at_level(logging.INFO):
            _drive_coro(sip._speak_locked("Hello, this is CallZenza.", "general", metrics={"turn_id": 4, "utt_id": "utt-9"}))
        mock_tts.synthesize_speech_async.assert_awaited_once()
        assert "[TTS_COMPLETED]" in caplog.text

        # Now test barge-in stale turn rejection
        sip._barge_in_event.is_set.return_value = True
        with caplog.at_level(logging.INFO):
            _drive_coro(sip._speak_locked("Should not speak", "general", metrics={"turn_id": 3, "utt_id": "utt-9"}))
        assert "[STALE_RESPONSE_REJECTED]" in caplog.text


def test_10_booking_and_existing_flows_unchanged():
    from src.services.murf_tts import murf_tts

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"

    sip = _make_sip_session("call-book-10")
    _drive_coro(sip._on_deepgram_final("utt-slot", "customer@example.com", _final_metrics()))
    assert sip._triggered == [("utt-slot", "customer@example.com")]
