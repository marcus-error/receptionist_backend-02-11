"""Regression tests for RTPTransmitQueue backlog, turn ownership, bounded depth, and TX status telemetry."""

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


def _make_rtp_client():
    sip_reg.get_registrar()
    return pyVoIP.RTP.RTPClient(
        {0: pyVoIP.RTP.PayloadType.PCMU},
        "127.0.0.1",
        10006,
        "127.0.0.1",
        10008,
        pyVoIP.RTP.TransmitType.SENDRECV,
    )


def _make_sip_with_rtp(call_sid="call-rtp-test"):
    client = _make_rtp_client()
    sess = SipCallSession.__new__(SipCallSession)
    sess.call_sid = call_sid
    sess.session_id = f"sess-{call_sid}"
    sess.organization_id = 1
    sess.active_script_id = None
    sess.business_type = "GENERAL"
    sess.current_lang = "en"
    sess.preferred_response_language = "en"
    sess.stt_language_confidence = 0.96
    sess.language_code = "en"
    sess.detected_language = "English"
    sess.detected_utterance_language = "en"
    sess.ai_response_language = "en"
    sess.transcript_language = "en"
    sess.language_switch_requested = False
    sess.human_attended = False
    sess.booking_session = None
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
    sess._active_turn_id = 1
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
    sess.pyvoip_call = SimpleNamespace(RTPClients=[client])
    sess.audio_send_callback = lambda data: client.pmout.write(data)
    sess.audio_clear_callback = lambda: client.pmout.clear()
    sess._is_turn_stale = lambda tid: (tid is not None and tid != sess._active_turn_id) or (tid in sess._interrupted_turn_ids)
    sess._is_ai_echo = lambda text: False
    sess._speak_lock = None
    sess._enqueuing_audio = False
    sess._emit_status = AsyncMock()
    sess._emit_transcript_typed = AsyncMock()
    return sess, client


def _noop_create_task(coro):
    coro.close()
    m = MagicMock()
    m.done.return_value = True
    return m


async def _sync_to_thread(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def test_01_short_ai_response_with_empty_queue(caplog):
    sess, client = _make_sip_with_rtp("call-rtp-1")
    assert client.pmout.queue_depth_packets == 0

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_sync_to_thread), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(return_value=b"\x80" * 1600)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        with caplog.at_level(logging.INFO):
            metrics = {"turn_id": 1, "utt_id": "utt-1"}
            _drive_coro(sess._speak_locked("Sure, I can help.", "general", metrics=metrics))

    assert client.pmout.queue_depth_packets == 10
    assert "status=ENQUEUED" in caplog.text
    assert "[RTP_TX_DROP]" not in caplog.text
    assert "rtp_tx_start" in metrics


def test_02_long_ai_response_500_plus_packets_and_bounded_backlog():
    client = _make_rtp_client()
    pmout = client.pmout
    pmout.set_active_turn(1)

    # 555 packets = 88,800 bytes (~11.12s)
    payload_555 = b"\x80" * (160 * 555)
    assert pmout.write_for_turn(payload_555, turn_id=1) is True
    assert pmout.queue_depth_packets == 555

    # Drain all 555 packets FIFO cleanly
    for _ in range(555):
        pkt = pmout.read(160)
        assert len(pkt) == 160
        assert pkt == b"\x80" * 160
    assert pmout.queue_depth_packets == 0

    # Verify bounded MAX_BACKLOG_BYTES prevents unbounded growth
    oversized = b"\x81" * (pmout.MAX_BACKLOG_BYTES + 1600)
    pmout.write(oversized)
    assert pmout.queue_depth_bytes <= pmout.MAX_BACKLOG_BYTES
    assert pmout.dropped_packet_count >= 10


def test_03_multiple_consecutive_turns_clear_stale_queue():
    sess, client = _make_sip_with_rtp("call-rtp-3")
    client.pmout.set_active_turn(1)
    client.pmout.write_for_turn(b"\x80" * (160 * 200), turn_id=1)
    assert client.pmout.queue_depth_packets == 200

    sess._run_ai_pipeline = AsyncMock()
    _drive_coro(sess._on_deepgram_final("utt-2", "I need pricing details please.", {"confidence": 0.96, "audio_duration_s": 0.8}))
    assert client.pmout.queue_depth_packets == 0


def test_04_customer_interrupts_while_audio_queued():
    sess, client = _make_sip_with_rtp("call-rtp-4")
    client.pmout.set_active_turn(1)
    client.pmout.write_for_turn(b"\x80" * (160 * 100), turn_id=1)
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 2.0

    sess._trigger_barge_in(reason="customer_speech", new_turn_id=2, utt_id="utt-4", interrupted_turn_id=1)
    assert client.pmout.queue_depth_packets == 0


def test_05_customer_speaks_immediately_after_playback_completes():
    sess, client = _make_sip_with_rtp("call-rtp-5")
    sess._ai_speaking = False
    sess._ai_speaking_until = 0.0
    sess._run_ai_pipeline = AsyncMock()

    _drive_coro(sess._on_deepgram_final("utt-5", "Tell me about Payroll software.", {"confidence": 0.95, "audio_duration_s": 0.7}))
    sess._run_ai_pipeline.assert_awaited_once()


def test_06_rtp_queue_returns_to_zero_after_playback():
    client = _make_rtp_client()
    client.pmout.write(b"\x80" * 480)
    assert client.pmout.queue_depth_packets == 3
    for _ in range(3):
        client.pmout.read(160)
    assert client.pmout.queue_depth_packets == 0
    assert client.pmout.queue_depth_bytes == 0


def test_07_no_duplicate_packet_enqueue_when_streamed_chunks_used(caplog):
    sess, client = _make_sip_with_rtp("call-rtp-7")

    async def fake_stream_synth(text, language="en", voice_id=None, on_chunk=None):
        chunk = b"\x80" * 320
        if on_chunk:
            on_chunk(chunk)
            on_chunk(chunk)
        return chunk + chunk

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(side_effect=fake_stream_synth)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        with caplog.at_level(logging.INFO):
            metrics = {"turn_id": 1, "utt_id": "utt-7"}
            _drive_coro(sess._speak_locked("Streamed response text.", "general", metrics=metrics))

    # Exactly 2 streamed chunks (640B = 4 packets), NOT doubled to 8 packets
    assert client.pmout.queue_depth_bytes == 640
    assert "[FIRST_RTP_PACKET_SENT]" in caplog.text
    assert "[RTP_TX_DROP]" not in caplog.text


def test_08_no_old_turn_audio_after_barge_in():
    client = _make_rtp_client()
    pmout = client.pmout
    pmout.set_active_turn(1)
    assert pmout.write_for_turn(b"\x11" * 320, turn_id=1) is True

    # Barge-in advances active turn to 2 and clears turn 1
    pmout.set_active_turn(2)
    cleared = pmout.clear_for_turn(expected_turn_id=1)
    assert cleared == 320
    assert pmout.write_for_turn(b"\x11" * 320, turn_id=1) is False
    assert pmout.write_for_turn(b"\x22" * 320, turn_id=2) is True
    assert pmout.read(160) == b"\x22" * 160


def test_09_rtp_send_failure_logged_accurately(caplog):
    sess, _ = _make_sip_with_rtp("call-rtp-9")
    sess.audio_send_callback = MagicMock(side_effect=OSError("UDP socket down"))

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_sync_to_thread), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(return_value=b"\x80" * 320)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        with caplog.at_level(logging.INFO):
            _drive_coro(sess._speak_locked("Testing send failure.", "general", metrics={"turn_id": 1, "utt_id": "utt-9"}))

    assert "status=SEND_FAILED" in caplog.text
    assert "[RTP_TX_FAILED]" in caplog.text
    assert "send_errors=1" in caplog.text


def test_10_first_packet_time_measured_separately_from_full_playback():
    sess, client = _make_sip_with_rtp("call-rtp-10")

    async def fake_stream_synth(text, language="en", voice_id=None, on_chunk=None):
        if on_chunk:
            on_chunk(b"\x80" * 1600)  # first 200ms chunk immediately
        return b"\x80" * 8000         # total 1.0s audio

    with patch("src.services.sip_call_handler.tts_service") as mock_tts, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_noop_create_task):
        mock_tts.synthesize_speech_async = AsyncMock(side_effect=fake_stream_synth)
        mock_tts.last_result = SimpleNamespace(actual_provider="murf", voice_id="en-IN-isha")
        metrics = {"turn_id": 1, "utt_id": "utt-10", "t_speech_endpoint": time.monotonic() - 0.05}
        _drive_coro(sess._speak_locked("First packet timing test.", "general", metrics=metrics))

    assert "rtp_tx_start" in metrics
    assert "rtp_enqueue_ms" in metrics
    assert metrics["rtp_enqueue_ms"] >= 1
