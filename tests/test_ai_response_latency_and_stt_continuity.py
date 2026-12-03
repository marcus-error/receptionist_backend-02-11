import asyncio
import os
import sys
import time
import re
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["APP_ENV"] = "test"
os.environ["PYTEST_CURRENT_TEST"] = "1"
backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.sip_call_handler import SipCallHandler
from src.services.language_service import language_service


def run_coro(coro):
    """Executes a coroutine chain synchronously without starting a socket-based event loop."""
    stack = [coro]
    res = None
    while stack:
        current = stack[-1]
        try:
            val = current.send(res)
            res = None
            if asyncio.iscoroutine(val):
                stack.append(val)
        except StopIteration as e:
            stack.pop()
            res = e.value
    return res



def test_subsequent_utterance_starting_with_yeah_not_dropped():
    """
    Critical real-call scenario (Call ID 581):
    Turn 1: Caller says "Yeah. What are the products you have." -> Finalized.
    AI responds: "We offer several solutions including AI Voice Agents..."
    Turn 2: Caller immediately says "Yeah. Please tell me about AI agent."
    Expected:
    - Turn 2 must NOT be dropped by duplicate frame filtering!
    - Turn 2 must successfully unfinalize and trigger on_final.
    """
    final_dispatched = []

    def handle_final(utt_id, text, metrics):
        final_dispatched.append((utt_id, text))

    session = DeepgramStreamingSession(
        call_id="test_call_yeah_seq",
        on_final=handle_final,
        sample_rate=8000
    )
    session._running = True

    with patch("asyncio.create_task") as mock_ct:
        fake_task = MagicMock()
        fake_task.done.return_value = False
        mock_ct.return_value = fake_task

        # Turn 1: Finalize first utterance
        turn1_msg = {
            "channel": {"alternatives": [{"transcript": "Yeah. What are the products you have.", "confidence": 0.95}]},
            "is_final": True,
            "speech_final": True,
            "duration": 2.1
        }
        run_coro(session._handle_results_message(turn1_msg))
        assert len(final_dispatched) == 1
        assert "What are the products" in final_dispatched[0][1]

        # Turn 2: Customer starts with "Yeah" (common prefix word matching last finalized text)
        turn2_partial = {
            "channel": {"alternatives": [{"transcript": "Yeah", "confidence": 0.92}]},
            "is_final": False,
            "speech_final": False,
            "duration": 0.3
        }
        run_coro(session._handle_results_message(turn2_partial))
        assert session._turn_finalized is False, "Turn 2 partial chunk must immediately unfinalize the session!"

        # Turn 2: Deepgram sends full text and endpoints
        turn2_final = {
            "channel": {"alternatives": [{"transcript": "Yeah. Please tell me about AI agent.", "confidence": 0.96}]},
            "is_final": True,
            "speech_final": True,
            "duration": 1.8
        }
        run_coro(session._handle_results_message(turn2_final))

        assert len(final_dispatched) == 2, "Second utterance 'Yeah. Please tell me about AI agent.' MUST NOT BE DROPPED!"
        assert "Please tell me about AI agent" in final_dispatched[1][1]
        assert final_dispatched[0][0] != final_dispatched[1][0], "Each utterance must have a unique utt_id!"


def test_interim_results_fallback_debounce_schedules_and_finalizes():
    """
    Telephone audio scenario:
    Deepgram streams only interim results (is_final=False, speech_final=False).
    Due to line noise, Deepgram never emits speech_final=True.
    Expected:
    - Adaptive fallback debounce task is scheduled.
    - Debounce finalize executes without waiting for another caller utterance.
    """
    final_dispatched = []

    def handle_final(utt_id, text, metrics):
        final_dispatched.append((utt_id, text, metrics))

    session = DeepgramStreamingSession(
        call_id="test_interim_debounce",
        on_final=handle_final,
        sample_rate=8000
    )
    session._running = True

    created_tasks = []
    with patch("asyncio.create_task") as mock_ct:
        def capture_task(coro):
            t = MagicMock()
            t.coro = coro
            t.done.return_value = False
            created_tasks.append(t)
            return t

        mock_ct.side_effect = capture_task

        # Send interim transcript
        interim_msg = {
            "channel": {"alternatives": [{"transcript": "Tell me about your voice receptionist", "confidence": 0.90}]},
            "is_final": False,
            "speech_final": False,
            "duration": 1.5
        }
        run_coro(session._handle_results_message(interim_msg))
        assert len(final_dispatched) == 0, "Not finalized yet during active speaking."
        assert len(created_tasks) == 1, "Fallback debounce task must be scheduled for interim transcript!"

        # Directly execute the fallback finalization that the debounce task triggers
        run_coro(session._finalize_utterance("Tell me about your voice receptionist", 0.90, 1.5))
        assert len(final_dispatched) == 1, "Interim transcript finalized without requiring another utterance!"
        assert "voice receptionist" in final_dispatched[0][1]


def test_reset_turn_clears_finalized_state_completely():
    """
    Verify reset_turn() clears _turn_finalized, _accumulated_finals, and duplicate filters
    so the next caller utterance is processed with zero delay.
    """
    session = DeepgramStreamingSession(call_id="test_reset_turn", sample_rate=8000)
    session._turn_finalized = True
    session._last_final_text = "Previous sentence"
    session._last_final_time = time.monotonic()
    session._accumulated_finals = ["Previous", "sentence"]

    session.reset_turn(clear_audio_queue=True)

    assert session._turn_finalized is False
    assert session._accumulated_finals == []
    assert session._current_turn_transcript == ""
    assert session._last_final_text == ""
    assert session._last_final_time == 0.0


def test_duplicate_websocket_packet_within_half_second_suppressed():
    """
    Duplicate protection:
    If Deepgram emits an identical trailing WebSocket frame within 0.5s for the same turn,
    it should be dropped to prevent duplicate execution.
    """
    final_dispatched = []

    def handle_final(utt_id, text, metrics):
        final_dispatched.append((utt_id, text))

    session = DeepgramStreamingSession(call_id="test_dup_packet", on_final=handle_final, sample_rate=8000)
    session._running = True

    msg = {
        "channel": {"alternatives": [{"transcript": "Good morning", "confidence": 0.99}]},
        "is_final": True,
        "speech_final": True,
        "duration": 0.8
    }
    run_coro(session._handle_results_message(msg))
    assert len(final_dispatched) == 1

    # Exact duplicate frame arriving 50ms later
    run_coro(session._handle_results_message(msg))
    assert len(final_dispatched) == 1, "Exact identical duplicate frame within 0.5s must be suppressed!"


def test_response_initiation_latency_stage_tracking():
    """
    Verify that T1 through T7 timestamps and stage latencies are correctly measured
    and that total initiation latency is tracked against the <= 2000ms target.
    """
    dummy_audio = b"RIFF" + b"\x00" * 3200
    dummy_pcmu = b"\xff" * 1600
    dummy_pcm16 = b"\x00\x01" * 1600

    emitted_events = []
    async def mock_emit(event, data):
        emitted_events.append((event, data))

    async def mock_tts(text, **kwargs):
        return dummy_audio

    with patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit), \
         patch("src.services.tts_service.tts_service.synthesize_speech_async", side_effect=mock_tts), \
         patch("src.services.sip_call_handler.convert_tts_to_pcmu_and_pcm16", return_value=(dummy_pcmu, dummy_pcm16)), \
         patch("asyncio.create_task") as mock_ct, \
         patch("asyncio.to_thread", side_effect=lambda fn, *args, **kwargs: fn(*args, **kwargs)), \
         patch("asyncio.wait_for", side_effect=asyncio.TimeoutError):
        fake_task = MagicMock()
        fake_task.done.return_value = False
        mock_ct.return_value = fake_task

        handler = SipCallHandler(caller_phone="+15551234567", call_sid="test_latency_metrics_001", organization_id=1)
        handler.audio_send_callback = MagicMock()

        t_now = time.monotonic()
        metrics = {
            "utt_id": "utt_test_lat",
            "audio_duration_s": 1.2,
            "endpointing_ms": 250,
            "first_partial_ms": 120,
            "finalization_latency_ms": 140,
            "rag_ms": 30,
            "llm_ms": 320,
            "intent_latency_ms": 15,
            "t_speech_endpoint": t_now - 0.75,
            "t_stt_final": t_now - 0.50,
            "tts_first_audio": t_now - 0.10,
            "tts_start": t_now - 0.35,
        }

        run_coro(handler._speak("We offer AI voice agents and smart chatbots.", "product_information", metrics))

        emitted_latency = None
        for ev, data in emitted_events:
            if ev == "pipeline_latency":
                emitted_latency = data
                break

        assert emitted_latency is not None, "pipeline_latency event must be emitted!"
        assert emitted_latency["call_sid"] == "test_latency_metrics_001"
        assert emitted_latency["total_latency_ms"] > 0
        assert emitted_latency["target_met"] is True, f"Expected total latency <= 2000ms, got {emitted_latency['total_latency_ms']}ms"


def test_immediate_response_to_ai_question_not_suppressed():
    """
    Customer answering 'Yes' or 'Agent' right after AI finishes speaking must NOT
    be suppressed by duplicate transcript detection even if within 1.5s.
    """
    async def mock_emit(event, data):
        pass

    with patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit):
        handler = SipCallHandler(caller_phone="+15551234567", call_sid="test_answering_yes", organization_id=1)
        
        pipeline_runs = []
        async def mock_run_ai(text, metrics):
            pipeline_runs.append((text, metrics))

        handler._run_ai_pipeline = mock_run_ai

        # Turn 1: Customer said "Yes"
        metrics1 = {"utt_id": "utt_yes_1", "confidence": 0.95, "audio_duration_s": 0.5}
        run_coro(handler._on_deepgram_final("utt_yes_1", "Yes", metrics1))
        assert len(pipeline_runs) == 1

        # AI speaks and completes
        handler._last_ai_speak_end_time = time.monotonic()
        handler._ai_speaking_until = 0.0

        # Turn 2: Customer replies "Yes" again (to AI prompt "Would you like to book?")
        metrics2 = {"utt_id": "utt_yes_2", "confidence": 0.95, "audio_duration_s": 0.5}
        run_coro(handler._on_deepgram_final("utt_yes_2", "Yes", metrics2))

        assert len(pipeline_runs) == 2, "Customer replying 'Yes' to an AI question must NOT be suppressed!"


def test_tamil_conversation_continuity_and_no_unnecessary_switching():
    """
    Verify Tamil conversation continuity:
    A caller speaking Tamil or asking questions in Tamil maintains the Tamil language response.
    """
    handler = SipCallHandler(caller_phone="+15551234567", call_sid="test_tamil_continuity", organization_id=1)
    handler.preferred_response_language = "ta"
    handler.current_lang = "ta"

    tamil_query = "உங்க voice agent பத்தி சொல்லுங்க"
    lang_res = language_service.resolve_call_language_turn(
        tamil_query,
        current_preferred_lang=handler.preferred_response_language,
        stt_lang="ta",
        confidence=0.95
    )

    assert lang_res["preferred_response_language"] == "ta", "Tamil language must be preserved!"
    assert lang_res["language_switch_requested"] is False, "Normal Tamil query must not trigger language switch!"
