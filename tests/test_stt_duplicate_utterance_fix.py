import asyncio
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.booking_state_service import BookingState, booking_state_service
from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    """Drive a coroutine synchronously on Windows sandbox without creating socketpair event loops."""
    stack = [coro]
    res = None
    while stack:
        current = stack[-1]
        try:
            val = current.send(res)
            res = None
            if asyncio.iscoroutine(val):
                stack.append(val)
        except StopIteration as stop:
            stack.pop()
            res = stop.value
    return res


def _apply_ui_transcript_reducer(messages: list, event: dict) -> list:
    """Mirror frontend CallContext transcript reduction by (utterance_id, role)."""
    utt_id = event["utterance_id"]
    role = event["role"]
    is_partial = bool(event["is_partial"])
    idx = next((i for i, m in enumerate(messages) if m["utterance_id"] == utt_id and m["role"] == role), -1)
    if idx != -1:
        updated = list(messages)
        updated[idx] = {**updated[idx], "text": event["text"], "is_partial": is_partial}
        return updated
    if role == "customer" and not is_partial and messages and messages[-1]["role"] == "customer" and messages[-1]["is_partial"]:
        updated = list(messages)
        updated[-1] = {**updated[-1], "utterance_id": utt_id, "text": event["text"], "is_partial": False}
        return updated
    return messages + [{"utterance_id": utt_id, "role": role, "text": event["text"], "is_partial": is_partial}]


def test_1_6_7_8_partials_then_single_final_updates_ui_and_triggers_ai_once(caplog):
    emitted = []
    async def mock_emit(event_name, payload):
        emitted.append((event_name, payload))

    sess = SipCallSession(caller_phone="+919876543210", call_sid="stt_t1_call", organization_id=1)
    ai_calls = []

    async def fake_ai(text, metrics):
        assert sess._get_utt_state(metrics["utt_id"]) == "PROCESSING"
        ai_calls.append((metrics["utt_id"], text))

    with caplog.at_level(logging.INFO), \
         patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit), \
         patch.object(sess, "_run_ai_pipeline", side_effect=fake_ai):
        # Test 6: Multiple partial events must NOT trigger AI generation
        _drive_coro(sess._on_deepgram_partial("utt_201", "Okay. I want to book the", 0.7))
        assert sess._get_utt_state("utt_201") == "RECEIVING_PARTIAL"
        _drive_coro(sess._on_deepgram_partial("utt_201", "Okay. I want to book a demo.", 1.3))
        assert sess._get_utt_state("utt_201") == "RECEIVING_PARTIAL"
        assert len(ai_calls) == 0

        # Test 7: Authoritative final triggers AI exactly once
        _drive_coro(sess._on_deepgram_final("utt_201", "Okay. I want to book a demo.", {"confidence": 0.96, "audio_duration_s": 1.4}))
        assert sess._get_utt_state("utt_201") == "PROCESSED"
        assert len(ai_calls) == 1
        assert ai_calls[0] == ("utt_201", "Okay. I want to book a demo.")

    # Test 8: UI receives provisional partial updates and replaces into ONE finalized customer message
    ui_messages = []
    for ev_name, payload in emitted:
        if ev_name == "transcript_event":
            ui_messages = _apply_ui_transcript_reducer(ui_messages, payload)

    assert len(ui_messages) == 1
    assert ui_messages[0]["utterance_id"] == "utt_201"
    assert ui_messages[0]["text"] == "Okay. I want to book a demo."
    assert ui_messages[0]["is_partial"] is False
    assert "[STT_PARTIAL_UPDATED]" in caplog.text
    assert "[STT_FINAL_ACCEPTED]" in caplog.text
    assert "[STT_AI_TRIGGER]" in caplog.text
    assert "trigger_source=FINAL generation_count=1" in caplog.text


def test_2_and_3_duplicate_final_and_late_partial_ignored(caplog):
    emitted = []
    async def mock_emit(event_name, payload):
        emitted.append((event_name, payload))

    sess = SipCallSession(caller_phone="+919876543210", call_sid="stt_t23_call", organization_id=1)
    ai_mock = AsyncMock()

    with caplog.at_level(logging.INFO), \
         patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit), \
         patch.object(sess, "_run_ai_pipeline", new=ai_mock):
        _drive_coro(sess._on_deepgram_partial("utt_301", "Can you please", 0.5))
        _drive_coro(sess._on_deepgram_final("utt_301", "Can you please repeat my email address?", {"confidence": 0.95, "audio_duration_s": 1.6}))
        # Test 2: Duplicate final callback for same utt_id
        _drive_coro(sess._on_deepgram_final("utt_301", "Can you please repeat my email address?", {"confidence": 0.95, "audio_duration_s": 1.6}))
        # Test 3: Late partial arriving AFTER final for same utt_id must NOT overwrite final or emit partial
        _drive_coro(sess._on_deepgram_partial("utt_301", "Can you please repeat", 1.7))

    assert ai_mock.call_count == 1
    final_transcript_events = [p for e, p in emitted if e == "transcript_event" and not p["is_partial"]]
    partial_after_final = [p for e, p in emitted if e == "transcript_event" and p["is_partial"] and "repeat" in p["text"]]
    assert len(final_transcript_events) == 1
    assert len(partial_after_final) == 0
    assert "[STT_DUPLICATE_FINAL_IGNORED]" in caplog.text
    assert "[STT_LATE_PARTIAL_IGNORED]" in caplog.text


def test_4_identical_text_in_two_different_utterances_not_deduplicated():
    emitted = []
    async def mock_emit(event_name, payload):
        emitted.append((event_name, payload))

    sess = SipCallSession(caller_phone="+919876543210", call_sid="stt_t4_same_text", organization_id=1)
    ai_calls = []

    async def fake_ai(text, metrics):
        ai_calls.append((metrics["utt_id"], text))

    with patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit), \
         patch.object(sess, "_run_ai_pipeline", side_effect=fake_ai):
        # Same text across two genuinely distinct utterance IDs within < 1s -> BOTH must be accepted
        _drive_coro(sess._on_deepgram_final("utt_401", "Yes.", {"confidence": 0.96, "audio_duration_s": 0.4}))
        _drive_coro(sess._on_deepgram_final("utt_402", "Yes.", {"confidence": 0.96, "audio_duration_s": 0.4}))

    assert ai_calls == [("utt_401", "Yes."), ("utt_402", "Yes.")]
    finals = [p for e, p in emitted if e == "transcript_event" and not p["is_partial"]]
    assert len(finals) == 2
    assert [f["utterance_id"] for f in finals] == ["utt_401", "utt_402"]


def test_5_concurrent_calls_have_isolated_utterance_tracking():
    async def mock_emit(event_name, payload):
        pass

    sess_a = SipCallSession(caller_phone="+919000000001", call_sid="stt_conc_A", organization_id=1)
    sess_b = SipCallSession(caller_phone="+919000000002", call_sid="stt_conc_B", organization_id=2)
    ai_a = AsyncMock()
    ai_b = AsyncMock()

    with patch("src.sockets.socket_manager.sio.emit", side_effect=mock_emit), \
         patch.object(sess_a, "_run_ai_pipeline", new=ai_a), \
         patch.object(sess_b, "_run_ai_pipeline", new=ai_b):
        # Identical utt_id 'utt_100' across two concurrent calls remains strictly isolated
        _drive_coro(sess_a._on_deepgram_final("utt_100", "Hello from A", {"confidence": 0.95, "audio_duration_s": 0.8}))
        _drive_coro(sess_b._on_deepgram_final("utt_100", "Hello from B", {"confidence": 0.95, "audio_duration_s": 0.8}))

        assert ai_a.call_count == 1
        assert ai_b.call_count == 1
        assert sess_a._get_utt_state("utt_100") == "PROCESSED"
        assert sess_b._get_utt_state("utt_100") == "PROCESSED"
        _drive_coro(sess_a.stop())
    # Stopping call A clears only call A's utterance state, leaving call B intact
    assert sess_a._get_utt_state("utt_100") is None
    assert sess_b._get_utt_state("utt_100") == "PROCESSED"


def test_9_and_10_barge_in_and_booking_workflow_unaffected_plus_dangling_prefix_guard():
    # Verify dangling prefix helper prevents splitting "Okay. I want to book the" / "Can you please"
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Okay. I want to book the") is True
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Hello? Are you") is True
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Can you please") is True
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Okay. I want to book a demo.") is False

    cleared = []
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="stt_t9_barge_book",
        organization_id=1,
        audio_clear_callback=lambda: cleared.append(True),
    )
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 2.0
    sess._active_turn_id = 1
    sess._turn_counter = 1

    with patch("src.sockets.socket_manager.sio.emit", new=AsyncMock()):
        _drive_coro(sess._on_deepgram_partial("utt_901", "Book a demo please", 0.6))

    # Test 9: Partial speech barge-in cleared playback cleanly without triggering AI yet
    assert len(cleared) >= 1
    assert sess._barge_in_event.is_set() is True

    # Test 10: Booking workflow progression still advances cleanly
    sess.booking_session.state = BookingState.IDLE
    resp = booking_state_service.process_booking_turn("I want to book an appointment tomorrow at 11 AM", sess.booking_session)
    assert resp
    assert sess.booking_session.date is not None
