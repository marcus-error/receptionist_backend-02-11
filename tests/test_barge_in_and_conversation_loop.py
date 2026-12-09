"""
Targeted regression tests for Conversation Loop, Turn Management, Stale Rejection,
RTPTransmitQueue Turn Ownership, and Barge-in Interruption Handling.
Uses synchronous coroutine driving / mocked sockets cleanly without creating event-loop socketpairs.
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.ai_service import ai_service
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    """Drive a coroutine whose awaits resolve without event-loop socketpair I/O."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_rtp_transmit_queue_turn_ownership_rejects_stale_and_preserves_newer_audio():
    import src.services.sip_registrar as sip_reg
    import pyVoIP.RTP

    sip_reg.get_registrar()
    client = pyVoIP.RTP.RTPClient(
        {0: pyVoIP.RTP.PayloadType.PCMU},
        "127.0.0.1",
        10002,
        "127.0.0.1",
        10004,
        pyVoIP.RTP.TransmitType.SENDRECV,
    )
    pmout = client.pmout

    # Turn 1 writes 320 bytes
    pmout.set_active_turn(1)
    assert pmout.write_for_turn(b"\x11" * 320, turn_id=1) is True
    assert pmout.queue_depth_bytes == 320

    # Turn 2 interrupts: clear_for_turn(1) flushes Turn 1, then active turn becomes 2
    cleared = pmout.clear_for_turn(expected_turn_id=1)
    assert cleared == 320
    assert pmout.queue_depth_bytes == 0
    pmout.set_active_turn(2)

    # Stale Turn 1 late packet must be rejected
    assert pmout.write_for_turn(b"\x22" * 160, turn_id=1) is False
    assert pmout.queue_depth_bytes == 0

    # Turn 2 writes valid 160-byte packet
    assert pmout.write_for_turn(b"\x33" * 160, turn_id=2) is True
    assert pmout.queue_depth_bytes == 160

    # Delayed Turn 1 cleanup must NEVER wipe Turn 2 packets
    assert pmout.clear_for_turn(expected_turn_id=1) == 0
    assert pmout.queue_depth_bytes == 160
    assert pmout.read(160) == b"\x33" * 160


def test_scenario1_customer_interrupts_opening_greeting_no_replay():
    sent_chunks = []
    cleared_calls = []

    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_barge_greeting",
        organization_id=1,
        audio_send_callback=lambda b: sent_chunks.append(b),
        audio_clear_callback=lambda: cleared_calls.append(True),
    )
    sess.booking_session.greeting_sent = False
    sess._turn_counter = 1
    sess._active_turn_id = 1
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 3.0

    # Customer speaks during opening greeting: Turn 2 preempts Turn 1 (greeting) cleanly
    async def _run():
        await sess._begin_turn_preemption("I need pricing details", {"utt_id": "utt_102"}, reason="new_customer_turn")
        # Stale Turn 1 (greeting) arriving late at _speak_locked must be dropped cleanly
        await sess._speak_locked("Good morning welcome greeting!", "greeting", {"turn_id": 1, "is_greeting": True})

    with patch.object(sess, "_emit_status", new=AsyncMock()), \
         patch("src.services.tts_service.tts_service.synthesize_speech_async", new=AsyncMock(return_value=b"RIFF" + b"\x00" * 200)):
        _drive_coro(_run())

    assert len(cleared_calls) >= 1
    assert 1 in sess._interrupted_turn_ids
    assert sess._active_turn_id == 2
    assert sess.ended is False
    # Greeting audio for Turn 1 was rejected as stale (never enqueued to audio_send_callback)
    assert sent_chunks == []


def test_scenario2_and_6_partial_barge_in_stops_playback_and_rejects_stale_tts():
    sent_chunks = []
    cleared_calls = []

    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_barge_mid_sentence",
        organization_id=1,
        audio_send_callback=lambda b: sent_chunks.append(b),
        audio_clear_callback=lambda: cleared_calls.append(True),
    )
    sess.session_history = [{"role": "model", "text": "Hello! Welcome to CallZenza."}]
    sess.booking_session.greeting_sent = True
    sess._turn_counter = 2
    sess._active_turn_id = 2
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 4.0

    async def _run():
        # Genuine 3-word partial interruption while AI is mid-sentence -> stops playback immediately
        await sess._on_deepgram_partial("utt_200", "Wait tell me pricing", 0.5, "en")
        assert sess._ai_speaking is False
        assert sess._barge_in_event.is_set() is True
        assert 2 in sess._interrupted_turn_ids
        assert len(cleared_calls) == 1

        # Late TTS audio from interrupted Turn 2 must be rejected cleanly
        await sess._speak("Remaining stale sentence from turn 2.", "general_question", {"turn_id": 2})

    with patch.object(sess, "_emit_status", new=AsyncMock()), \
         patch.object(sess, "_emit_transcript_typed", new=AsyncMock()), \
         patch("src.services.tts_service.tts_service.synthesize_speech_async", new=AsyncMock()) as mock_tts:
        _drive_coro(_run())
        assert not mock_tts.called

    assert sent_chunks == []


def test_scenario3_repeated_hello_varies_without_replaying_greeting():
    history = [
        {"role": "model", "text": "Good morning! Thank you for calling Aminoid AI. How may I assist you today?"}
    ]
    session_state = {"greeting_sent": True, "state": "IDLE"}

    r1 = ai_service._fast_rule_response(
        "Hello?", intent="greeting", organization_id=1, is_ongoing=True,
        booking_session=session_state, session_history=history,
    )
    r2 = ai_service._fast_rule_response(
        "Hello?", intent="greeting", organization_id=1, is_ongoing=True,
        booking_session=session_state, session_history=history,
    )
    r3 = ai_service._fast_rule_response(
        "Hello?", intent="greeting", organization_id=1, is_ongoing=True,
        booking_session=session_state, session_history=history,
    )
    for r in (r1, r2, r3):
        assert r is not None
        assert "thank you for calling" not in r.lower()
    assert r1 != r2
    assert r2 != r3


def test_scenario4_and_5_tamil_continuity_and_anti_repetition_rule():
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_tamil_barge_continuity",
        organization_id=1,
    )
    sess.booking_session.greeting_sent = True

    async def _run():
        # Customer switches from English to Tamil -> Turn 2
        with patch.object(sess, "_speak", new=AsyncMock()) as mock_speak, \
             patch.object(sess, "_emit_transcript_typed", new=AsyncMock()), \
             patch.object(sess, "_emit_status", new=AsyncMock()), \
             patch.object(sess.deepgram_session, "switch_language", new=AsyncMock()):
            await sess._on_deepgram_final("utt_ta_1", "தமிழ்ல பேசுங்க", {"confidence": 0.95, "audio_duration_s": 0.8})
            assert sess.preferred_response_language == "ta"
            assert sess.current_lang == "ta"
            assert mock_speak.called

            # Unclear / noisy Tamil STT fragment afterwards must NOT reset language back to English
            await sess._on_deepgram_final("utt_ta_noise", "ஹலோ சார்", {"confidence": 0.45, "audio_duration_s": 0.3})
            assert sess.preferred_response_language == "ta"
            assert sess.current_lang == "ta"

    with patch("asyncio.create_task", side_effect=lambda c: c.close() if hasattr(c, "close") else MagicMock()):
        _drive_coro(_run())

    # Verify generate_response_stream injects anti-repetition rule when prior turn already asked service question
    captured_prompts = []

    class DummyStreamChunk:
        def __init__(self, text):
            self.text = text

    def fake_stream(*args, **kwargs):
        captured_prompts.append(kwargs.get("contents"))
        return [DummyStreamChunk("கண்டிப்பா சார்! CRM மற்றும் ERP details சொல்றேன்.")]

    history = [
        {"role": "model", "text": "எந்த service பத்தி தெரிஞ்சுக்க விரும்புறீங்க?"},
    ]
    mock_gemini = MagicMock()
    mock_gemini.models.generate_content_stream.side_effect = fake_stream
    with patch.object(ai_service, "_get_provider", return_value="gemini"), \
         patch.object(ai_service, "sync_clients_from_env"), \
         patch.object(ai_service, "gemini_client", mock_gemini):
        tokens = list(
            ai_service.generate_response_stream(
                "உங்க product pricing சொல்லுங்க",
                session_history=history,
                conversation_language="ta",
                organization_id=1,
            )
        )
    assert any("CRM" in t for t in tokens)
    assert captured_prompts
    prompt_text = "\n".join(
        getattr(part, "text", "") or ""
        for content in captured_prompts[0]
        for part in (getattr(content, "parts", None) or [])
    ) if isinstance(captured_prompts[0], list) else str(captured_prompts[0])
    assert "ANTI-REPETITION RULE" in prompt_text
    assert "எந்த service பத்தி தெரிஞ்சுக்க விரும்புறீங்க?" in prompt_text


def test_scenario7_echo_noise_and_silence_do_not_trigger_false_barge_in():
    cleared = []
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_echo_noise_guard",
        organization_id=1,
        audio_clear_callback=lambda: cleared.append(True),
    )
    sess.session_history = [{"role": "model", "text": "We provide custom ERP and CRM software solutions."}]
    sess._recent_ai_texts.append("We provide custom ERP and CRM software solutions.")
    sess._turn_counter = 2
    sess._active_turn_id = 2
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 3.0

    async def _run():
        # 1. Speaker echo phrase must be filtered cleanly
        await sess._on_deepgram_partial("utt_echo", "custom ERP and CRM software", 0.6, "en")
        assert sess._ai_speaking is True
        assert cleared == []

        # 2. Background filler noise ("uh um") during playback must not interrupt AI playback
        await sess._on_deepgram_partial("utt_noise", "uh um", 0.6, "en")
        assert sess._ai_speaking is True
        assert cleared == []

        # 3. Incomplete fragment final must be discarded cleanly without changing state
        await sess._on_deepgram_final("utt_frag", "um...", {"confidence": 0.8, "audio_duration_s": 0.2})
        assert sess._active_turn_id == 2
        assert sess.ended is False

    with patch.object(sess, "_emit_transcript_typed", new=AsyncMock()):
        _drive_coro(_run())


def test_cancelled_turn_does_not_speak_fallback_or_end_call():
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_cancel_recovery",
        organization_id=1,
    )
    sess._turn_counter = 1
    sess._active_turn_id = 1
    sess._interrupted_turn_ids.add(1)  # Mark Turn 1 superseded before execution finishes

    async def _run():
        with patch.object(sess, "_speak", new=AsyncMock()) as mock_speak:
            await sess._run_ai_pipeline_locked("Tell me about pricing", {"utt_id": "utt_old", "turn_id": 1})
            assert not mock_speak.called

    _drive_coro(_run())
    assert sess.ended is False
