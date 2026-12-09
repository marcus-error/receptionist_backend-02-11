import asyncio
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.ai_service import ai_service
from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.context_service import context_service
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


async def _sync_to_thread(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _dummy_loop():
    loop = MagicMock()
    loop.is_closed.return_value = False
    loop.is_running.return_value = True
    loop.call_soon_threadsafe.side_effect = lambda fn, *a, **k: fn(*a, **k)
    return loop


def test_scenario_1_products_then_followup_praveen(caplog):
    call_id = "test_sc1_products_praveen"
    context_service.clear_context(call_id)
    session = BookingSession(call_sid=call_id, session_id=f"sess_{call_id}", organization_id=1)
    session.greeting_sent = True

    with caplog.at_level(logging.INFO):
        ctx1 = context_service.process_user_turn(
            call_id=call_id,
            text="Tell me about your company products.",
            intent="product_information",
            organization_id=1,
            session=session,
        )
        ai_menu = "We offer AI Voice Agents, intelligent chat solutions, knowledge management platforms, and custom software development."
        context_service.process_ai_turn(
            call_id=call_id,
            response_text=ai_menu,
            session=session,
            turn_id=1,
            customer_transcript="Tell me about your company products.",
            intent="product_information",
        )
        ctx2 = context_service.retrieve_context(call_id=call_id, session_id=session.session_id, organization_id=1)
        context_service.process_user_turn(
            call_id=call_id,
            text="Do you have Praveen?",
            intent="general_question",
            organization_id=1,
            session=session,
        )
        fu = context_service.resolve_followup_context(call_id=call_id, text="Do you have Praveen?", session_id=session.session_id, organization_id=1)

    assert ctx1.conversation_goal == "PRODUCT_INQUIRY"
    assert "AI Voice Agent" in ctx2.entities["products"]
    assert "Praveen" in ctx2.entities["people"]
    assert fu["is_followup"] is True
    assert "[CONTEXT_RETRIEVED]" in caplog.text
    assert "[CONTEXT_UPDATED]" in caplog.text
    assert "[FOLLOWUP_DETECTED]" in caplog.text

    # Fast-rule must NOT hijack follow-up with generic "How may I assist you today?"
    fast = ai_service._fast_rule_response(
        "Do you have Praveen?",
        intent="general_question",
        is_ongoing=True,
        booking_session=session,
        session_history=ctx2.history,
    )
    assert fast is None


def test_scenario_2_and_3_voice_agents_features_and_pricing_followup():
    call_id = "test_sc2_voice_agents"
    context_service.clear_context(call_id)
    session = BookingSession(call_sid=call_id, session_id=f"sess_{call_id}", organization_id=1)
    session.greeting_sent = True

    context_service.process_user_turn(
        call_id=call_id,
        text="Tell me about AI Voice Agents.",
        intent="product_information",
        organization_id=1,
        session=session,
    )
    context_service.process_ai_turn(
        call_id=call_id,
        response_text="Our AI Voice Agents answer calls 24/7, handle bookings, and speak natural Tamil and English.",
        session=session,
        turn_id=1,
    )

    # Scenario 3: Short feature question
    context_service.process_user_turn(
        call_id=call_id,
        text="What features are available?",
        intent="general_question",
        organization_id=1,
        session=session,
    )
    fu_features = context_service.resolve_followup_context(call_id=call_id, text="What features are available?", session_id=session.session_id, organization_id=1)
    assert fu_features["is_followup"] is True
    assert fu_features["resolved_topic"] == "AI Voice Agent"
    assert "AI Voice Agent" in fu_features["expanded_rag_query"]

    # Scenario 2: Pricing follow-up
    context_service.process_user_turn(
        call_id=call_id,
        text="What is the pricing?",
        intent="general_question",
        organization_id=1,
        session=session,
    )
    fu_price = context_service.resolve_followup_context(call_id=call_id, text="What is the pricing?", session_id=session.session_id, organization_id=1)
    assert fu_price["is_followup"] is True
    assert fu_price["resolved_topic"] == "AI Voice Agent"
    assert fu_price["expanded_rag_query"] == "AI Voice Agent What is the pricing?"

    # Demo request transitions into demo scheduling with preserved topic
    ctx_demo = context_service.process_user_turn(
        call_id=call_id,
        text="Can I get a demo?",
        intent="demo_booking",
        organization_id=1,
        session=session,
    )
    assert ctx_demo.active_topic == "AI Voice Agent"
    assert ctx_demo.conversation_goal == "DEMO_SCHEDULING"
    assert ctx_demo.is_booking_in_progress is True


def test_scenario_4_barge_in_interruption_preserves_history_and_answers_new_question():
    sent_chunks = []
    cleared_calls = []
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_sc4_interrupt",
        organization_id=1,
        audio_send_callback=lambda b: sent_chunks.append(b),
        audio_clear_callback=lambda: cleared_calls.append(True),
    )
    context_service.clear_context(sess.call_sid)
    sess.booking_session.greeting_sent = True
    context_service.process_user_turn(sess.call_sid, "Tell me about AI Voice Agents", organization_id=1, session=sess.booking_session)
    context_service.process_ai_turn(sess.call_sid, "AI Voice Agents automate inbound and outbound phone calls.", session=sess.booking_session, turn_id=1)
    sess.session_history = list(context_service.get_context(sess.call_sid).history)

    sess._turn_counter = 1
    sess._active_turn_id = 1
    sess._ai_speaking = True
    sess._ai_speaking_until = time.monotonic() + 3.0

    with patch.object(sess, "_emit_transcript_typed", new=AsyncMock()), \
         patch.object(sess, "_emit_status", new=AsyncMock()), \
         patch.object(sess, "_run_ai_pipeline", new=AsyncMock()) as mock_pipe:
        _drive_coro(sess._on_deepgram_final("utt_int_2", "What is the pricing?", {"confidence": 0.96, "audio_duration_s": 1.0}))

    assert len(cleared_calls) >= 1
    assert 1 in sess._interrupted_turn_ids
    assert mock_pipe.called
    assert len(context_service.get_context(sess.call_sid).history) >= 2


def test_scenario_5_and_9_hello_reassurance_and_no_repeated_generic_greetings():
    call_id = "test_sc5_hello"
    context_service.clear_context(call_id)
    session = BookingSession(call_sid=call_id, session_id=f"sess_{call_id}", organization_id=1)
    session.greeting_sent = True

    context_service.process_user_turn(call_id, "Tell me about CRM Platform", organization_id=1, session=session)
    context_service.process_ai_turn(call_id, "Our CRM Platform manages leads, deals, and follow-ups.", session=session, turn_id=1)
    history = list(context_service.get_context(call_id).history)

    hello_resp = ai_service._fast_rule_response(
        "Hello?",
        intent="greeting",
        organization_id=1,
        is_ongoing=True,
        booking_session=session,
        session_history=history,
    )
    assert hello_resp is not None
    assert "CRM Platform" in hello_resp
    assert "How may I assist you today?" not in hello_resp

    yes_resp = ai_service._fast_rule_response(
        "Yes",
        intent="affirmation",
        organization_id=1,
        is_ongoing=True,
        booking_session=session,
        session_history=history,
    )
    assert yes_resp is not None
    assert "CRM Platform" in yes_resp
    assert "How may I assist you today?" not in yes_resp


def test_scenario_6_and_10_multi_utterance_details_not_reasked():
    call_id = "test_sc6_details"
    context_service.clear_context(call_id)
    sess = booking_state_service.get_session(
        session_id=f"sess_{call_id}",
        call_sid=call_id,
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
    )
    sess.greeting_sent = True
    sess.booking_consent = True
    sess.workflow_mode = "LEAD_COLLECTION"
    sess.state = BookingState.COLLECTING_PATIENT_NAME
    sess.last_asked_field = "patient_name"

    r1 = booking_state_service.process_lead_collection_turn("My name is Praveen Kumar", sess)
    assert sess.patient_name == "Praveen Kumar"
    assert "name" not in (r1 or "").lower() or "email" in (r1 or "").lower()

    r2 = booking_state_service.process_lead_collection_turn("praveen@gmail.com", sess)
    assert sess.email == "praveen@gmail.com"
    assert "email" not in (r2 or "").lower() or "phone" in (r2 or "").lower() or "number" in (r2 or "").lower()

    # Subsequent context sync never overwrites active collected fields or regresses workflow_state to IDLE
    ctx = context_service.process_user_turn(call_id, "Okay continue", organization_id=1, session=sess)
    assert ctx.workflow_state != "IDLE"
    assert sess.patient_name == "Praveen Kumar"
    assert sess.email == "praveen@gmail.com"


def test_scenario_7_stt_aggregation_and_deepgram_disconnect_recovery(caplog):
    final_events = []
    dg = DeepgramStreamingSession(
        call_id="test_sc7_dg",
        on_final=lambda u, t, m: final_events.append((u, t, m)),
        sample_rate=8000,
    )
    dg._running = True
    dg._connected = True

    with caplog.at_level(logging.INFO), \
         patch("src.services.deepgram_stt_service.asyncio.create_task", side_effect=lambda c: c.close() if hasattr(c, "close") else MagicMock()):
        # Multiple partials + mid-sentence final aggregate into ONE authoritative utterance
        _drive_coro(dg._handle_results_message({"channel": {"alternatives": [{"transcript": "Tell me about"}]}, "is_final": False, "speech_final": False, "duration": 0.4}))
        _drive_coro(dg._handle_results_message({"channel": {"alternatives": [{"transcript": "Tell me about AI Voice", "confidence": 0.92}]}, "is_final": True, "speech_final": False, "duration": 0.8}))
        _drive_coro(dg._handle_results_message({"channel": {"alternatives": [{"transcript": "Agents pricing please", "confidence": 0.95}]}, "is_final": True, "speech_final": True, "duration": 1.4}))
        # Trailing duplicate within 0.8s must be rejected
        _drive_coro(dg._handle_results_message({"channel": {"alternatives": [{"transcript": "Tell me about AI Voice Agents pricing please", "confidence": 0.95}]}, "is_final": True, "speech_final": True, "duration": 1.4}))

    assert len(final_events) == 1
    assert final_events[0][1] == "Tell me about AI Voice Agents pricing please"
    assert "[STT_TURN_AGGREGATION]" in caplog.text
    assert "accepted_status=ACCEPTED" in caplog.text
    assert "accepted_status=REJECTED" in caplog.text

    # Simulate disconnect (code 1006 / getaddrinfo failed) while active call conversation history exists
    context_service.clear_context("test_sc7_dg")
    context_service.process_user_turn("test_sc7_dg", "Tell me about AI Voice Agents", organization_id=1)
    context_service.process_ai_turn("test_sc7_dg", "AI Voice Agents automate phone calls.", turn_id=1)

    # Preserve recent audio frames in queue on brief disconnect when fallback isn't owning audio
    dg._fallback_active = False
    dg.feed_pcm16_audio(b"\x01\x00" * 160)
    dg._connected = False

    with caplog.at_level(logging.INFO), \
         patch.object(dg, "_connect_ws", new=AsyncMock(return_value=True)), \
         patch("src.services.deepgram_stt_service.asyncio.sleep", new=AsyncMock()), \
         patch("src.services.deepgram_stt_service.asyncio.create_task", side_effect=lambda c, **kwargs: c.close() if hasattr(c, "close") else MagicMock()):
        ok = _drive_coro(dg._reconnect())

    assert ok is True
    assert dg._audio_queue.qsize() == 1
    # Conversation history MUST survive Deepgram reconnect
    assert len(context_service.get_context("test_sc7_dg").history) == 2

    # If fallback STT processed an utterance while offline, note_external_final stops double-processing on reconnect
    dg.note_external_final("What is the pricing?")
    before_cnt = len(final_events)
    with patch("src.services.deepgram_stt_service.asyncio.create_task", side_effect=lambda c: c.close() if hasattr(c, "close") else MagicMock()):
        _drive_coro(dg._handle_results_message({"channel": {"alternatives": [{"transcript": "What is the pricing?"}]}, "is_final": True, "speech_final": True, "duration": 0.9}))
    assert len(final_events) == before_cnt


def test_scenario_8_and_11_multi_turn_persistence_and_call_isolation():
    call_a = "test_sc11_call_a"
    call_b = "test_sc11_call_b"
    context_service.clear_context(call_a)
    context_service.clear_context(call_b)

    sess_a = BookingSession(call_sid=call_a, session_id="shared_sid_name", organization_id=1)
    sess_b = BookingSession(call_sid=call_b, session_id="shared_sid_name", organization_id=2)

    turns = [
        ("Tell me about Galaxy Chat", "Galaxy Chat handles website and WhatsApp messaging."),
        ("What features are available?", "It includes live inbox, AI replies, and CRM sync."),
        ("What is the pricing?", "Galaxy Chat starts based on monthly agent seats."),
        ("Any integrations?", "Yes, it connects with CRM and webhooks."),
        ("Can you explain more?", "It supports instant routing to human agents."),
    ]
    for i, (u, a) in enumerate(turns, 1):
        context_service.process_user_turn(call_a, u, organization_id=1, session=sess_a)
        context_service.process_ai_turn(call_a, a, session=sess_a, turn_id=i, customer_transcript=u)

    ctx_a = context_service.retrieve_context(call_a, session_id="shared_sid_name", organization_id=1)
    ctx_b = context_service.retrieve_context(call_b, session_id="shared_sid_name", organization_id=2)

    assert len(ctx_a.history) == 10
    assert ctx_a.active_topic == "Galaxy Chat"
    assert ctx_b.history == []
    assert ctx_b.active_topic is None
    assert "Galaxy Chat" not in str(ctx_b.to_dict())


def test_scenario_12_and_pipeline_latency_breakdown_english_tamil_tanglish(caplog):
    sess = SipCallSession(
        caller_phone="+919876543210",
        call_sid="test_sc12_multilingual_e2e",
        organization_id=1,
        audio_send_callback=lambda b: None,
        audio_clear_callback=lambda: None,
    )
    context_service.clear_context(sess.call_sid)
    sess.booking_session.greeting_sent = True

    def fake_stream(**kwargs):
        lang = kwargs.get("conversation_language", "en")
        conv_state = kwargs.get("conversation_state") or {}
        if lang == "ta":
            assert conv_state.get("active_topic") == "AI Voice Agent"
            yield "AI Voice Agent pricing உங்க monthly call volume பொறுத்து மாறும்."
        else:
            yield "AI Voice Agents answer customer calls automatically."

    class DummyThread:
        def __init__(self, target=None, kwargs=None, daemon=None):
            self._target = target
            self._kwargs = kwargs or {}
        def start(self):
            self._target(**self._kwargs)

    async def _fake_wait_for(coro, timeout=None):
        return await coro

    async def _fake_gather(*coros, return_exceptions=False):
        out = []
        for c in coros:
            out.append(await c)
        return out

    with caplog.at_level(logging.INFO), \
         patch("asyncio.get_running_loop", return_value=_dummy_loop()), \
         patch("asyncio.wait_for", side_effect=_fake_wait_for), \
         patch("asyncio.gather", side_effect=_fake_gather), \
         patch("asyncio.to_thread", side_effect=_sync_to_thread), \
         patch("asyncio.create_task", side_effect=lambda c, **kwargs: c.close() if hasattr(c, "close") else MagicMock()), \
         patch.object(sess._barge_in_event, "wait", side_effect=asyncio.TimeoutError), \
         patch("threading.Thread", side_effect=DummyThread), \
         patch("src.services.rag_service.rag_service._resolve_active_document_id", return_value="doc_1"), \
         patch("src.services.rag_service.rag_service.retrieve_context", return_value="AI Voice Agent pricing is $49/month."), \
         patch("src.services.ai_service.ai_service.generate_response_stream", side_effect=fake_stream), \
         patch("src.services.tts_service.tts_service.synthesize_speech_async", new=AsyncMock(return_value=b"RIFF" + b"\x00" * 320)), \
         patch("src.services.sip_call_handler.convert_tts_to_pcmu_and_pcm16", return_value=(b"\xff" * 1600, b"\x00" * 3200)), \
         patch.object(sess, "_emit_status", new=AsyncMock()), \
         patch.object(sess, "_emit_transcript_typed", new=AsyncMock()):
        # Turn 1 (English): AI Voice Agents
        _drive_coro(sess._on_deepgram_final("utt_101", "Tell me about AI Voice Agents.", {"confidence": 0.95, "stt_latency_ms": 120}))
        # Switch to Tamil and ask Tanglish/Tamil follow-up about pricing
        sess.preferred_response_language = "ta"
        sess.current_lang = "ta"
        sess.booking_session.conversation_language = "ta"
        _drive_coro(sess._on_deepgram_final("utt_102", "Pricing எவ்வளவு?", {"confidence": 0.94, "stt_latency_ms": 135}))

    assert "[CONTEXT_RETRIEVED]" in caplog.text
    assert "[FOLLOWUP_DETECTED]" in caplog.text
    assert "[CONTEXT_UPDATED]" in caplog.text
    assert "[RESPONSE_LATENCY_BREAKDOWN]" in caplog.text
    ctx_final = context_service.get_context(sess.call_sid, session_id=sess.session_id, organization_id=1)
    assert ctx_final.active_topic == "AI Voice Agent"
    assert ctx_final.preferred_language == "ta"
    assert len(ctx_final.history) == 4
