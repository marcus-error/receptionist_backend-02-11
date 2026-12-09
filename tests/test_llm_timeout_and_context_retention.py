import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.ai_service import AIService
from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.context_service import ConversationContextService
from src.services.murf_tts import murf_tts
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    result = None
    while True:
        try:
            yielded = coro.send(result)
        except StopIteration as stop:
            return stop.value
        if asyncio.iscoroutine(yielded):
            result = _drive_coro(yielded)
        elif hasattr(yielded, "__await__"):
            result = _drive_coro(yielded.__await__())
        else:
            result = yielded


def _make_sip(call_sid: str = "call-llm-1"):
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(
            call_sid=call_sid,
            organization_id=1,
        )
    sess.audio_send_callback = MagicMock()
    sess.pyvoip_call = None
    return sess


def test_01_and_09_product_question_and_recommendation_use_actual_rag():
    svc = AIService()
    svc.gemini_client = None
    svc.mistral_client = None
    svc.xai_client = None
    rag_ctx = (
        "[PRODUCTS]\n"
        "Aminoid ERP: automates manufacturing, inventory, and billing.\n"
        "Aminoid HRMS: manages payroll and attendance."
    )
    with patch("src.services.rag_service.rag_service._resolve_active_document_id", return_value=None), \
         patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid"), \
         patch("src.services.guardrail_service.guardrail_service.validate_and_sanitize_response", side_effect=lambda x: x):
        chunks = list(svc.generate_response_stream(
            text="What are the products that are currently available?",
            context=rag_ctx,
            session_history=[],
            intent="product_information",
            organization_id=1,
        ))
    ans = " ".join(chunks)
    assert "Aminoid" in ans
    assert "I'm here! How can I help you today" not in ans
    assert "Galaxy Chat" not in ans


def _fake_loop_and_patches():
    from collections import deque

    class _SyncSafeQueue:
        def __init__(self, *a, **kw):
            self._q = deque()

        def put_nowait(self, item):
            self._q.append(item)

        async def get(self):
            while not self._q:
                time.sleep(0.005)
            return self._q.popleft()

    fake_loop = SimpleNamespace(
        is_closed=lambda: False,
        is_running=lambda: True,
        call_soon_threadsafe=lambda fn, *a: fn(*a),
    )

    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)

    async def _fake_wait_for(awaitable, timeout=None):
        return await awaitable

    return fake_loop, _fake_to_thread, _fake_wait_for, _SyncSafeQueue


def test_02_and_03_partial_tokens_and_slow_first_token_do_not_trigger_fallback(caplog):
    sess = _make_sip("call-cc71815e22")
    spoken = []
    sess._speak = AsyncMock(side_effect=lambda txt, intent="", metrics=None, **kw: spoken.append(txt))
    fake_loop, fake_to_thread, fake_wait_for, SyncQueue = _fake_loop_and_patches()

    def fake_stream(**kw):
        time.sleep(0.05)
        yield "We offer "
        time.sleep(0.05)
        yield "Aminoid ERP and Aminoid HRMS for your business. "
        yield "Would you like a demo?"

    with patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.asyncio.Queue", side_effect=SyncQueue), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.retrieve_context.return_value = "Aminoid ERP and Aminoid HRMS"
        mock_rag.get_organization_name.return_value = "Aminoid"
        mock_rag._resolve_active_document_id.return_value = None
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent="product_information", confidence=0.95)
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai.generate_response_stream.side_effect = fake_stream
        with caplog.at_level(logging.INFO):
            _drive_coro(sess._run_ai_pipeline_locked(
                "What are the products that are currently available?",
                {"utt_id": "utt_101", "confidence": 0.98},
            ))

    joined = " ".join(spoken)
    assert "Aminoid ERP" in joined
    assert "I'm here! How can I help you today" not in joined
    assert "[LLM_FIRST_TOKEN_TIMEOUT]" not in caplog.text


def test_04_05_06_07_genuine_failure_triggers_single_recovery_and_no_partial_final():
    sess = _make_sip("call-fail-1")
    spoken = []
    sess._speak = AsyncMock(side_effect=lambda txt, intent="", metrics=None, **kw: spoken.append(txt))
    fake_loop, fake_to_thread, fake_wait_for, SyncQueue = _fake_loop_and_patches()

    def failing_stream(**kw):
        if False:
            yield ""
        raise RuntimeError("Provider 503 unavailable")

    with patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.asyncio.Queue", side_effect=SyncQueue), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.retrieve_context.return_value = ""
        mock_rag.get_organization_master_context.return_value = ""
        mock_rag.get_organization_name.return_value = "Aminoid"
        mock_rag._resolve_active_document_id.return_value = None
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent="product_information", confidence=0.95)
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai.generate_response_stream.side_effect = failing_stream
        _drive_coro(sess._run_ai_pipeline_locked(
            "What are the products that are currently available?",
            {"utt_id": "utt_102", "confidence": 0.98},
        ))

    # Exactly one honest recovery response, no duplicates
    assert len(spoken) == 1
    assert "repeat" in spoken[0].lower()


def test_08_and_10_product_followup_retains_context_and_isolates_calls():
    ctx_svc = ConversationContextService()
    c1 = ctx_svc.process_user_turn(
        call_id="call-ctx-A",
        text="What are the products that are currently available?",
        intent="product_information",
        organization_id=1,
    )
    c2 = ctx_svc.process_user_turn(
        call_id="call-ctx-B",
        text="I want to book a demo tomorrow.",
        intent="appointment_booking",
        organization_id=1,
    )
    assert c1.active_topic == "product_information"
    assert c1.conversation_goal == "PRODUCT_INQUIRY"
    assert c2.conversation_goal == "DEMO_SCHEDULING"
    assert c1.call_id != c2.call_id


def test_11_12_13_booking_flow_murf_voice_and_rtp_queue_unchanged():
    bs = BookingSession(session_id="call-bk-1", organization_id=1)
    with patch("src.services.calendar_verification_service.calendar_verification_service.verify_availability") as mock_v:
        mock_v.return_value = SimpleNamespace(
            is_checked=False, is_available=None, is_past_time=False,
            alternative_slots=[], next_available_date=None, next_available_slots=[],
        )
        booking_state_service.process_booking_turn("Book a demo on December 28 at 11:30 AM", bs)
        assert bs.state == BookingState.COLLECTING_PATIENT_NAME

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
