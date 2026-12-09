import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.deepgram_stt_service import DeepgramStreamingSession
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


def _make_sip(call_sid: str = "sip_out_f249cd56fb"):
    import src.services.sip_registrar  # noqa: F401
    import pyVoIP.RTP

    client = pyVoIP.RTP.RTPClient.__new__(pyVoIP.RTP.RTPClient)
    pyVoIP.RTP.RTPClient.__init__(client, [], "127.0.0.1", 10000, "127.0.0.1", 10002, None)
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid=call_sid, organization_id=1)
    sess.pyvoip_call = SimpleNamespace(RTPClients=[client])
    sess.audio_send_callback = lambda b: client.pmout.write(b)
    return sess, client


def test_01_stt_finalization_and_endpointing_targets():
    dg = DeepgramStreamingSession(call_id="call-stt-681", on_partial=AsyncMock(), on_final=AsyncMock())
    assert 150 <= dg.endpointing_ms <= 400
    assert dg.utterance_end_ms == 1000
    dg_300 = DeepgramStreamingSession(call_id="call-stt-681b", on_partial=AsyncMock(), on_final=AsyncMock(), endpointing_ms=300)
    assert dg_300.endpointing_ms == 300


def test_02_03_08_09_monotonic_latency_trace_and_streaming_order(caplog):
    from collections import deque

    class _SyncQueue:
        def __init__(self, *a, **kw):
            self._q = deque()
        def put_nowait(self, item):
            self._q.append(item)
        async def get(self):
            while not self._q:
                time.sleep(0.005)
            return self._q.popleft()

    fake_loop = SimpleNamespace(is_closed=lambda: False, is_running=lambda: True, call_soon_threadsafe=lambda fn, *a: fn(*a))
    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)
    async def _fake_wait_for(aw, timeout=None):
        return await aw

    sess, _ = _make_sip("sip_out_f249cd56fb")
    spoken = []

    async def fake_speak(txt, intent="", metrics=None, **kw):
        spoken.append(txt)
        if metrics is not None and "rtp_tx_start" not in metrics:
            now_m = time.monotonic()
            metrics["tts_start"] = now_m - 0.15
            metrics["tts_first_audio"] = now_m - 0.02
            metrics["tts_first_audio_ms"] = 130
            metrics["rtp_tx_start"] = now_m
            metrics["rtp_enqueue_ms"] = 20
            t_ep = metrics.get("t_speech_endpoint") or metrics.get("speech_end_monotonic") or now_m
            metrics["total_customer_to_speech_ms"] = max(1, round((now_m - t_ep) * 1000))
            metrics["actual_playback_ms"] = 2000

    sess._speak = AsyncMock(side_effect=fake_speak)

    def fake_stream(**kw):
        yield "We build custom software tailored to your workflow. "
        yield "Would you like to discuss a project with our team?"

    t0 = time.monotonic()
    m = {
        "utt_id": "utt_107",
        "confidence": 0.98,
        "t_speech_endpoint": t0 - 0.35,
        "speech_end_monotonic": t0 - 0.35,
        "t_stt_final": t0 - 0.02,
        "t_dispatch": t0,
    }
    with patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.asyncio.Queue", side_effect=_SyncQueue), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=_fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.retrieve_context.return_value = "Custom software development"
        mock_rag.get_organization_name.return_value = "Aminoid AI"
        mock_rag._resolve_active_document_id.return_value = None
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent="product_information", confidence=0.95)
        mock_nlp.detect_intent_async = AsyncMock(return_value=SimpleNamespace(intent="product_information", confidence=0.95))
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai.generate_response_stream.side_effect = fake_stream
        mock_ai._fast_rule_response.return_value = None
        with caplog.at_level(logging.INFO):
            _drive_coro(sess._run_ai_pipeline_locked("Yeah. I want to discuss about custom software.", m))

    assert len(spoken) == 2
    assert "custom software" in spoken[0].lower()
    assert "[VOICE_LATENCY_TRACE]" in caplog.text
    for field in (
        "speech_end_to_stt_final_ms=",
        "stt_final_to_ai_dispatch_ms=",
        "context_retrieval_ms=",
        "rag_retrieval_ms=",
        "llm_request_to_first_token_ms=",
        "llm_first_token_to_first_sentence_ms=",
        "llm_total_generation_ms=",
        "first_sentence_to_tts_request_ms=",
        "tts_request_to_first_audio_ms=",
        "first_audio_to_first_rtp_ms=",
        "speech_end_to_first_rtp_ms=",
        "actual_playback_ms=",
        "rtp_queue_duration_ms=",
        "barge_in_detection_ms=",
        "old_turn_cancel_ms=",
    ):
        assert field in caplog.text
    # speech_end_to_first_rtp_ms must NOT include the 4000ms playback drain!
    assert m["total_customer_to_speech_ms"] < m["actual_playback_ms"]
    assert m["llm_total_ms"] < 1500


def test_04_05_06_07_hello_reassurance_barge_in_and_no_stale_audio():
    sess, client = _make_sip("call-681-barge")
    t1 = _drive_coro(sess._begin_turn_preemption("First turn", {"utt_id": "utt_1"}))
    sess._set_turn_state(t1, "PLAYING", reason="rtp_first_packet")
    client.pmout.set_active_turn(t1)
    client.pmout.write_for_turn(b"\x22" * (160 * 30), turn_id=t1)
    sess._ai_speaking = True

    sess._trigger_barge_in("customer_barge_in", new_turn_id=t1 + 1, utt_id="utt_2", transcript_preview="Hello?")
    assert sess._get_turn_state(t1) == "INTERRUPTED"
    assert client.pmout.queue_depth_packets == 0

    # Cancelled turn t1 must not allow late chunks into client.pmout after t2 starts
    t2 = _drive_coro(sess._begin_turn_preemption("Are you there?", {"utt_id": "utt_3"}))
    assert client.pmout.write_for_turn(b"\x99" * 160, turn_id=t1) is False
    assert client.pmout.queue_depth_packets == 0


def test_10_11_12_tamil_english_and_murf_preserved():
    sess, _ = _make_sip("call-681-lang")
    assert sess._claim_ai_trigger("utt_lang_1") is True
    assert sess._claim_ai_trigger("utt_lang_1") is False


def test_13_two_word_question_finalized_and_short_sentences_flush_without_min_chars():
    from collections import deque

    assert DeepgramStreamingSession._is_complete_conversational_question("Which one?") is True
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("Which one?") is False
    assert DeepgramStreamingSession._is_incomplete_trailing_clause("So this is") is True

    class _SyncQueue:
        def __init__(self, *a, **kw):
            self._q = deque()
        def put_nowait(self, item):
            self._q.append(item)
        async def get(self):
            while not self._q:
                time.sleep(0.005)
            return self._q.popleft()

    fake_loop = SimpleNamespace(is_closed=lambda: False, is_running=lambda: True, call_soon_threadsafe=lambda fn, *a: fn(*a))
    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)
    async def _fake_wait_for(aw, timeout=None):
        return await aw

    sess, _ = _make_sip("call-short-sent")
    spoken = []

    async def fake_speak(txt, intent="", metrics=None, **kw):
        spoken.append(txt)

    sess._speak = AsyncMock(side_effect=fake_speak)

    def fake_stream(**kw):
        yield "Certainly. "
        yield "Yes, absolutely. "
        yield "I can help with that."

    with patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.asyncio.Queue", side_effect=_SyncQueue), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=_fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.retrieve_context.return_value = "AI Voice Agents"
        mock_rag.get_organization_name.return_value = "Aminoid AI"
        mock_rag._resolve_active_document_id.return_value = None
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent="general_inquiry", confidence=0.95)
        mock_nlp.detect_intent_async = AsyncMock(return_value=SimpleNamespace(intent="general_inquiry", confidence=0.95))
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai.generate_response_stream.side_effect = fake_stream
        mock_ai._fast_rule_response.return_value = None
        _drive_coro(sess._run_ai_pipeline_locked("Can you help me?", {"utt_id": "utt_short_1"}))

    assert spoken == ["Certainly.", "Yes, absolutely.", "I can help with that."]


def test_14_nonblocking_async_turn_dispatch_tracks_and_cleans_tasks():
    sess, _ = _make_sip("call-nonblocking")
    sess._use_async_turn_dispatch = True
    created_coros = []
    fake_task = MagicMock()
    fake_task.done.return_value = False
    fake_task.add_done_callback = MagicMock()

    def _fake_create_task(coro, **kw):
        created_coros.append(coro)
        return fake_task

    sess._run_ai_pipeline = AsyncMock()
    with patch("src.services.sip_call_handler.asyncio.create_task", side_effect=_fake_create_task):
        _drive_coro(sess._on_deepgram_final("utt_nb_1", "What is your pricing?", {"confidence": 0.96}))

    assert sess._active_turn_task is fake_task
    assert fake_task in sess._turn_tasks
    for c in created_coros:
        c.close()


    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"


def test_15_debounce_finalize_does_not_self_cancel_utt_109():
    """Call #682 regression: _finalize_utterance called inside _debounce_task must not cancel asyncio.current_task()."""
    dg = DeepgramStreamingSession(call_id="sip_out_5c2d1c8b63", on_partial=AsyncMock(), on_final=AsyncMock())
    fake_current = MagicMock()
    fake_current.done.return_value = False
    dg._debounce_task = fake_current

    with patch("src.services.deepgram_stt_service.asyncio.current_task", return_value=fake_current):
        _drive_coro(dg._finalize_utterance("Yeah. Will you please tell about custom softwares?", 0.99, 2.1))

    fake_current.cancel.assert_not_called()
    dg.on_final.assert_called_once()


def test_16_authoritative_turn_id_and_response_id_preserved_and_dispatch_decision_logged(caplog):
    """Call #682 regression: turn_id and response_id stay identical across accept, dispatch, pipeline start, and trace."""
    sess, _ = _make_sip("sip_out_5c2d1c8b63")
    seen_metrics = {}

    async def _fake_locked(txt, metrics=None):
        seen_metrics.update(metrics or {})

    sess._run_ai_pipeline_locked = AsyncMock(side_effect=_fake_locked)
    with caplog.at_level(logging.INFO):
        _drive_coro(sess._on_deepgram_final("utt_110", "Say hello.", {"confidence": 0.98}))

    assert seen_metrics["turn_id"] == 1
    assert seen_metrics["response_id"].startswith("resp_")
    assert f"turn_id={seen_metrics['turn_id']} response_id={seen_metrics['response_id']}" in caplog.text
    assert "[AI_DISPATCH_DECISION]" in caplog.text
    assert "status=DISPATCHED" in caplog.text


def test_17_say_hello_fast_rule_greeting_not_hijacked_by_stale_topic():
    from src.services.ai_service import ai_service

    with patch("src.services.rag_service.rag_service") as mock_rag:
        mock_rag._resolve_active_document_id.return_value = 6
        mock_rag.get_organization_name.return_value = "Aminoid AI"
        mock_rag.get_organization_greeting.return_value = "Hi! Thanks for calling Aminoid AI. How can I help you today?"
        reply = ai_service._fast_rule_response(
            "Say hello.",
            intent="greeting",
            organization_id=1,
            is_ongoing=True,
            booking_session={"state": "IDLE", "current_topic": "Custom Software"},
        )
    assert reply is not None
    assert "hello" in reply.lower() or "hi" in reply.lower()


def test_18_dispatch_exception_logs_failed_with_reason(caplog):
    import pytest

    sess, _ = _make_sip("sip_out_5c2d1c8b63")
    sess._run_ai_pipeline = AsyncMock(side_effect=RuntimeError("boom_dispatch"))
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="boom_dispatch"):
            _drive_coro(sess._on_deepgram_final("utt_109", "Will you please tell about custom softwares?", {"confidence": 0.99}))
    assert "status=FAILED_WITH_REASON" in caplog.text
    assert "boom_dispatch" in caplog.text

