import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.ai_service import ai_service
from src.services.murf_tts import murf_tts
from src.services.rag_service import rag_service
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


def test_01_02_script_switching_real_estate_to_hotel_dynamic_configuration():
    doc_real_estate = SimpleNamespace(
        id=101,
        organization_id=10,
        title="Horizon_Realty_Script.pdf",
        content="Welcome to Horizon Realty. We offer luxury apartments, 3 BHK villas, plots, and weekend site visits.",
        updated_at="2026-12-09T10:00:00",
    )
    doc_hotel = SimpleNamespace(
        id=102,
        organization_id=10,
        title="Grand_Meridian_Hotel_Script.pdf",
        content="Welcome to Grand Meridian Hotel. Check-in is 2 PM, check-out 11 AM. We offer deluxe rooms, suites, and banquet reservations.",
        updated_at="2026-12-09T11:00:00",
    )

    def _run_meta(doc_obj):
        fake_db = MagicMock()
        fake_db.query.return_value.filter.return_value.first.side_effect = [
            SimpleNamespace(id=10, name="Test Org"),
            doc_obj,
        ]
        with patch("src.config.database.SessionLocal", return_value=fake_db), \
             patch.object(rag_service, "_resolve_active_document_id", return_value=str(doc_obj.id)), \
             patch.object(rag_service, "_get_document_version", return_value=str(doc_obj.updated_at)):
            return rag_service.get_active_script_metadata(organization_id=10, document_id=str(doc_obj.id), scope="inbound")

    meta_a = _run_meta(doc_real_estate)
    assert meta_a["business_type"] == "REAL_ESTATE"
    assert meta_a["booking_type"] == "PROPERTY_VISIT"
    assert "Horizon Realty" in meta_a["script_instructions"]

    meta_b = _run_meta(doc_hotel)
    assert meta_b["business_type"] == "HOTEL"
    assert meta_b["booking_type"] == "RESERVATION"
    assert "Grand Meridian Hotel" in meta_b["script_instructions"]
    assert "Horizon Realty" not in meta_b["script_instructions"]


def test_03_system_instruction_injects_active_script_configuration_without_hardcoding():
    prompt = ai_service._get_system_instruction(
        organization_name="Grand Meridian Hotel",
        is_ongoing=True,
        is_rag_active=True,
        business_type="HOTEL",
        booking_type="RESERVATION",
        script_instructions="Always mention complimentary breakfast and 2 PM check-in for deluxe rooms.",
    )
    assert "ACTIVE SCRIPT CONFIGURATION" in prompt
    assert "complimentary breakfast" in prompt
    assert "Grand Meridian Hotel" in prompt


def test_04_multi_tenant_isolation_and_structured_engine_logs(caplog):
    from collections import deque

    class _SyncQueue:
        def __init__(self, *a, **kw):
            self._q = deque()
        def put_nowait(self, item):
            self._q.append(item)
        async def get(self):
            while not self._q:
                pass
            return self._q.popleft()

    fake_loop = SimpleNamespace(
        is_closed=lambda: False,
        is_running=lambda: True,
        call_soon_threadsafe=lambda fn, *a: fn(*a),
    )
    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)
    async def _fake_wait_for(aw, timeout=None):
        return await aw
    async def _fake_gather(*aws, **kw):
        return [await a for a in aws]

    with patch("src.services.sip_call_handler.DeepgramStreamingSession"), \
         patch("src.services.rag_service.rag_service") as mock_rag_init:
        mock_rag_init.get_active_script_metadata.side_effect = [
            {
                "active_script_id": "201",
                "active_script_name": "Apex_Auto.pdf",
                "script_version": "1",
                "business_name": "Apex Motors",
                "business_type": "AUTOMOBILE",
                "booking_type": "TEST_DRIVE_OR_SERVICE",
                "script_instructions": "Offer EV test drives and scheduled vehicle servicing.",
            },
            {
                "active_script_id": "202",
                "active_script_name": "Luxe_Salon.pdf",
                "script_version": "2",
                "business_name": "Luxe Salon",
                "business_type": "SALON",
                "booking_type": "SALON_APPOINTMENT",
                "script_instructions": "Offer haircut, facial, and stylist appointments.",
            },
        ]
        mock_rag_init._resolve_active_document_id.side_effect = ["201", "202"]
        sess_auto = SipCallSession(call_sid="call_org1", organization_id=101, active_script_id="201")
        sess_salon = SipCallSession(call_sid="call_org2", organization_id=202, active_script_id="202")

    assert sess_auto.business_type == "AUTOMOBILE"
    assert sess_salon.business_type == "SALON"
    assert "EV test drives" in sess_auto.script_instructions
    assert "haircut" in sess_salon.script_instructions

    spoken = []
    sess_auto._speak = AsyncMock(side_effect=lambda txt, *a, **kw: spoken.append(txt))

    with patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.asyncio.Queue", side_effect=_SyncQueue), \
         patch("src.services.sip_call_handler.asyncio.gather", side_effect=_fake_gather), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=_fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.retrieve_context.return_value = "Apex Motors offers EV test drives daily."
        mock_rag.get_organization_name.return_value = "Apex Motors"
        mock_rag._resolve_active_document_id.return_value = "201"
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent="service_information", confidence=0.95)
        mock_nlp.detect_intent_async = AsyncMock(return_value=SimpleNamespace(intent="service_information", confidence=0.95))
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai._fast_rule_response.return_value = None
        mock_ai.generate_response_stream.side_effect = lambda **kw: iter(["We offer EV test drives daily at Apex Motors."])
        with caplog.at_level(logging.INFO):
            _drive_coro(sess_auto._run_ai_pipeline_locked("What services do you offer?", {"utt_id": "utt_auto_1"}))

    assert len(spoken) == 1
    for tag in (
        "[INTENT_NORMALIZED]",
        "[CONVERSATION_CONTEXT_BUILT]",
        "[KB_QUERY_BUILT]",
        "[KB_RELEVANCE_RESULTS]",
        "[FINAL_LLM_PROMPT_VALIDATED]",
        "[RESPONSE_GENERATED]",
        "[RESPONSE_GROUNDED]",
        "[TURN_COMPLETED]",
    ):
        assert tag in caplog.text


def test_05_murf_gen3_en_in_isha_preserved():
    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
