import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.murf_tts import murf_tts
from src.services.nlp_service import (
    INTENT_APPOINTMENT_BOOKING,
    INTENT_DOCTOR_BY_DEPARTMENT,
    INTENT_DOCTOR_INFORMATION,
    INTENT_DOCTOR_LIST,
    INTENT_HOSPITAL_BRANCH_INFORMATION,
    INTENT_STAFF_AVAILABILITY,
    nlp_service,
)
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


def test_01_02_03_hospital_and_branch_intents_never_route_to_doctor_information():
    r_kenneth = nlp_service.detect_intent("Tell me about Kenneth Hospital.")
    assert r_kenneth.intent == INTENT_HOSPITAL_BRANCH_INFORMATION
    assert r_kenneth.intent != INTENT_DOCTOR_INFORMATION

    r_branches = nlp_service.detect_intent("What branches do you have?")
    assert r_branches.intent == INTENT_HOSPITAL_BRANCH_INFORMATION


def test_04_05_06_07_doctor_list_department_availability_and_booking_intents():
    r_list = nlp_service.detect_intent("What doctors are available?")
    assert r_list.intent == INTENT_DOCTOR_LIST

    r_dept = nlp_service.detect_intent("What doctors are available in General Medicine?")
    assert r_dept.intent == INTENT_DOCTOR_BY_DEPARTMENT

    r_avail = nlp_service.detect_intent("Is Dr. Kumar available tomorrow?")
    assert r_avail.intent == INTENT_STAFF_AVAILABILITY

    r_book = nlp_service.detect_intent("I want to book an appointment.")
    assert r_book.intent == INTENT_APPOINTMENT_BOOKING


def test_08_florence_hospital_not_searched_as_doctor_name_in_sip_handler():
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid="sip_out_2f6bd82532", organization_id=1)
    sess.business_type = "HOSPITAL"
    sess.booking_type = "HOSPITAL_APPOINTMENT"
    spoken = []

    async def _fake_speak(txt, intent="", metrics=None, **kw):
        spoken.append(txt)

    sess._speak = AsyncMock(side_effect=_fake_speak)

    fake_db = MagicMock()
    fake_db.__enter__.return_value = fake_db
    fake_db.__exit__.return_value = False

    fake_loop = SimpleNamespace(
        is_closed=lambda: False,
        is_running=lambda: True,
        call_soon_threadsafe=lambda fn, *a: fn(*a),
        run_in_executor=AsyncMock(return_value=SimpleNamespace(intent=INTENT_DOCTOR_LIST, confidence=0.96)),
    )
    async def _fake_to_thread(fn, *a, **kw):
        return fn(*a, **kw)
    async def _fake_wait_for(aw, timeout=None):
        return await aw

    async def _fake_gather(*aws, **kw):
        res = []
        for a in aws:
            res.append(await a)
        return res

    with patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.config.database.SessionLocal", return_value=fake_db), \
         patch("src.services.staff_service.StaffService") as mock_staff_cls, \
         patch("src.services.sip_call_handler.asyncio.gather", side_effect=_fake_gather), \
         patch("src.services.sip_call_handler.asyncio.get_running_loop", return_value=fake_loop), \
         patch("src.services.sip_call_handler.asyncio.to_thread", side_effect=_fake_to_thread), \
         patch("src.services.sip_call_handler.asyncio.wait_for", side_effect=_fake_wait_for), \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.get_organization_name.return_value = "Sarans Hospitals"
        mock_rag._resolve_active_document_id.return_value = "1"
        mock_rag.retrieve_context.return_value = ""
        mock_rag.get_organization_master_context.return_value = ""
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent=INTENT_DOCTOR_LIST, confidence=0.96)
        mock_nlp.detect_intent_async = AsyncMock(return_value=SimpleNamespace(intent=INTENT_DOCTOR_LIST, confidence=0.96))
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")

        _drive_coro(sess._run_ai_pipeline_locked("What are the doctors available, Florence Hospital?", {"utt_id": "utt_florence"}))

    assert len(spoken) == 1
    assert "couldn't find that hospital" in spoken[0].lower()
    assert "staff directory" not in spoken[0].lower()
    mock_staff_cls.return_value.find_staff_by_name.assert_not_called()


def test_09_kenneth_hospital_never_hits_staff_directory_even_if_doctor_info_passed():
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid="sip_out_2f6bd82532_k", organization_id=1)
    sess.business_type = "HOSPITAL"
    sess.booking_type = "HOSPITAL_APPOINTMENT"
    spoken = []

    async def _fake_speak(txt, intent="", metrics=None, **kw):
        spoken.append(txt)

    sess._speak = AsyncMock(side_effect=_fake_speak)

    with patch("src.services.sip_call_handler.rag_service") as mock_rag, \
         patch("src.services.sip_call_handler.nlp_service") as mock_nlp, \
         patch("src.services.sip_call_handler.emotion_service") as mock_emo, \
         patch("src.services.sip_call_handler.ai_service") as mock_ai, \
         patch("src.services.sip_call_handler.asyncio.create_task", side_effect=lambda c: (c.close(), MagicMock())[1]):
        mock_rag.get_organization_name.return_value = "Sarans Hospitals"
        mock_rag._resolve_active_document_id.return_value = "1"
        mock_rag.retrieve_context.return_value = ""
        mock_rag.get_organization_master_context.return_value = "Sarans Hospitals overview"
        mock_nlp.detect_intent.return_value = SimpleNamespace(intent=INTENT_HOSPITAL_BRANCH_INFORMATION, confidence=0.97)
        mock_nlp.detect_intent_async = AsyncMock(return_value=SimpleNamespace(intent=INTENT_HOSPITAL_BRANCH_INFORMATION, confidence=0.97))
        mock_emo.detect_emotion_async = AsyncMock(return_value="neutral")
        mock_ai._fast_rule_response.return_value = None
        mock_ai.generate_response_stream.side_effect = lambda **kw: iter(["Kenneth Hospital is not listed in our current Sarans Hospitals records."])
        mock_ai.generate_response.return_value = "Kenneth Hospital is not listed in our current Sarans Hospitals records."

        _drive_coro(sess._run_ai_pipeline_locked("Tell me about Kenneth Hospital.", {"utt_id": "utt_kenneth"}))

    assert len(spoken) >= 1
    assert "staff directory" not in " ".join(spoken).lower()


def test_10_murf_preserved():
    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
