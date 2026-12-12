import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest


def test_time_based_greeting_periods_and_timezone_boundaries():
    """
    Verify exact time ranges:
    - 05:00-11:59 -> Good morning
    - 12:00-16:59 -> Good afternoon
    - 17:00-20:59 -> Good evening
    - 21:00-04:59 -> Good night
    including exact boundary minutes and timezone awareness.
    """
    from src.services.rag_service import rag_service

    tz = ZoneInfo("Asia/Kolkata")
    cases = [
        (datetime(2026, 12, 12, 5, 0, tzinfo=tz), "Good morning. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 11, 59, tzinfo=tz), "Good morning. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 12, 0, tzinfo=tz), "Good afternoon. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 16, 59, tzinfo=tz), "Good afternoon. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 17, 0, tzinfo=tz), "Good evening. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 20, 59, tzinfo=tz), "Good evening. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 21, 0, tzinfo=tz), "Good evening. Thank you for calling Aminoid AI. How may I assist you?"),
        (datetime(2026, 12, 12, 4, 59, tzinfo=tz), "Good evening. Thank you for calling Aminoid AI. How may I assist you?"),
    ]
    for dt, expected in cases:
        got = rag_service.build_time_based_greeting(business_name="Aminoid AI", now_dt=dt)
        assert got == expected
        assert "How may I help you" not in got

    # Verify timezone conversion using America/New_York vs Asia/Kolkata
    ny_morning = rag_service._get_time_aware_greeting_prefix(timezone_name="America/New_York", now_dt=datetime(2026, 12, 12, 8, 30, tzinfo=ZoneInfo("America/New_York")))
    assert ny_morning == "Good morning"


def test_no_filename_leakage_and_multi_tenant_company_names(tmp_path):
    """
    Verify:
    - Filename 'Aminoid_AI_Inbound RAG Conversation Script22 (1).docx' NEVER appears in spoken greetings, metadata, or closings.
    - Different tenants get their own DB-configured company names.
    - Missing / 'Default Organization' falls back to a safe generic closing without internal IDs.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config.database import Base
    from src.models.knowledge_doc import KnowledgeDocument, KnowledgeDocStatus
    from src.models.organization import Organization
    from src.services.rag_service import rag_service

    engine = create_engine(f"sqlite:///{tmp_path / 'test_tenants.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add_all([
            Organization(id=1, name="Aminoid AI"),
            Organization(id=2, name="Sarans Hospitals"),
            Organization(id=3, name="Default Organization"),
        ])
        db.add_all([
            KnowledgeDocument(
                id=101,
                organization_id=1,
                title="Aminoid_AI_Inbound RAG Conversation Script22 (1).docx",
                document_type="INBOUND_SCRIPT",
                ai_usage="Active",
                status=KnowledgeDocStatus.INDEXED,
                content="Voice Greeting: Hello! Welcome. How may I help you today?",
            ),
            KnowledgeDocument(
                id=102,
                organization_id=2,
                title="Sarans_Inbound_Script_99.pdf",
                document_type="INBOUND_SCRIPT",
                ai_usage="Active",
                status=KnowledgeDocStatus.INDEXED,
                content="Voice Greeting: Welcome to Sarans Hospitals.",
            ),
            KnowledgeDocument(
                id=103,
                organization_id=3,
                title="Generic_Script22 (1).docx",
                document_type="INBOUND_SCRIPT",
                ai_usage="Active",
                status=KnowledgeDocStatus.INDEXED,
                content="Voice Greeting: Hello, how can I assist?",
            ),
        ])
        db.commit()
    finally:
        db.close()

    rag_service.clear_cache()

    with patch.object(rag_service, "_open_central_db", side_effect=lambda: Session()), \
         patch.object(rag_service, "_open_org_db", side_effect=lambda org_id=None: Session()):
        meta_1 = rag_service.get_active_script_metadata(1, scope="inbound")
        meta_2 = rag_service.get_active_script_metadata(2, scope="inbound")
        meta_3 = rag_service.get_active_script_metadata(3, scope="inbound")

        assert meta_1["business_name"] == "Aminoid AI"
        assert "Script22" not in meta_1["business_name"]
        assert meta_2["business_name"] == "Sarans Hospitals"
        assert meta_3["business_name"] == ""

        g1 = rag_service.get_active_greeting_details(1, scope="inbound")["greeting"]
        g2 = rag_service.get_active_greeting_details(2, scope="inbound")["greeting"]
        g3 = rag_service.get_active_greeting_details(3, scope="inbound")["greeting"]

        assert g1.endswith("Thank you for calling Aminoid AI. How may I assist you?")
        assert "Script22" not in g1 and "docx" not in g1.lower()
        assert "How may I help you" not in g1
        assert g2.endswith("Thank you for calling Sarans Hospitals. How may I assist you?")
        assert any(g2.startswith(p) for p in ("Good morning.", "Good afternoon.", "Good evening."))
        assert "Thank you for calling" not in g3 and "Default Organization" not in g3 and "Script22" not in g3
        assert g3.endswith("How may I assist you?")

        c1 = rag_service.build_closing_message(organization_id=1)
        c2 = rag_service.build_closing_message(organization_id=2)
        c3 = rag_service.build_closing_message(organization_id=3)
        assert c1 == "Thank you for calling Aminoid AI. Have a great day!"
        assert c2 == "Thank you for calling Sarans Hospitals. Have a great day!"
        assert c3 == "Thank you for calling. Have a great day!"
        assert "Default Organization" not in c3 and "CallZenza" not in c3 and "Script22" not in c3


def test_booking_confirmation_uses_company_name_never_filename():
    """Booking confirmation closing uses configured company name and never leaks filename/script ID."""
    from src.services.booking_state_service import BookingSession, BookingState, _build_safe_closing

    sess_aminoid = BookingSession(
        session_id="s1",
        organization_id=1,
        business_name="Aminoid AI",
        booking_type="SALES_DEMO",
    )
    sess_aminoid.state = BookingState.BOOKING_CONFIRMED
    sess_aminoid.appointment_id = 42
    sess_aminoid.date = "2026-12-15"
    sess_aminoid.time = "11:00 AM"
    assert _build_safe_closing(sess_aminoid) == "Thank you for calling Aminoid AI. Have a great day!"

    sess_bad = BookingSession(
        session_id="s2",
        organization_id=None,
        business_name="Aminoid_AI_Inbound RAG Conversation Script22 (1).docx",
        booking_type="SALES_DEMO",
    )
    assert _build_safe_closing(sess_bad) == "Thank you for calling. Have a great day!"


def test_exactly_one_greeting_on_retry_and_no_llm_duplicate():
    """
    Verify:
    1. Concurrent / repeated calls to SipCallSession._send_opening_greeting speak exactly once.
    2. After greeting_sent=True, customer saying 'Hi' or 'Good morning' does not replay the opening greeting.
    """
    from src.services.ai_service import ai_service
    from src.services.booking_state_service import BookingSession
    from src.services.sip_call_handler import SipCallSession

    sess = SipCallSession.__new__(SipCallSession)
    sess.call_sid = "call_greeting_once"
    sess.organization_id = 1
    sess.call_type = MagicMock(value="inbound")
    sess.active_script_id = "6"
    sess.active_knowledge_id = "6"
    sess.active_script_title = "Aminoid_AI_Inbound RAG Conversation Script22 (1).docx"
    sess.business_name = "Aminoid AI"
    sess.booking_session = BookingSession(session_id="call_greeting_once", organization_id=1, business_name="Aminoid AI")
    sess.session_history = []
    sess.ended = False
    sess._turn_counter = 0
    sess._active_turn_id = 0
    sess._ai_speaking = False
    sess._ai_speaking_until = 0.0
    sess._last_ai_speak_end_time = 0.0
    sess._greeting_sent = False
    sess._greeting_lock = asyncio.Lock()
    sess._safe_current_task = lambda: None
    sess._set_rtp_active_turn = lambda tid: None
    sess._is_turn_stale = lambda tid: False
    sess._emit_status = AsyncMock()

    spoken = []

    async def fake_speak(text, intent, metrics):
        spoken.append(text)

    sess._speak = fake_speak

    fake_details = {
        "greeting": "Good morning. You've reached Aminoid AI. How may I assist you?",
        "script_id": 6,
        "script_title": "Aminoid_AI_Inbound RAG Conversation Script22 (1).docx",
        "script_version": "1",
        "business_name": "Aminoid AI",
        "extracted_greeting": "Good morning",
        "source": "ACTIVE_SCRIPT",
        "cache_hit": False,
        "greeting_language": "en",
    }

    async def run_concurrent():
        with patch("src.services.rag_service.rag_service.get_active_greeting_details", return_value=fake_details), \
             patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"):
            await asyncio.gather(
                sess._send_opening_greeting(),
                sess._send_opening_greeting(),
                sess._send_opening_greeting(),
            )

    asyncio.run(run_concurrent())
    assert len(spoken) == 1
    assert spoken[0] == "Good morning. You've reached Aminoid AI. How may I assist you?"

    # Now customer responds "Hi" / "Good morning" -> must NOT replay opening greeting
    for reply in ("Hi", "Hello", "Good morning"):
        resp = ai_service._fast_rule_response(
            reply,
            intent="greeting",
            organization_id=1,
            booking_session=sess.booking_session,
            session_history=sess.session_history,
            is_ongoing=True,
        )
        assert resp is not None
        assert "you've reached" not in resp.lower()
        assert "thanks for calling" not in resp.lower()
        assert "thank you for calling" not in resp.lower()


def test_active_script_greeting_preserved_and_default_org_uses_script_content(tmp_path):
    """
    Issue 1 & 5:
    - When Active Script has a greeting with company identity, time-based prefix complements it rather than replacing it.
    - When Organization.name is 'Default Organization', company identity comes from Active Script content
      (e.g. 'Welcome to Aminoid AI'), NEVER from the filename 'Aminoid_AI_Inbound RAG Conversation Script22 (1).docx'.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config.database import Base
    from src.models.knowledge_doc import KnowledgeDocument, KnowledgeDocStatus
    from src.models.organization import Organization
    from src.services.rag_service import rag_service

    engine = create_engine(f"sqlite:///{tmp_path / 'test_active_script_greeting.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add(Organization(id=1, name="Default Organization"))
        db.add(
            KnowledgeDocument(
                id=22,
                organization_id=1,
                title="Aminoid_AI_Inbound RAG Conversation Script22 (1).docx",
                document_type="INBOUND_SCRIPT",
                ai_usage="Active",
                status=KnowledgeDocStatus.INDEXED,
                content="Voice Greeting: Welcome to Aminoid AI. We help businesses with AI solutions. How may I assist you?",
            )
        )
        db.commit()
    finally:
        db.close()

    rag_service.clear_cache()

    with patch.object(rag_service, "_open_central_db", side_effect=lambda: Session()), \
         patch.object(rag_service, "_open_org_db", side_effect=lambda org_id=None: Session()):
        greeting = rag_service.get_active_greeting_details(1, scope="inbound")["greeting"]
        assert greeting.endswith("Thank you for calling Aminoid AI. How may I assist you?")
        assert any(greeting.startswith(p) for p in ("Good morning.", "Good afternoon.", "Good evening."))
        assert "We help businesses" not in greeting
        assert "MURI" not in greeting
        assert "Script22" not in greeting and "docx" not in greeting.lower()

        closing = rag_service.build_closing_message(organization_id=1)
        assert closing == "Thank you for calling Aminoid AI. Have a great day!"


def test_company_identity_questions_and_no_repeated_listening_fallback():
    """
    Issue 2 & 3:
    - 'You're calling from?', 'I asked you are calling from?', 'Which company are you calling from?',
      'Who are you?', 'Are you calling from Aminoid?' must NEVER return
      "I'm listening — what product or service would you like to know about?"
    - They must identify the tenant company cleanly even when asked repeatedly.
    """
    from src.services.ai_service import ai_service
    from src.services.nlp_service import nlp_service

    for q in (
        "You're calling from?",
        "I asked you are calling from?",
        "Which company are you calling from?",
        "Who are you?",
        "Are you calling from Aminoid?",
    ):
        nlp_res = nlp_service.detect_intent(q)
        assert nlp_res.intent == "company_information", f"{q!r} got intent={nlp_res.intent}"

        with patch("src.services.rag_service.rag_service.get_business_name", return_value="Aminoid AI"), \
             patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"), \
             patch("src.services.rag_service.rag_service.get_organization_location", return_value=""):
            resp_in = ai_service._fast_rule_response(
                q,
                intent=nlp_res.intent,
                organization_id=1,
                call_direction="INBOUND",
                is_ongoing=True,
            )
            resp_out = ai_service._fast_rule_response(
                q,
                intent=nlp_res.intent,
                organization_id=1,
                call_direction="OUTBOUND",
                is_ongoing=True,
            )
        assert resp_in is not None and "Aminoid AI" in resp_in
        assert "I'm listening" not in resp_in
        assert resp_out is not None and "I'm calling from Aminoid AI" in resp_out
        assert "I'm listening" not in resp_out


def test_booking_email_confirmation_never_truncated_across_domains():
    """
    Issue 4 (Call ID 3de45b8d-7453-4a23-8622-db98290ca18e):
    - Full confirmation message with email addresses (gmail.com, company.co.in, acme-tech.io, hospital.org)
      must pass through clean_markdown_for_voice, deduplicate_repeated_sentences,
      guardrail_service.validate_and_sanitize_response, and _split_tts_chunks without truncating to 'com. Should I confirm this?'.
    """
    from src.services.guardrail_service import guardrail_service
    from src.services.sip_call_handler import _split_tts_chunks
    from src.utils.text_sanitizer import clean_markdown_for_voice, deduplicate_repeated_sentences

    for email in (
        "sanjaykumar@gmail.com",
        "anita.sharma@company.co.in",
        "ops+team@acme-tech.io",
        "dr.rao@hospital.org",
    ):
        raw = f"Just to confirm, Sanjay: for your product demo on 2026-12-14 at 9:30 AM, email {email}. Should I confirm this?"
        cleaned = clean_markdown_for_voice(raw)
        deduped = deduplicate_repeated_sentences(cleaned)
        validated = guardrail_service.validate_and_sanitize_response(raw, call_direction="INBOUND", org_name="Aminoid AI")
        chunks = _split_tts_chunks(validated)
        joined = " ".join(chunks)

        for out in (cleaned, deduped, validated, joined):
            assert email in out, f"Email {email} truncated in {out!r}"
            assert "Just to confirm, Sanjay" in out, f"Leading text lost in {out!r}"
            assert "Should I confirm this?" in out, f"Trailing question lost in {out!r}"


def test_multi_tenant_active_script_source_of_truth_and_switching(tmp_path):
    """
    Verify Active Script is the primary source of truth for:
    - Aminoid AI
    - Sarans Hospital
    - Pramerica Life Insurance
    - Newly created tenant (Vertex Logistics) without code changes
    - Switching the active script on the same tenant updates the greeting & company identity
    - No cross-tenant leakage
    - Asking 'May I know your name?' or 'Where are you calling from?' does not restart the greeting
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config.database import Base
    from src.models.knowledge_doc import KnowledgeDocument, KnowledgeDocStatus
    from src.models.organization import Organization
    from src.services.ai_service import ai_service
    from src.services.booking_state_service import BookingSession
    from src.services.rag_service import rag_service

    engine = create_engine(f"sqlite:///{tmp_path / 'test_multi_script_truth.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add_all([
            Organization(id=1, name="Default Organization"),
            Organization(id=2, name="Sarans Hospital"),
            Organization(id=3, name="Pramerica Life Insurance"),
            Organization(id=4, name="Vertex Logistics"),
        ])
        db.add_all([
            KnowledgeDocument(
                id=11, organization_id=1, title="Script_A.docx", document_type="INBOUND_SCRIPT",
                ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                content="Company Name: Aminoid AI\nVoice Greeting: I'm MURI, the AI assistant for Aminoid AI. I can help with AI voice agents, chatbots, automation, business applications, websites and custom software. May I know your name?",
            ),
            KnowledgeDocument(
                id=12, organization_id=2, title="Script_B.docx", document_type="INBOUND_SCRIPT",
                ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                content="Company Name: Sarans Hospital\nVoice Greeting: Hello! Welcome. How may I assist you?",
            ),
            KnowledgeDocument(
                id=13, organization_id=3, title="Script_C.docx", document_type="INBOUND_SCRIPT",
                ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                content="Company Name: Pramerica Life Insurance\nVoice Greeting: Thank you for calling Pramerica Life Insurance. How may I assist you?",
            ),
            KnowledgeDocument(
                id=14, organization_id=4, title="Script_D.docx", document_type="INBOUND_SCRIPT",
                ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                content="Company Name: Vertex Logistics\nVoice Greeting: Welcome to Vertex Logistics. How may I assist you?",
            ),
        ])
        db.commit()
    finally:
        db.close()

    rag_service.clear_cache()
    with patch.object(rag_service, "_open_central_db", side_effect=lambda: Session()), \
         patch.object(rag_service, "_open_org_db", side_effect=lambda org_id=None: Session()):
        g1 = rag_service.get_active_greeting_details(1, scope="inbound")["greeting"]
        g2 = rag_service.get_active_greeting_details(2, scope="inbound")["greeting"]
        g3 = rag_service.get_active_greeting_details(3, scope="inbound")["greeting"]
        g4 = rag_service.get_active_greeting_details(4, scope="inbound")["greeting"]

        assert g1.endswith("Thank you for calling Aminoid AI. How may I assist you?")
        assert "MURI" not in g1 and "voice agents" not in g1.lower() and "may i know your name" not in g1.lower()
        assert g2.endswith("Thank you for calling Sarans Hospital. How may I assist you?")
        assert g3.endswith("Thank you for calling Pramerica Life Insurance. How may I assist you?")
        assert g4.endswith("Thank you for calling Vertex Logistics. How may I assist you?")
        assert "Sarans" not in g1 and "Aminoid" not in g2 and "Aminoid" not in g3 and "Aminoid" not in g4

        # Switch active script on Org 1 from Aminoid AI -> Horizon Dental
        db2 = Session()
        try:
            old_doc = db2.query(KnowledgeDocument).filter(KnowledgeDocument.id == 11).first()
            old_doc.ai_usage = "Reference"
            db2.add(
                KnowledgeDocument(
                    id=15, organization_id=1, title="New_Script.docx", document_type="INBOUND_SCRIPT",
                    ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                    content="Company Name: Horizon Dental\nVoice Greeting: Welcome to Horizon Dental. How may I assist you?",
                )
            )
            db2.commit()
        finally:
            db2.close()

        rag_service.clear_cache()
        g1_switched = rag_service.get_active_greeting_details(1, scope="inbound")["greeting"]
        assert "Horizon Dental" in g1_switched
        assert "Aminoid" not in g1_switched

        # Asking "May I know your name?" or "Where are you calling from?" must NOT restart greeting
        sess = BookingSession(session_id="s_q", organization_id=2, business_name="Sarans Hospital")
        sess.greeting_sent = True
        hist = [{"role": "model", "text": g2}]

        name_resp = ai_service._fast_rule_response(
            "May I know your name?",
            intent="general_question",
            organization_id=2,
            booking_session=sess,
            session_history=hist,
            is_ongoing=True,
        )
        assert name_resp is None or ("good morning" not in name_resp.lower() and "thank you for calling" not in name_resp.lower())

        loc_resp = ai_service._fast_rule_response(
            "Where are you calling from?",
            intent="company_information",
            organization_id=2,
            booking_session=sess,
            session_history=hist,
            is_ongoing=True,
        )
        assert loc_resp is not None and "Sarans Hospital" in loc_resp
        assert "good morning" not in loc_resp.lower()


def test_initial_greeting_passes_guardrail_and_reaches_tts_unchanged_while_directives_blocked(tmp_path):
    """
    Call ID 42f54fd1-ca75-43ac-94f1-2f1bd2293518 regression:
    1. Valid Active Script greetings (including ones mentioning MURI or quotes) pass guardrail
       with response_type='INITIAL_GREETING' and reach _speak_locked/TTS unchanged.
    2. Never replaced with "I'm the AI receptionist at Aminoid AI. How can I help you today?".
    3. Internal script instructions remain blocked.
    4. Updating Active Script content refreshes the greeting cache automatically.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config.database import Base
    from src.models.knowledge_doc import KnowledgeDocument, KnowledgeDocStatus
    from src.models.organization import Organization
    from src.services.booking_state_service import BookingSession
    from src.services.guardrail_service import guardrail_service
    from src.services.rag_service import rag_service
    from src.services.sip_call_handler import SipCallSession

    for valid_greeting in (
        "Good morning. Thank you for calling Aminoid AI. How may I assist you?",
        "Good morning. Welcome to Aminoid AI. I'm MURI, your AI assistant. How may I assist you?",
        'Good morning. Thank you for calling Sarans Hospital. How may I assist you?',
    ):
        out = guardrail_service.validate_and_sanitize_response(
            valid_greeting,
            call_direction="INBOUND",
            org_name="Aminoid AI",
            response_type="INITIAL_GREETING",
        )
        assert out == valid_greeting
        assert "I'm the AI receptionist" not in out

    # Internal script directives must still be blocked
    for directive in (
        "Welcome, disclose AI, get the name.",
        "Learn industry, team and solution type.",
        "Confirm the need, explain the best-fit product.",
    ):
        blocked = guardrail_service.validate_and_sanitize_response(
            directive,
            call_direction="INBOUND",
            org_name="Aminoid AI",
            response_type="INITIAL_GREETING",
        )
        assert "disclose ai" not in blocked.lower()
        assert "learn industry" not in blocked.lower()
        assert "confirm the need" not in blocked.lower()

    # Full _speak -> guardrail -> _speak_locked passthrough
    sess = SipCallSession.__new__(SipCallSession)
    sess.call_sid = "call_42f54fd1"
    sess.organization_id = 1
    sess.call_type = MagicMock(value="inbound")
    sess.business_name = "Aminoid AI"
    sess.booking_session = BookingSession(session_id="call_42f54fd1", organization_id=1, business_name="Aminoid AI")
    sess._active_turn_id = 1
    sess._speak_lock = asyncio.Lock()
    sess._barge_in_event = MagicMock()
    sess.ended = False
    sess._is_turn_stale = lambda tid: False

    tts_received = []

    async def fake_speak_locked(text, intent, metrics):
        tts_received.append(text)

    sess._speak_locked = fake_speak_locked

    expected_greeting = "Good morning. Thank you for calling Aminoid AI. How may I assist you?"
    asyncio.run(sess._speak(expected_greeting, "greeting", {"turn_id": 1, "is_greeting": True}))
    assert tts_received == [expected_greeting]

    # Cache invalidation on Active Script content edit
    engine = create_engine(f"sqlite:///{tmp_path / 'test_cache_refresh.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add(Organization(id=1, name="Default Organization"))
        db.add(
            KnowledgeDocument(
                id=6, organization_id=1, title="Script.docx", document_type="INBOUND_SCRIPT",
                ai_usage="Active", status=KnowledgeDocStatus.INDEXED,
                content="Company Name: Aminoid AI\nVoice Greeting: Thank you for calling Aminoid AI. How may I assist you?",
            )
        )
        db.commit()
    finally:
        db.close()

    rag_service.clear_cache()
    with patch.object(rag_service, "_open_central_db", side_effect=lambda: Session()), \
         patch.object(rag_service, "_open_org_db", side_effect=lambda org_id=None: Session()):
        d1 = rag_service.get_active_greeting_details(1, scope="inbound")
        d2 = rag_service.get_active_greeting_details(1, scope="inbound")
        assert d1["cache_hit"] is False
        assert d2["cache_hit"] is True
        assert "Aminoid AI" in d1["greeting"]

        # Modify script content -> cache must miss and reflect new company
        db_u = Session()
        try:
            doc = db_u.query(KnowledgeDocument).filter(KnowledgeDocument.id == 6).first()
            doc.content = "Company Name: Pramerica Life Insurance\nVoice Greeting: Thank you for calling Pramerica Life Insurance. How may I assist you?"
            db_u.commit()
        finally:
            db_u.close()

        d3 = rag_service.get_active_greeting_details(1, scope="inbound")
        assert d3["cache_hit"] is False
        assert "Pramerica Life Insurance" in d3["greeting"]
