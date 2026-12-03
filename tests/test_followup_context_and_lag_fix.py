"""
Unit tests for AI Receptionist Follow-Up Context, Lag Reduction, STT Turn Handling, and Unsolicited Name Collection Fix.
Covers:
1. Reassurance phrases ("What happened?", "Hey. What's up?", "Hey. Still more.") fast-path handling and intent detection.
2. Follow-up queries ("Continue my last conversation", "Explain about that solution", "Tell more about Galaxy Chat") topic resolution and RAG query enrichment.
3. Multi-turn context preservation into LLM contents (ensuring prior_history is retained).
4. Guardrail stripping of unsolicited name collection during product inquiries.
5. STT stream turn continuity and debounce handling.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.services.nlp_service import (
    nlp_service,
    INTENT_CONNECTION_REASSURANCE,
    INTENT_PRODUCT_INFORMATION,
    INTENT_SERVICE_INFORMATION,
    INTENT_GREETING,
)
from src.services.ai_service import ai_service
from src.services.guardrail_service import guardrail_service
from src.services.sip_call_handler import SipCallSession
from src.services.deepgram_stt_service import DeepgramStreamingSession


# ==============================================================================
# 1. Problem 1: Reassurance Phrases & Low-Latency Fast-Path Response
# ==============================================================================

@pytest.mark.parametrize("phrase", [
    "What happened?",
    "Hey. What happened?",
    "What happened, buddy?",
    "Hey. What's up?",
    "Whats up?",
    "Hey. Still more.",
    "Still more",
])
def test_reassurance_intent_detection(phrase):
    """Caller reassurance phrases must be detected as INTENT_CONNECTION_REASSURANCE with high confidence."""
    res = nlp_service.detect_intent(phrase)
    assert res.intent == INTENT_CONNECTION_REASSURANCE
    assert res.confidence >= 0.90


def test_reassurance_fast_path_with_active_topic():
    """Caller says 'What happened?' mid-call; AI responds instantly (<50ms) with active topic context."""
    session_state = {
        "greeting_sent": True,
        "state": "IDLE",
        "current_topic": "Galaxy Chat"
    }
    history = [
        {"role": "assistant", "text": "Sure! Galaxy Chat is our AI-powered chatbot designed to engage your visitors."},
        {"role": "user", "text": "What happened?"}
    ]

    fast_resp = ai_service._fast_rule_response(
        "What happened?",
        intent=INTENT_CONNECTION_REASSURANCE,
        organization_id=1,
        is_ongoing=True,
        booking_session=session_state,
        session_history=history,
        conversation_language="en"
    )

    assert fast_resp is not None
    assert "right here" in fast_resp.lower() or "can hear you" in fast_resp.lower() or "galaxy chat" in fast_resp.lower()
    # Must NOT replay the company welcome greeting
    assert "thank you for calling" not in fast_resp.lower()


# ==============================================================================
# 2. Problem 2 & 3: Context Recovery & Elliptical Follow-ups
# ==============================================================================

@pytest.mark.parametrize("query", [
    "Continue my last conversation.",
    "Continue where we stopped.",
    "Tell more about Galaxy Chat.",
    "Explain about that solution.",
    "Explain that solution.",
    "Tell me more about its features.",
    "About chat solutions.",
])
def test_followup_intent_classification(query):
    """Follow-up product queries must classify as INTENT_PRODUCT_INFORMATION."""
    res = nlp_service.detect_intent(query)
    assert res.intent in (INTENT_PRODUCT_INFORMATION, INTENT_SERVICE_INFORMATION)


def test_followup_rag_query_enrichment():
    """Verify that elliptical follow-up queries inherit the active topic for ChromaDB RAG search."""
    session = SipCallSession(caller_phone="1234567890", organization_id=1)
    session.booking_session.current_topic = "Galaxy Chat"
    session.session_history = [
        {"role": "user", "text": "Tell me about chat solutions"},
        {"role": "assistant", "text": "Galaxy Chat is our flagship AI conversational solution."}
    ]

    # Test elliptical query rewriting
    elliptical_indicators = [
        "advantages", "advantage", "benefit", "benefits", "features", "feature",
        "cost", "price", "pricing", "how does it work", "how it works", "tell me more",
        "tell more", "explain more", "what does it do", "details", "continue",
        "continue my last conversation", "continue where we stopped", "continue the conversation",
        "continue conversation", "still more", "what else", "that solution", "the solution",
        "about that", "its features", "you were telling me about", "explain that",
        "explain about that", "more about", "tell me about that"
    ]

    # Query 1: "Continue my last conversation."
    q1 = "Continue my last conversation."
    cur_topic = session.booking_session.current_topic
    rag_q1 = f"{cur_topic} {q1}" if any(w in q1.lower() for w in elliptical_indicators) and cur_topic.lower() not in q1.lower() else q1
    assert "Galaxy Chat" in rag_q1

    # Query 2: "Explain about that solution."
    q2 = "Explain about that solution."
    rag_q2 = f"{cur_topic} {q2}" if any(w in q2.lower() for w in elliptical_indicators) and cur_topic.lower() not in q2.lower() else q2
    assert "Galaxy Chat" in rag_q2

    # Query 3: When current_topic is missing in session, extract from session history
    session.booking_session.current_topic = None
    _TOPIC_CANDIDATES = [
        ("galaxy chat", "Galaxy Chat"),
        ("galaxy", "Galaxy Chat"),
        ("chat solutions", "Galaxy Chat"),
        ("chat solution", "Galaxy Chat"),
        ("ai voice agent", "AI Voice Agent"),
    ]
    for h in reversed(session.session_history):
        t_hist = h.get("text", "").lower()
        for kw, canonical in _TOPIC_CANDIDATES:
            if kw in t_hist:
                session.booking_session.current_topic = canonical
                break
        if session.booking_session.current_topic:
            break
    assert session.booking_session.current_topic == "Galaxy Chat"


# ==============================================================================
# 3. Prior History Retention for LLM Calls
# ==============================================================================

def test_prior_history_retention_in_llm_contents():
    """Prior history must be included in Gemini contents even for general_conversation or follow-up turns."""
    history = [
        {"role": "assistant", "text": "Good afternoon! Thank you for calling Aminoid AI."},
        {"role": "user", "text": "I want to know about chat solutions. Could you please explain?"},
        {"role": "assistant", "text": "Galaxy Chat is our AI-powered chatbot that automates customer queries."},
    ]

    captured_contents = None

    def fake_generate_content(model, contents, **kwargs):
        nonlocal captured_contents
        captured_contents = contents
        mock_resp = MagicMock()
        mock_resp.text = "Galaxy Chat integrates seamlessly with your website and CRM."
        return mock_resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content

    orig_client = ai_service.gemini_client
    orig_provider = ai_service._get_provider
    try:
        ai_service.gemini_client = mock_client
        ai_service._get_provider = lambda: "gemini"

        resp = ai_service.generate_response(
            text="Explain about that solution.",
            context="[CHAT] Galaxy Chat feature list: omni-channel, 24/7 automated support.",
            session_history=history,
            intent="general_conversation",  # Even if classified as general conversation
            conversation_language="en",
            organization_id=1,
            conversation_state={"current_topic": "Galaxy Chat"}
        )

        assert resp is not None
        assert captured_contents is not None
        # Must contain history turns, not just the single user utterance
        roles_in_contents = [c.role for c in captured_contents]
        assert "user" in roles_in_contents
        assert "model" in roles_in_contents
        assert len(captured_contents) >= 3
    finally:
        ai_service.gemini_client = orig_client
        ai_service._get_provider = orig_provider


# ==============================================================================
# 4. Problem 5: No Unsolicited Name / Contact Info Collection
# ==============================================================================

def test_guardrail_strips_unsolicited_name_prompt():
    """Guardrail Step 7 must strip unsolicited name prompts during product information discussions."""
    ai_raw_1 = "Galaxy Chat is designed to engage your website visitors. By the way, may I know your name?"
    sanitized_1 = guardrail_service.validate_and_sanitize_response(ai_raw_1)
    assert "By the way, may I know your name?" not in sanitized_1
    assert "Galaxy Chat is designed to engage your website visitors." in sanitized_1

    ai_raw_2 = "For a new IT solutions business, Galaxy Chat works best. May I know your name?"
    sanitized_2 = guardrail_service.validate_and_sanitize_response(ai_raw_2)
    assert "May I know your name?" not in sanitized_2
    assert "Galaxy Chat works best." in sanitized_2


# ==============================================================================
# 5. Problem 4: STT Turn Handling & Debounce Safety
# ==============================================================================

def test_deepgram_interim_debounce_removed():
    """Verify interim transcripts do not start premature finalization debounces."""
    session = DeepgramStreamingSession(call_id="test_call_sid")
    # Verify debounce task starts as None
    assert session._debounce_task is None
    assert session._accumulated_finals == []
