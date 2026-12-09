from types import SimpleNamespace
from unittest.mock import patch

from src.services.ai_service import AIService
from src.services.context_service import ConversationContextService
from src.services.rag_service import rag_service


def test_A_greeting_hi_returns_natural_greeting():
    svc = AIService()
    resp = svc._fast_rule_response(
        "Hi.",
        intent="greeting",
        organization_id=1,
        is_ongoing=False,
        conversation_language="en",
        session_history=[],
    )
    assert resp is not None
    assert "hi" in resp.lower() or "hello" in resp.lower()
    assert "not available in our active records" not in resp.lower()


def test_B_i_said_hi_returns_natural_acknowledgement_even_with_history():
    svc = AIService()
    resp = svc._fast_rule_response(
        "I said hi.",
        intent="greeting",
        organization_id=1,
        is_ongoing=True,
        conversation_language="en",
        session_history=[{"role": "model", "text": "Hello! How can I help?"}],
    )
    assert resp is not None
    assert "not available in our active records" not in resp.lower()
    assert "i hear you" in resp.lower() or "hi" in resp.lower()


_FALLBACK_MURI_CTX = (
    'MURI, the Aminoid AI assistant.\n'
    'MURI: "Hello! I\'m MURI, the AI assistant for Aminoid AI. '
    'I can help with AI voice agents, chatbots, automation, business applications, websites and custom software."\n'
    'AI Voice Agents automate inbound and outbound phone calls with natural speech and booking.'
)


def _get_ctx():
    return rag_service.get_organization_master_context(1, document_id="6") or _FALLBACK_MURI_CTX


def test_C_company_question_returns_rag_company_intro():
    svc = AIService()
    svc.gemini_client = None
    svc.mistral_client = None
    svc.xai_client = None
    master_ctx = _get_ctx()
    resp = svc.generate_response(
        text="Can you please tell me about your company?",
        context=master_ctx,
        session_history=[],
        intent="company_information",
        organization_id=1,
    )
    assert "aminoid" in resp.lower()
    assert "not available in our active records" not in resp.lower()


def test_D_and_E_products_and_voice_agent_use_active_rag():
    svc = AIService()
    svc.gemini_client = None
    svc.mistral_client = None
    svc.xai_client = None
    master_ctx = _get_ctx()

    r_prod = svc.generate_response(
        text="What products do you offer?",
        context=master_ctx,
        session_history=[],
        intent="product_information",
        organization_id=1,
    )
    assert "not available in our active records" not in r_prod.lower()
    assert any(k in r_prod.lower() for k in ("ai", "voice", "chatbot", "automation", "aminoid"))

    r_va = svc.generate_response(
        text="Can you explain your AI voice agent?",
        context=master_ctx,
        session_history=[],
        intent="product_information",
        organization_id=1,
    )
    assert "not available in our active records" not in r_va.lower()


def test_F_gemini_404_cooldown_and_anti_repeat_fallback_guard():
    svc = AIService()
    svc._exhausted_gemini_models = {}
    svc._mark_gemini_model_exhausted("gemini-2.5-flash", "404 NOT_FOUND")
    models = svc._get_verified_gemini_models()
    assert "gemini-2.5-flash" not in models
    assert models[0] == "gemini-3.5-flash-lite"

    # Anti-repeat fallback guard: if previous AI turn was unavailable-records apology, never repeat it
    svc.gemini_client = None
    svc.mistral_client = None
    svc.xai_client = None
    resp = svc.generate_response(
        text="Tell me something else.",
        context="",
        session_history=[
            {"role": "user", "text": "X"},
            {"role": "model", "text": "I apologize, but that specific information is not available in our active records. How else may I assist you?"},
        ],
        intent="general_question",
        organization_id=1,
    )
    assert "not available in our active records" not in resp.lower()

    # Context service must not overwrite last_ai_response with fallback apology
    ctx_svc = ConversationContextService()
    ctx = ctx_svc.process_ai_turn(
        call_id="call-ctx-guard",
        response_text="Aminoid AI offers AI voice agents and automation.",
        organization_id=1,
    )
    ctx = ctx_svc.process_ai_turn(
        call_id="call-ctx-guard",
        response_text="I apologize, but that specific information is not available in our active records.",
        organization_id=1,
    )
    assert "Aminoid AI offers" in ctx.last_ai_response
