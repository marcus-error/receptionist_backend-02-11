import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.services.context_service import context_service, ConversationContext
from src.services.booking_state_service import BookingSession
from src.services.ai_service import ai_service


def test_1_product_context_employee_activity_tracking():
    """
    Test 1: Product Context
    Caller: "I want to monitor my employees' activities"
    System identifies or AI recommends 'Employee Activity Tracking'.
    Caller: "Tell me more" -> active topic is preserved as 'Employee Activity Tracking'.
    """
    call_id = "test_call_turn_1"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # 1. User says they want to monitor employees
    user_turn_1 = "I want to monitor my employees' activities"
    ctx_1 = context_service.process_user_turn(
        call_id=call_id,
        text=user_turn_1,
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert ctx_1.active_topic == "Employee Activity Tracking"
    assert session.current_topic == "Employee Activity Tracking"

    # AI recommends Employee Activity Tracking solution
    ai_resp_1 = "For monitoring team productivity, our Employee Activity Tracking application is the ideal choice. It allows you to view daily logs and productivity metrics."
    context_service.process_ai_turn(call_id=call_id, response_text=ai_resp_1, session=session)

    # 2. Caller says "Tell me more"
    user_turn_2 = "Tell me more"
    ctx_2 = context_service.process_user_turn(
        call_id=call_id,
        text=user_turn_2,
        intent="general_question",
        organization_id=1,
        session=session,
    )
    # Active topic MUST remain Employee Activity Tracking, never None or CRM
    assert ctx_2.active_topic == "Employee Activity Tracking"
    assert session.current_topic == "Employee Activity Tracking"


def test_2_greeting_interruption_preserves_topic():
    """
    Test 2: Greeting Interruption
    During discussion of Employee Activity Tracking, caller says: "Hello?"
    AI must retain Employee Activity Tracking as active topic and NOT switch to CRM Platform.
    """
    call_id = "test_call_turn_2"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Establish Employee Activity Tracking
    context_service.process_user_turn(
        call_id=call_id,
        text="Tell me about employee activity tracking",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert session.current_topic == "Employee Activity Tracking"

    # Caller says "Hello?"
    caller_interruption = "Hello?"
    resp = ai_service._fast_rule_response(
        text=caller_interruption,
        intent="greeting",
        organization_id=1,
        is_ongoing=True,
        booking_session=session,
        session_history=[{"role": "user", "text": "Tell me about employee activity tracking"}],
    )
    assert resp is not None
    assert "Employee Activity Tracking" in resp
    assert "CRM" not in resp, f"Hallucinated CRM in response: {resp}"
    assert "Yes, I'm right here!" in resp or "We were discussing" in resp


def test_3_context_recall():
    """
    Test 3: Context Recall
    Caller: "What were we discussing?"
    AI identifies Employee Activity Tracking without hallucinating CRM or generic fallback.
    """
    call_id = "test_call_turn_3"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Set active topic
    context_service.process_user_turn(
        call_id=call_id,
        text="I need software to check my employees' activities and hours",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert session.current_topic == "Employee Activity Tracking"

    recall_queries = [
        "What were we discussing?",
        "what were we discussing",
        "Where were we?",
        "What was our discussion about?",
        "What were we talking about?",
    ]
    for q in recall_queries:
        resp = ai_service._fast_rule_response(
            text=q,
            intent="connection_reassurance",
            organization_id=1,
            is_ongoing=True,
            booking_session=session,
        )
        assert resp is not None, f"Failed for query '{q}'"
        assert "Employee Activity Tracking" in resp, f"Missing topic in response for '{q}': {resp}"
        assert "CRM" not in resp, f"Hallucinated CRM for query '{q}': {resp}"


def test_4_followup_question_query_expansion():
    """
    Test 4: Follow-up Question
    Caller: "What are the features?"
    Active topic must be preserved, and elliptical query must expand to include Employee Activity Tracking.
    """
    call_id = "test_call_turn_4"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Set topic
    ctx = context_service.process_user_turn(
        call_id=call_id,
        text="employee activity tracking application",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert ctx.active_topic == "Employee Activity Tracking"

    # Caller asks: "What are the features?"
    followup = "What are the features?"
    ctx_followup = context_service.process_user_turn(
        call_id=call_id,
        text=followup,
        intent="general_question",
        organization_id=1,
        session=session,
    )
    assert ctx_followup.active_topic == "Employee Activity Tracking"

    # Verify RAG query formulation logic
    cur_topic = session.current_topic
    elliptical_indicators = ["features", "feature", "cost", "price", "pricing", "tell me more"]
    is_elliptical = any(w in followup.lower() for w in elliptical_indicators)
    assert is_elliptical is True
    rag_query = f"{cur_topic} {followup}" if is_elliptical and cur_topic.lower() not in followup.lower() else followup
    assert rag_query == "Employee Activity Tracking What are the features?"


def test_5_topic_change_to_crm():
    """
    Test 5: Topic Change
    Active topic is Employee Activity Tracking.
    Caller: "Now tell me about CRM."
    System detects explicit topic change and updates active topic to CRM Platform.
    """
    call_id = "test_call_turn_5"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Initial topic: Employee Activity Tracking
    context_service.process_user_turn(
        call_id=call_id,
        text="I want to track employees activities",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert session.current_topic == "Employee Activity Tracking"

    # Explicit topic switch
    switch_turn = "Now tell me about CRM."
    ctx_switch = context_service.process_user_turn(
        call_id=call_id,
        text=switch_turn,
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert ctx_switch.active_topic == "CRM Platform"
    assert ctx_switch.previous_topic == "Employee Activity Tracking"
    assert session.current_topic == "CRM Platform"


def test_6_followup_after_topic_change():
    """
    Test 6: Follow-up After Topic Change
    After switching to CRM Platform, caller asks: "How much does it cost?"
    RAG query and context must target CRM Platform, NOT Employee Activity Tracking.
    """
    call_id = "test_call_turn_6"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Step 1: Initial Employee Activity Tracking
    context_service.process_user_turn(
        call_id=call_id,
        text="tell me about employee activity tracking",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )

    # Step 2: Switch to CRM
    context_service.process_user_turn(
        call_id=call_id,
        text="Now tell me about CRM.",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert session.current_topic == "CRM Platform"

    # Step 3: Follow-up question on pricing
    cost_turn = "How much does it cost?"
    ctx_cost = context_service.process_user_turn(
        call_id=call_id,
        text=cost_turn,
        intent="general_question",
        organization_id=1,
        session=session,
    )
    assert ctx_cost.active_topic == "CRM Platform"

    # Verify expanded RAG query targets CRM
    cur_topic = session.current_topic
    rag_query = f"{cur_topic} {cost_turn}"
    assert rag_query == "CRM Platform How much does it cost?"
    assert "Employee Activity Tracking" not in rag_query


def test_7_silence_incomplete_utterance():
    """
    Test 7: Silence / Incomplete Utterance
    Caller: "This..."
    AI asks for clarification while preserving current topic, and strictly avoids CRM switch.
    """
    call_id = "test_call_turn_7"
    session = BookingSession(call_sid=call_id)
    context_service.clear_context(call_id)

    # Set active topic: Employee Activity Tracking
    context_service.process_user_turn(
        call_id=call_id,
        text="employee activity tracking",
        intent="product_inquiry",
        organization_id=1,
        session=session,
    )
    assert session.current_topic == "Employee Activity Tracking"

    # Incomplete utterances
    incomplete_utterances = ["This...", "this...", "This..", "this", "it..."]
    for utt in incomplete_utterances:
        resp = ai_service._fast_rule_response(
            text=utt,
            intent="general_question",
            organization_id=1,
            is_ongoing=True,
            booking_session=session,
        )
        assert resp is not None, f"Failed for incomplete utterance '{utt}'"
        assert "Employee Activity Tracking" in resp, f"Response should reference active topic: {resp}"
        assert "CRM" not in resp, f"Response should never hallucinate CRM: {resp}"
        assert "complete your thought" in resp.lower() or "listening" in resp.lower()


def test_8_correct_call_isolation():
    """
    Test 8: Correct Call Isolation
    Verify that ending a call clears context completely, and a new call starts with a clean slate.
    """
    call_1 = "call_customer_alpha"
    call_2 = "call_customer_beta"
    session_1 = BookingSession(call_sid=call_1)
    session_2 = BookingSession(call_sid=call_2)

    # Call 1 discusses Employee Activity Tracking
    context_service.process_user_turn(
        call_id=call_1,
        text="I want employee activity tracking for my team",
        intent="product_inquiry",
        organization_id=1,
        session=session_1,
    )
    assert context_service.get_context(call_1).active_topic == "Employee Activity Tracking"

    # Call 1 terminates -> context cleaned up
    context_service.clear_context(call_1)

    # Call 2 begins fresh
    ctx_2 = context_service.get_context(call_2)
    assert ctx_2.active_topic is None
    assert ctx_2.previous_topic is None
    assert ctx_2.last_user_message is None

    # Call 2 asks "Hello?"
    resp_2 = ai_service._fast_rule_response(
        text="Hello?",
        intent="greeting",
        organization_id=1,
        is_ongoing=False,
        booking_session=session_2,
    )
    # Must NOT mention Employee Activity Tracking or CRM
    assert "Employee Activity Tracking" not in (resp_2 or "")
    assert "CRM" not in (resp_2 or "")
