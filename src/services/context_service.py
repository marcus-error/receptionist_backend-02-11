import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ConversationContext:
    call_id: str
    session_id: str
    organization_id: int = 1
    active_topic: Optional[str] = None
    previous_topic: Optional[str] = None
    latest_user_intent: Optional[str] = None
    last_user_message: Optional[str] = None
    previous_customer_question: Optional[str] = None
    last_ai_response: Optional[str] = None
    conversation_goal: Optional[str] = None  # e.g., "DEMO_SCHEDULING", "PRODUCT_INQUIRY", "GENERAL_INQUIRY"
    workflow_state: Optional[str] = None    # e.g., "WAITING_FOR_CONFIRMATION", "COLLECTING_DETAILS", "IDLE"
    pending_clarification: Optional[str] = None
    is_booking_in_progress: bool = False
    preferred_language: str = "en"
    entities: Dict[str, Any] = field(default_factory=lambda: {"products": [], "people": [], "names": []})
    customer_requirements: List[str] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    context_source: str = "init"
    context_timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "session_id": self.session_id,
            "organization_id": self.organization_id,
            "active_topic": self.active_topic,
            "previous_topic": self.previous_topic,
            "latest_user_intent": self.latest_user_intent,
            "last_user_message": self.last_user_message,
            "previous_customer_question": self.previous_customer_question,
            "last_ai_response": self.last_ai_response,
            "conversation_goal": self.conversation_goal,
            "workflow_state": self.workflow_state,
            "pending_clarification": self.pending_clarification,
            "is_booking_in_progress": self.is_booking_in_progress,
            "preferred_language": self.preferred_language,
            "entities": self.entities,
            "customer_requirements": list(self.customer_requirements),
            "history_turn_count": len(self.history),
            "turn_count": self.turn_count,
            "context_source": self.context_source,
            "context_timestamp": self.context_timestamp,
        }


class ConversationContextService:
    """
    Centralized, reliable conversation context and active topic tracker.
    Prevents stale context reuse, fallback hallucinations, and cross-call context leaks.
    """

    def __init__(self):
        self._contexts: Dict[Tuple[int, str, str], ConversationContext] = {}

    @staticmethod
    def _make_key(call_id: str, session_id: Optional[str] = None, organization_id: int = 1) -> Tuple[int, str, str]:
        cid = str(call_id or session_id or "default_call")
        sid = str(session_id or cid)
        oid = int(organization_id or 1)
        return (oid, cid, sid)

    def get_context(self, call_id: str, session_id: Optional[str] = None, organization_id: Optional[int] = None) -> ConversationContext:
        """Retrieves or initializes isolated conversation context scoped by organization_id, call_id, and session_id."""
        cid = str(call_id or session_id or "default_call")
        sid = str(session_id) if session_id else None
        oid = int(organization_id) if organization_id is not None else None

        if sid is not None and oid is not None:
            key = (oid, cid, sid)
            if key in self._contexts:
                return self._contexts[key]
        else:
            # Exact-call fallback only when session_id or organization_id wasn't supplied, never crossing mismatched values
            for (k_oid, k_cid, k_sid), ctx in self._contexts.items():
                if k_cid != cid:
                    continue
                if oid is not None and k_oid != oid:
                    continue
                if sid is not None and k_sid != sid:
                    continue
                return ctx

        eff_oid = oid if oid is not None else 1
        eff_sid = sid or cid
        key = (eff_oid, cid, eff_sid)
        self._contexts[key] = ConversationContext(
            call_id=cid,
            session_id=eff_sid,
            organization_id=eff_oid,
            context_timestamp=time.time(),
        )
        return self._contexts[key]

    def retrieve_context(
        self,
        call_id: str,
        session_id: Optional[str] = None,
        organization_id: Optional[int] = None,
        source: str = "response_pipeline",
    ) -> ConversationContext:
        """Retrieve latest active context before generating a response and log [CONTEXT_RETRIEVED]."""
        ctx = self.get_context(call_id, session_id=session_id, organization_id=organization_id)
        logger.info(
            f"[CONTEXT_RETRIEVED] call_id={ctx.call_id} session_id={ctx.session_id} "
            f"active_topic='{ctx.active_topic}' previous_topic='{ctx.previous_topic}' "
            f"latest_user_intent='{ctx.latest_user_intent}' conversation_goal='{ctx.conversation_goal}' "
            f"history_turn_count={len(ctx.history)} context_source='{source or ctx.context_source}'"
        )
        return ctx

    def clear_context(self, call_id: str, session_id: Optional[str] = None, organization_id: Optional[int] = None):
        """Cleans up context strictly on call end or deliberate reset to prevent context leaks between calls."""
        cid = str(call_id or "")
        to_delete = [
            k for k in self._contexts
            if k[1] == cid
            and (session_id is None or k[2] == str(session_id))
            and (organization_id is None or k[0] == int(organization_id))
        ]
        for k in to_delete:
            del self._contexts[k]
        if to_delete:
            logger.info(f"[CONTEXT_CLEARED] call_id={call_id} cleared_entries={len(to_delete)}")

    def get_organization_product_catalog(self, organization_id: int = 1) -> Dict[str, Dict[str, Any]]:
        """
        Dynamically returns organization product catalog mapping canonical names to aliases and regexes.
        """
        return {
            "Employee Activity Tracking": {
                "canonical": "Employee Activity Tracking",
                "aliases": [
                    "employee activity tracking", "employee activities", "employee activity",
                    "activity tracking", "employee tracking", "employees activities",
                    "employees' activities", "employee monitoring", "monitoring employee",
                    "monitor employee", "monitoring employees", "monitor employees",
                    "track employee", "tracking employee", "track employees", "tracking employees",
                    "productivity tracking", "staff activity", "team activity", "check my employees' activities",
                    "check employees activities", "activities of employees", "employee activity tracking application"
                ],
                "patterns": [
                    r'\b(?:monitor|check|track|view)\s+(?:my\s+)?(?:employees?\'?|staff|team)\s*(?:activities|activity|productivity|work|time)\b',
                    r'\bemployee\s+activity\s+tracking\b',
                    r'\bactivity\s+tracking\b',
                    r'\btrack\s+employees?\b',
                    r'\bmonitor\s+employees?\b',
                ]
            },
            "HRMS and Payroll": {
                "canonical": "HRMS and Payroll",
                "aliases": [
                    "hrms and payroll", "hrms", "payroll", "human resource management",
                    "hr software", "leave management", "attendance tracking", "managing your team"
                ],
                "patterns": [
                    r'\bhrms(?:\s+and\s+payroll)?\b',
                    r'\bpayroll(?:\s+application|\s+software)?\b',
                    r'\bhuman\s+resources?\b',
                ]
            },
            "ERP Software": {
                "canonical": "ERP Software",
                "aliases": [
                    "erp software", "erp", "enterprise resource planning",
                    "inventory management", "billing software", "custom erp"
                ],
                "patterns": [
                    r'\berp(?:\s+software|\s+system|\s+platform)?\b',
                    r'\benterprise\s+resource\s+planning\b',
                ]
            },
            "Project Management": {
                "canonical": "Project Management",
                "aliases": [
                    "project management", "project management tool", "task management",
                    "track tasks", "manage deliverables"
                ],
                "patterns": [
                    r'\bproject\s+management\b',
                    r'\btask\s+management\b',
                ]
            },
            "CRM Platform": {
                "canonical": "CRM Platform",
                "aliases": [
                    "crm platform", "crm", "customer relationship management",
                    "sales pipeline", "lead management", "crm software"
                ],
                "patterns": [
                    r'\bcrm(?:\s+platform|\s+software|\s+system)?\b',
                    r'\bcustomer\s+relationship\s+management\b',
                ]
            },
            "Survey Platform": {
                "canonical": "Survey Platform",
                "aliases": [
                    "survey platform", "survey tool", "surveys", "customer feedback"
                ],
                "patterns": [
                    r'\bsurvey(?:\s+platform|\s+tool)?\b',
                ]
            },
            "AI Voice Agent": {
                "canonical": "AI Voice Agent",
                "aliases": [
                    "ai voice agent", "voice agent", "voice agents", "ai voice",
                    "voice bot", "call center automation", "phone agent"
                ],
                "patterns": [
                    r'\b(?:ai\s+)?voice\s+agents?\b',
                    r'\bcall\s+center\s+automation\b',
                ]
            },
            "Galaxy Chat": {
                "canonical": "Galaxy Chat",
                "aliases": [
                    "galaxy chat", "galaxy", "chat solution", "chat solutions",
                    "chatbot", "chatbots"
                ],
                "patterns": [
                    r'\bgalaxy(?:\s+chat)?\b',
                    r'\bchat\s+solutions?\b',
                    r'\bchatbots?\b',
                ]
            },
            "Custom Software": {
                "canonical": "Custom Software",
                "aliases": [
                    "custom software", "custom software development",
                    "website development", "websites", "web application"
                ],
                "patterns": [
                    r'\bcustom\s+software\b',
                    r'\bwebsites?(?:\s+development)?\b',
                ]
            }
        }

    def detect_topic_from_text(self, text: str, organization_id: int = 1) -> Optional[str]:
        """
        Identifies a specific product topic from text using strict boundary matching.
        Returns None if text is generic or mentions 3+ products (a menu listing).
        """
        if not text:
            return None
        txt_lower = text.lower().strip()

        # Check for multiple products mentioned (menu/catalog listing)
        catalog = self.get_organization_product_catalog(organization_id)
        matched_products = set()

        # Specific regex pattern matching first (highest precision)
        for prod_key, data in catalog.items():
            for pat in data.get("patterns", []):
                if re.search(pat, txt_lower, re.IGNORECASE):
                    matched_products.add(data["canonical"])
                    break

        # Check alias list with word boundaries
        if not matched_products:
            for prod_key, data in catalog.items():
                for alias in data.get("aliases", []):
                    # Ensure word boundary for short abbreviations like CRM/ERP
                    pattern = rf'\b{re.escape(alias)}\b'
                    if re.search(pattern, txt_lower, re.IGNORECASE):
                        matched_products.add(data["canonical"])
                        break

        # If 3 or more products are mentioned in one utterance, it's a general menu presentation
        if len(matched_products) >= 3:
            return None

        # If exactly one product matched, return it
        if len(matched_products) == 1:
            return list(matched_products)[0]

        # If 2 matched, prioritize the more specific one if one is a substring/subconcept
        if len(matched_products) == 2:
            # e.g., if HRMS and Employee Activity Tracking both matched, pick based on exact phrasing
            for prod_name in matched_products:
                if prod_name == "Employee Activity Tracking" and any(k in txt_lower for k in ["activit", "tracking", "monitor"]):
                    return "Employee Activity Tracking"
            return list(matched_products)[0]

        return None

    def detect_topic_from_ai_response(self, response_text: str, organization_id: int = 1) -> Optional[str]:
        """
        Detects if AI specifically recommended or introduced a single product.
        Strictly ignores general menu listings (e.g. Turn 5: "We offer CRM, HRMS, ERP...").
        """
        if not response_text:
            return None
        resp_lower = response_text.lower().strip()

        # Check if response is a general menu/catalog overview
        catalog = self.get_organization_product_catalog(organization_id)
        prods_found = set()
        for prod_key, data in catalog.items():
            for alias in data.get("aliases", []):
                if re.search(rf'\b{re.escape(alias)}\b', resp_lower, re.IGNORECASE):
                    prods_found.add(data["canonical"])
                    break

        if len(prods_found) >= 3:
            # Menu overview - do not set active topic to any of them!
            return None

        # Check for explicit recommendation patterns for a single product
        rec_patterns = [
            (r'(?:our\s+)?employee\s+activity\s+tracking(?:\s+application|\s+tool|\s+solution)?\s+is\s+(?:the\s+ideal|great|recommended|best)', "Employee Activity Tracking"),
            (r'(?:for\s+tracking\s+team\s+activity|for\s+monitoring).*?(?:employee\s+activity\s+tracking)', "Employee Activity Tracking"),
            (r'recommend(?:\s+our)?\s+employee\s+activity\s+tracking', "Employee Activity Tracking"),
            (r'(?:our\s+)?hrms(?:\s+and\s+payroll)?(?:\s+application)?\s+is\s+great', "HRMS and Payroll"),
            (r'(?:our\s+)?project\s+management\s+tool\s+helps', "Project Management"),
            (r'(?:our\s+)?crm(?:\s+platform)?\s+is\s+great', "CRM Platform"),
            (r'(?:our\s+)?galaxy\s+chat\s+lets', "Galaxy Chat"),
            (r'(?:our\s+)?ai\s+voice\s+agents?\s+handle', "AI Voice Agent"),
        ]
        for pat, canonical in rec_patterns:
            if re.search(pat, resp_lower, re.IGNORECASE):
                return canonical

        if len(prods_found) == 1:
            return list(prods_found)[0]

        return None

    def detect_topic_change(self, text: str, current_topic: Optional[str], organization_id: int = 1) -> Tuple[Optional[str], bool]:
        """
        Detects if caller explicitly requested a topic change (e.g., "Now tell me about CRM").
        Returns (new_topic, is_changed).
        """
        if not text:
            return current_topic, False

        txt_lower = text.lower().strip()

        # Presence checks and continuations NEVER change topic
        presence_phrases = [
            "hello", "hello?", "hi", "hey", "are you there", "are you there?",
            "can you hear me", "can you hear me?", "am i audible", "hear me",
            "continue", "continue.", "what were we discussing", "where were we",
            "what was our discussion about", "tell me more", "what are the features",
            "what are features", "how much does it cost", "how much is it", "pricing",
            "this...", "this", "yes", "sure", "okay", "ok"
        ]
        if txt_lower in presence_phrases or any(txt_lower.startswith(p) for p in ["hello", "are you there", "can you hear"]):
            return current_topic, False

        # Explicit topic switch triggers
        switch_indicators = [
            r'\b(?:now\s+)?(?:tell\s+me|explain|what\s+about|switch\s+to|how\s+about)\s+(?:about\s+)?(crm|erp|hrms|payroll|galaxy\s+chat|voice\s+agent|employee\s+activity\s+tracking|project\s+management)\b',
            r'\b(?:instead\s+of\s+that|leave\s+that|let\'?s\s+talk\s+about|i\s+want\s+to\s+know\s+about|discussing|talking\s+about|interested\s+in)\s+(?:about\s+)?(crm|erp|hrms|payroll|galaxy\s+chat|voice\s+agent|employee\s+activity\s+tracking|project\s+management)\b',
        ]
        for pat in switch_indicators:
            m = re.search(pat, txt_lower, re.IGNORECASE)
            if m:
                target_raw = m.group(1).lower()
                detected = self.detect_topic_from_text(target_raw, organization_id)
                if detected and detected != current_topic:
                    return detected, True

        # Check if utterance mentions a distinct new product (e.g. "Do you have ERP?", "We are discussing ERP software")
        new_topic = self.detect_topic_from_text(text, organization_id)
        if new_topic and new_topic != current_topic:
            is_comparison = any(w in txt_lower for w in ["compare", "difference between", "versus", " vs "])
            if not is_comparison:
                return new_topic, True

        return current_topic, False

    def _extract_entities_from_text(self, ctx: ConversationContext, text: str, organization_id: int = 1) -> None:
        """Extract and retain mentioned products, person names, and requirements without clearing prior entities."""
        if not text:
            return
        txt_lower = text.lower().strip()
        catalog = self.get_organization_product_catalog(organization_id)
        prods = ctx.entities.setdefault("products", [])
        for _, data in catalog.items():
            matched = any(re.search(pat, txt_lower, re.IGNORECASE) for pat in data.get("patterns", []))
            if not matched:
                matched = any(re.search(rf'\b{re.escape(alias)}\b', txt_lower, re.IGNORECASE) for alias in data.get("aliases", []))
            if matched and data["canonical"] not in prods:
                prods.append(data["canonical"])

        # Capture person/entity queries like "Do you have Praveen?", "Is Dr. Arun available?"
        person_m = re.search(
            r'\b(?:[Dd]o\s+you\s+have|[Ii]s|[Aa]bout|[Ss]peak\s+(?:with|to)|[Tt]alk\s+(?:with|to)|[Mm]eet)\s+(?:[Dd]r\.?\s+)?([A-Z][a-z]{2,20})\b',
            text.strip(),
        )
        if person_m:
            cand = person_m.group(1).strip()
            if cand.lower() not in {"any", "some", "more", "that", "this", "there", "here", "demo", "features", "pricing", "custom", "voice", "galaxy", "crm", "erp", "hrms"}:
                people = ctx.entities.setdefault("people", [])
                if cand not in people:
                    people.append(cand)

        if any(w in txt_lower for w in ("product", "products", "service", "services", "solution", "solutions", "features", "pricing", "cost")):
            if not ctx.conversation_goal:
                ctx.conversation_goal = "PRODUCT_INQUIRY"
            if len(text.strip()) >= 6 and text.strip() not in ctx.customer_requirements:
                ctx.customer_requirements.append(text.strip())
                if len(ctx.customer_requirements) > 10:
                    ctx.customer_requirements = ctx.customer_requirements[-10:]

    def resolve_followup_context(
        self,
        call_id: str,
        text: str,
        session_id: Optional[str] = None,
        organization_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Resolve short or elliptical follow-up turns (e.g. 'What features are available?', 'What is the pricing?',
        'Can I get a demo?', 'Do you have Praveen?') against active/previous topic & entities.
        """
        ctx = self.get_context(call_id, session_id=session_id, organization_id=organization_id)
        raw = (text or "").strip()
        txt_lower = raw.lower()
        prods_list = ctx.entities.get("products") or []
        topic = ctx.active_topic or ctx.previous_topic or (
            prods_list[-1] if len(prods_list) == 1 else None
        )
        explicit_in_utterance = self.detect_topic_from_text(raw, ctx.organization_id)

        followup_markers = (
            "feature", "features", "pricing", "price", "cost", "fee", "rate", "charges",
            "demo", "trial", "tell me more", "more details", "details", "how much", "how does it",
            "how it works", "what about", "available", "support", "do you have", "is that", "that",
            "it", "this", "benefits", "advantage", "விலை", "எவ்வளவு", "விவரம்", "டெமோ", "features", "சொல்லுங்க",
        )
        is_short_turn = len(raw.split()) <= 8
        has_marker = any(m in txt_lower for m in followup_markers)
        has_prior_ctx = bool(topic or ctx.last_ai_response or ctx.last_user_message or ctx.conversation_goal)

        is_followup = bool(has_prior_ctx and not explicit_in_utterance and (has_marker or is_short_turn))
        if not is_followup:
            return {
                "is_followup": False,
                "resolved_topic": topic or "",
                "resolved_context": "",
                "expanded_rag_query": raw,
                "confidence": 0.0,
            }

        anchor = topic or (
            "Company products and services discussion"
            if (ctx.conversation_goal == "PRODUCT_INQUIRY" or (ctx.last_ai_response and any(w in ctx.last_ai_response.lower() for w in ("offer", "product", "service", "solution"))))
            else (ctx.previous_customer_question or ctx.last_user_message or "ongoing conversation")
        )
        resolved_context = f"{anchor} | last_ai='{(ctx.last_ai_response or '')[:120]}'"
        expanded_rag_query = f"{topic} {raw}" if (topic and topic.lower() not in txt_lower) else raw
        confidence = 0.92 if topic else 0.78

        logger.info(
            f"[FOLLOWUP_DETECTED] call_id={ctx.call_id} previous_topic='{topic or ctx.previous_topic or ''}' "
            f"current_question='{raw}' resolved_context='{resolved_context}' confidence={confidence:.2f}"
        )
        return {
            "is_followup": True,
            "resolved_topic": topic or "",
            "resolved_context": resolved_context,
            "expanded_rag_query": expanded_rag_query,
            "confidence": confidence,
        }

    def process_user_turn(
        self,
        call_id: str,
        text: str,
        intent: Optional[str] = None,
        organization_id: int = 1,
        session: Optional[Any] = None,
        history: Optional[List[Dict[str, str]]] = None,
        language: Optional[str] = None,
    ) -> ConversationContext:
        """
        Updates context upon receiving a customer utterance.
        Preserves active topic, entities, language, and workflow state; never overwrites valid context with empty/None.
        """
        sid = getattr(session, "session_id", None) or getattr(session, "conversation_id", None) or call_id
        ctx = self.get_context(call_id, session_id=sid, organization_id=organization_id)
        txt_lower = (text or "").lower().strip()

        if ctx.last_user_message and ctx.last_user_message.strip() != (text or "").strip():
            ctx.previous_customer_question = ctx.last_user_message
        if text and text.strip():
            ctx.last_user_message = text.strip()
            if not ctx.history or not (ctx.history[-1].get("role") in ("user", "human") and ctx.history[-1].get("text") == text.strip()):
                ctx.history.append({"role": "user", "text": text.strip()})
                ctx.turn_count += 1
        if intent:
            ctx.latest_user_intent = intent
        if language:
            ctx.preferred_language = language
        elif session and getattr(session, "conversation_language", None):
            ctx.preferred_language = getattr(session, "conversation_language")
        ctx.context_timestamp = time.time()

        self._extract_entities_from_text(ctx, text, organization_id)

        # 1. Check for demo / scheduling markers in user text
        demo_triggers = [
            "schedule a demo", "schedule the demo", "schedule demo", "how to schedule the demo",
            "how to schedule demo", "book a demo", "book demo", "want a demo", "get a demo",
            "can i get a demo", "available for a demo", "available for demo", "available today", "available tomorrow"
        ]
        if any(d in txt_lower for d in demo_triggers):
            ctx.conversation_goal = "DEMO_SCHEDULING"
            ctx.is_booking_in_progress = True
            if session:
                session.workflow_mode = "APPOINTMENT_BOOKING"
                session.booking_consent = True

        # 2. Check topic change
        new_topic, is_changed = self.detect_topic_change(text, ctx.active_topic, organization_id)
        if is_changed and new_topic:
            self.log_topic_change(ctx.active_topic, new_topic, trigger=text)
            ctx.previous_topic = ctx.active_topic
            ctx.active_topic = new_topic
            ctx.context_source = "user_topic_change"
        elif not ctx.active_topic:
            # Try to resolve initial topic from user text
            initial_topic = self.detect_topic_from_text(text, organization_id)
            if initial_topic:
                ctx.active_topic = initial_topic
                ctx.context_source = "user_initial_mention"
            elif (intent or "").lower() in ("product_information", "product_inquiry"):
                ctx.active_topic = "product_information"
                ctx.conversation_goal = "PRODUCT_INQUIRY"
                ctx.context_source = "intent_product_inquiry"
            elif history:
                # Check recent user turns in history (do NOT scan menu listings)
                for h in reversed(history):
                    if h.get("role") in ("user", "human"):
                        t_prev = h.get("text", "")
                        cand = self.detect_topic_from_text(t_prev, organization_id)
                        if cand:
                            ctx.active_topic = cand
                            ctx.context_source = "user_history_mention"
                            break

        # Sync with BookingSession if present (never reset non-IDLE workflow_state back to IDLE)
        if session:
            if ctx.active_topic:
                session.current_topic = ctx.active_topic
                session.booking_data["current_topic"] = ctx.active_topic
                session.booking_data["last_discussed_product"] = ctx.active_topic
                if not getattr(session, "service", None) or session.service in ("Product Demo", "None", None):
                    session.service = ctx.active_topic
                    session.booking_data["service"] = ctx.active_topic
            sess_state = getattr(session, "state", None)
            if sess_state and (sess_state != "IDLE" or not ctx.workflow_state):
                ctx.workflow_state = sess_state

        self.log_active_context(ctx)
        return ctx

    def process_ai_turn(
        self,
        call_id: str,
        response_text: str,
        session: Optional[Any] = None,
        turn_id: Optional[Any] = None,
        customer_transcript: Optional[str] = None,
        intent: Optional[str] = None,
        organization_id: Optional[int] = None,
    ) -> ConversationContext:
        """
        Updates context after AI generates a response.
        Persists turn history, detects AI recommendations, pending questions, and logs [CONTEXT_UPDATED].
        """
        sid = getattr(session, "session_id", None) or getattr(session, "conversation_id", None) or call_id
        oid = organization_id if organization_id is not None else getattr(session, "organization_id", None)
        ctx = self.get_context(call_id, session_id=sid, organization_id=oid)
        if response_text and response_text.strip():
            clean_resp = response_text.strip()
            _is_fallback_apology = (
                "not available in our active records" in clean_resp.lower()
                or "brief delay" in clean_resp.lower()
            )
            if not _is_fallback_apology:
                ctx.last_ai_response = clean_resp
                if not ctx.history or not (ctx.history[-1].get("role") in ("model", "assistant") and ctx.history[-1].get("text") == clean_resp):
                    ctx.history.append({"role": "model", "text": clean_resp})
                    ctx.turn_count += 1
        if customer_transcript and not ctx.last_user_message:
            ctx.last_user_message = customer_transcript
        if intent:
            ctx.latest_user_intent = intent
        ctx.context_timestamp = time.time()
        resp_lower = (response_text or "").lower().strip()

        # If AI specifically recommended a single product, and active_topic is not yet locked or customer asked for recommendation
        ai_rec = self.detect_topic_from_ai_response(response_text, ctx.organization_id)
        if ai_rec and (not ctx.active_topic or ctx.active_topic != ai_rec):
            cust_asked_rec = ctx.last_user_message and any(k in ctx.last_user_message.lower() for k in ["recommend", "suggest", "which product", "what product", "check my employees", "activity"])
            if cust_asked_rec or not ctx.active_topic:
                self.log_topic_change(ctx.active_topic, ai_rec, trigger=f"ai_recommendation: {response_text[:80]}")
                ctx.previous_topic = ctx.active_topic
                ctx.active_topic = ai_rec
                ctx.context_source = "ai_recommendation"

        # Capture any listed products in catalog even on multi-product overview responses
        self._extract_entities_from_text(ctx, response_text, ctx.organization_id)

        # Check if AI is scheduling a demo or confirming appointment
        demo_indicators = [
            "schedule your demo", "schedule a demo", "for a demo today", "for your demo",
            "confirm your appointment details for a demo", "demo details", "demo scheduling",
            "book this appointment"
        ]
        if any(d in resp_lower for d in demo_indicators):
            ctx.conversation_goal = "DEMO_SCHEDULING"
            ctx.is_booking_in_progress = True
            if session:
                session.booking_consent = True

        # Extract pending question/clarification
        if "?" in (response_text or ""):
            sentences = [s.strip() for s in re.split(r'[.!?]', response_text) if s.strip()]
            for s in reversed(sentences):
                if len(s) > 10:
                    ctx.pending_clarification = s
                    break

        if session:
            if ctx.active_topic:
                session.current_topic = ctx.active_topic
                session.booking_data["current_topic"] = ctx.active_topic
                session.booking_data["last_discussed_product"] = ctx.active_topic
            sess_state = getattr(session, "state", None)
            if sess_state and (sess_state != "IDLE" or not ctx.workflow_state):
                ctx.workflow_state = sess_state

        self.log_active_context(ctx)
        logger.info(
            f"[CONTEXT_UPDATED] call_id={ctx.call_id} turn_id={turn_id or ctx.turn_count} "
            f"customer_transcript='{(customer_transcript or ctx.last_user_message or '')[:120]}' "
            f"AI_response='{(response_text or '')[:120]}' "
            f"active_topic='{ctx.active_topic}' latest_intent='{ctx.latest_user_intent}'"
        )
        return ctx

    def generate_presence_reassurance_response(
        self,
        call_id: str,
        caller_text: str,
        repeat_count: int = 1,
        organization_name: str = "Aminoid AI",
        language: str = "en",
        session_id: Optional[str] = None,
        organization_id: Optional[int] = None,
    ) -> str:
        """
        Generates contextually accurate presence reassurance or recall response.
        Continues from the active/previous topic or product discussion without restarting the call.
        """
        ctx = self.get_context(call_id, session_id=session_id, organization_id=organization_id)
        topic = ctx.active_topic or ctx.previous_topic
        if not topic and ctx.entities.get("products"):
            topic = ", ".join(ctx.entities["products"][:3]) if len(ctx.entities["products"]) > 1 else ctx.entities["products"][0]
        is_demo = ctx.is_booking_in_progress or ctx.conversation_goal == "DEMO_SCHEDULING"
        txt_lower = (caller_text or "").lower().strip()

        is_recall_query = any(q in txt_lower for q in [
            "what were we discussing", "what was our discussion about", "where were we",
            "what were we talking about", "what are we discussing"
        ])

        if language == "ta":
            if topic:
                if is_demo:
                    return f"ஆமா, நான் இங்கதான் இருக்கேன்! நாம {topic} demo பத்தி பேசிட்டு இருந்தோம். உங்களுக்கு என்ன விவரம் வேணும்?"
                return f"ஆமா, நான் இங்கதான் இருக்கேன்! நாம {topic} பத்தி பேசிட்டு இருந்தோம். உங்களுக்கு என்ன விவரம் வேணும்?"
            if ctx.last_user_message or ctx.history:
                return "ஆமா, நான் கேட்டுட்டு இருக்கேன்! நம்ம பேச்சுல இருந்து தொடர்ந்து சொல்லுங்க."
            return "வணக்கம்! நான் இங்கதான் இருக்கேன். சொல்லுங்க, உங்களுக்கு என்ன உதவி வேணும்?"

        # English responses
        if is_recall_query:
            if topic:
                if is_demo:
                    return f"We were discussing our {topic} solution and your demo scheduling. How would you like to proceed?"
                return f"We were discussing {topic}. What would you like to know?"
            if ctx.conversation_goal == "PRODUCT_INQUIRY":
                return f"We were discussing {organization_name}'s products and solutions. Which one would you like to explore?"
            return f"We were discussing how {organization_name} can assist your business. What would you like to explore?"

        if topic:
            if is_demo:
                if repeat_count == 1:
                    return f"Yes, I'm here! We were discussing our {topic} solution and your demo scheduling. How can I help you?"
                else:
                    return f"I'm still here and listening. We were discussing your {topic} demo."
            else:
                if repeat_count == 1:
                    return f"Yes, I'm right here! We were discussing {topic}. What would you like to know?"
                else:
                    return f"I'm still here with you. Would you like to continue discussing {topic}?"

        if ctx.conversation_goal == "PRODUCT_INQUIRY" or ctx.last_user_message:
            if repeat_count == 1:
                return "Yes, I'm right here and listening! Please go ahead with your question."
            return "I'm still here with you. Please go ahead."

        # Fallback only when no prior turn or topic has occurred
        if repeat_count == 1:
            return "Yes, I'm right here! How can I help?"
        return "I'm still here with you. Please go ahead."

    # ── Targeted Structured Logging (Section 11) ───────────────────

    def log_active_context(self, ctx: ConversationContext):
        logger.info(
            f"\n[ACTIVE_CONVERSATION_CONTEXT]"
            f"\n  call_id={ctx.call_id}"
            f"\n  session_id={ctx.session_id}"
            f"\n  active_topic='{ctx.active_topic}'"
            f"\n  previous_topic='{ctx.previous_topic}'"
            f"\n  latest_user_intent='{ctx.latest_user_intent}'"
            f"\n  conversation_state='{ctx.workflow_state}'"
            f"\n  conversation_goal='{ctx.conversation_goal}'"
            f"\n  is_booking_in_progress={ctx.is_booking_in_progress}"
            f"\n  context_source='{ctx.context_source}'"
            f"\n  context_timestamp={ctx.context_timestamp}"
        )

    def log_context_retrieval(self, ctx: ConversationContext, source: str):
        age = time.time() - ctx.context_timestamp
        logger.info(
            f"\n[CONTEXT_RETRIEVAL]"
            f"\n  call_id={ctx.call_id}"
            f"\n  session_id={ctx.session_id}"
            f"\n  retrieved_topic='{ctx.active_topic}'"
            f"\n  context_age={age:.2f}s"
            f"\n  source='{source}'"
        )

    def log_topic_change(self, prev_topic: Optional[str], new_topic: Optional[str], trigger: str):
        logger.info(
            f"\n[TOPIC_CHANGE]"
            f"\n  previous_topic='{prev_topic}'"
            f"\n  new_topic='{new_topic}'"
            f"\n  trigger_utterance='{trigger}'"
            f"\n  topic_change_detected=True"
        )

    def log_context_validation(self, current_topic: Optional[str], generated_response_topic: Optional[str]):
        is_match = (current_topic == generated_response_topic) or (generated_response_topic is None)
        is_stale = bool(generated_response_topic and current_topic and generated_response_topic != current_topic)
        logger.info(
            f"\n[CONTEXT_VALIDATION]"
            f"\n  current_topic='{current_topic}'"
            f"\n  generated_response_topic='{generated_response_topic}'"
            f"\n  context_match={is_match}"
            f"\n  stale_context_detected={is_stale}"
        )


# Global singleton
context_service = ConversationContextService()
