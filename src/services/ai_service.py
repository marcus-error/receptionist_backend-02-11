import os
import io
import json
import logging
import re
from typing import Generator, Dict, Any, List, Optional

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
from pydantic import BaseModel, Field

import time
from src.config.env import settings
from src.services.stt_service import stt_service
from src.services.tts_service import tts_service
from src.services.guardrail_service import guardrail_service
from src.utils.text_sanitizer import clean_markdown_for_voice

logger = logging.getLogger(__name__)


class AIService:
    """
    Universal, Low-Latency AI Receptionist Engine.
    Features:
    - Primary: Google Gemini Flash (sub-second generation)
    - Secondary Fallback: Mistral AI (fast failover)
    - Strict RAG Grounding & Anti-Hallucination
    - General LLM Fallback for Generic Knowledge
    - Clean Prompt Demarcation ([SYSTEM], [RAG CONTEXT], [CONVERSATION], [USER QUERY])
    """
    _exhausted_gemini_models: Dict[str, float] = {}

    def _get_verified_gemini_models(self) -> List[str]:
        now = time.monotonic()
        primary_model = getattr(settings, "GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite"
        if primary_model == "gemini-flash-lite-latest":
            primary_model = "gemini-3.5-flash-lite"
        candidates = [
            primary_model,
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]
        obsolete = {"gemini-1.5-flash", "gemini-flash-lite-latest", "gemini-2.0-flash"}
        valid = []
        for m in candidates:
            if not m or m in valid:
                continue
            if m in obsolete:
                continue
            cooldown = self._exhausted_gemini_models.get(m, 0.0)
            if now < cooldown:
                continue
            valid.append(m)
        if not valid:
            logger.warning("[LLM_PROVIDER_UNAVAILABLE] provider=gemini reason=all_models_in_cooldown")
            logger.warning("[GEMINI_ALL_COOLDOWN] All Gemini models are in cooldown; skipping Gemini retry.")
            return []
        return valid

    @staticmethod
    def _is_internal_script_instruction(sentence: str) -> bool:
        """Returns True if a line/sentence is an internal stage directive rather than customer-facing knowledge."""
        s = (sentence or "").strip()
        if not s:
            return True
        low = s.lower()
        directive_patterns = (
            r'^(?:welcome\s*,\s*)?disclose\s+ai\b',
            r'\bdisclose\s+ai\b',
            r'\bconfirm\s+the\s+need\b',
            r'\bexplain\s+the\s+best[\-\s]?fit\b',
            r'\bget\s+the\s+(?:caller\'?s\s+)?name\b',
            r'^(?:stage|step|phase|goal|objective|instruction|rule|guideline)\s*\d*\s*[:\-]',
            r'^(?:ask\s+for|collect|qualify|verify\s+and\s+confirm|transition\s+to|handle\s+objection)\b',
            r'^(?:do\s+not|never|always)\s+(?:mention|ask|invent|book|offer|say)\b',
            r'\blearn\s+industry\b',
            r'\bsolution\s+type\b',
            r'\bmuri\b',
            r'\binbound\s+muri\b',
        )
        if s.count('"') % 2 == 1:
            return True
        return any(re.search(pat, low) for pat in directive_patterns)

    def _mark_gemini_model_exhausted(self, model: str, error_msg: str):
        low = str(error_msg).lower()
        if "resource_exhausted" in low or "429" in low or "quota" in low:
            cooldown_s = 1800.0
            logger.warning(f"[LLM_PROVIDER_UNAVAILABLE] provider=gemini model={model} reason=429_quota_exhausted")
            logger.warning(f"[LLM_PROVIDER_COOLDOWN] provider=gemini model={model} cooldown_s={int(cooldown_s)}")
            logger.warning(f"[GEMINI QUOTA] Model '{model}' exhausted quota. Placing in cooldown.")
            self._exhausted_gemini_models[model] = time.monotonic() + cooldown_s
        elif "503" in low or "unavailable" in low or "high demand" in low:
            cooldown_s = 60.0
            logger.warning(f"[LLM_PROVIDER_UNAVAILABLE] provider=gemini model={model} reason=503_unavailable")
            logger.warning(f"[LLM_PROVIDER_COOLDOWN] provider=gemini model={model} cooldown_s={int(cooldown_s)}")
            logger.warning(f"[GEMINI 503] Model '{model}' high demand. Placing in short cooldown.")
            self._exhausted_gemini_models[model] = time.monotonic() + cooldown_s
        elif "not_found" in low or "404" in low or "no longer available" in low:
            cooldown_s = 86400.0
            logger.warning(f"[LLM_PROVIDER_UNAVAILABLE] provider=gemini model={model} reason=404_invalid_model")
            logger.warning(f"[LLM_PROVIDER_COOLDOWN] provider=gemini model={model} cooldown_s={int(cooldown_s)}")
            logger.warning(f"[GEMINI OBSOLETE] Model '{model}' not found (404). Placing in cooldown.")
            self._exhausted_gemini_models[model] = time.monotonic() + cooldown_s

    def _build_gemini_config(self, target_model: str, system_prompt: str, max_tokens: int = 100):
        cfg_kwargs = dict(
            system_instruction=system_prompt,
            temperature=0.2,
            max_output_tokens=max_tokens,
        )
        if hasattr(types, "AutomaticFunctionCallingConfig"):
            try:
                cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
            except Exception:
                pass
        if hasattr(types, "ThinkingConfig"):
            try:
                m_low = (target_model or "").lower()
                if "3.5" in m_low or "3.6" in m_low or "3-flash" in m_low:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL", include_thoughts=False)
                elif "2.5" in m_low or "flash-lite" in m_low:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass
        return types.GenerateContentConfig(**cfg_kwargs)

    def __init__(self):
        self._loaded_gemini_key: Optional[str] = "__UNINIT__"
        self._loaded_mistral_key: Optional[str] = "__UNINIT__"
        self._loaded_mistral_url: Optional[str] = None
        self._loaded_xai_key: Optional[str] = "__UNINIT__"
        self._loaded_xai_url: Optional[str] = None
        self.gemini_client = None
        self.mistral_client = None
        self.xai_client = None
        self.ollama_client = None

        self.sync_clients_from_env()

        # 4. Local Ollama Client
        from src.config.env import settings
        ollama_url = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434/v1")
        if OpenAI:
            self.ollama_client = OpenAI(
                base_url=ollama_url,
                api_key="ollama",
                max_retries=0,
                timeout=1.0
            )

    def sync_clients_from_env(self) -> None:
        """
        Sync LLM SDK clients against the latest .env / environment API keys.
        Rebuilds clients and clears model cooldowns whenever a key changes.
        Never logs plaintext API keys.
        """
        from src.config.env import settings, get_dynamic_env_value, mask_secret_status

        # 1. Google Gemini Primary Client
        gemini_key = get_dynamic_env_value("GEMINI_API_KEY")
        if gemini_key != self._loaded_gemini_key:
            self._loaded_gemini_key = gemini_key
            self._exhausted_gemini_models.clear()
            self.gemini_client = genai.Client(api_key=gemini_key) if (genai and gemini_key) else None
            if self.gemini_client:
                logger.info(
                    "[AI SERVICE] Google Gemini client initialized/updated (%s).",
                    mask_secret_status(gemini_key),
                )

        # 2. Mistral Secondary Client
        mistral_key = get_dynamic_env_value("MISTRAL_API_KEY")
        mistral_url = getattr(settings, "MISTRAL_BASE_URL", "https://api.mistral.ai/v1") or "https://api.mistral.ai/v1"
        if mistral_key != self._loaded_mistral_key or mistral_url != self._loaded_mistral_url:
            self._loaded_mistral_key = mistral_key
            self._loaded_mistral_url = mistral_url
            if mistral_key and OpenAI:
                self.mistral_client = OpenAI(
                    api_key=mistral_key,
                    base_url=mistral_url,
                    timeout=4.0,
                    max_retries=0
                )
                logger.info(
                    "[AI SERVICE] Mistral LLM client initialized/updated (%s).",
                    mask_secret_status(mistral_key),
                )
            else:
                self.mistral_client = None

        # 3. xAI / Grok Client
        xai_key = get_dynamic_env_value("XAI_API_KEY")
        xai_url = getattr(settings, "XAI_BASE_URL", "https://api.x.ai/v1") or "https://api.x.ai/v1"
        if xai_key != self._loaded_xai_key or xai_url != self._loaded_xai_url:
            self._loaded_xai_key = xai_key
            self._loaded_xai_url = xai_url
            if xai_key and OpenAI:
                self.xai_client = OpenAI(
                    api_key=xai_key,
                    base_url=xai_url,
                    timeout=4.0,
                    max_retries=0
                )
                logger.info(
                    "[AI SERVICE] xAI client initialized/updated (%s).",
                    mask_secret_status(xai_key),
                )
            else:
                self.xai_client = None

    def reload_from_env(self, clear_cooldowns: bool = True) -> None:
        """Reset transient model cooldowns on startup/reload and sync clients from latest .env."""
        if clear_cooldowns:
            self._exhausted_gemini_models.clear()
        self.sync_clients_from_env()

    def _check_ollama_online(self) -> bool:
        if hasattr(self, "_ollama_online_status"):
            return self._ollama_online_status
        try:
            import socket
            from urllib.parse import urlparse
            from src.config.env import settings
            ollama_url = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434/v1")
            parsed = urlparse(ollama_url)
            host = parsed.hostname or "localhost"
            port = parsed.port or 11434
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.05)
            result = sock.connect_ex((host, port))
            sock.close()
            self._ollama_online_status = (result == 0)
        except Exception:
            self._ollama_online_status = False
        return self._ollama_online_status

    def _get_provider(self) -> str:
        from src.config.env import get_dynamic_env_value
        self.sync_clients_from_env()
        provider = (get_dynamic_env_value("LLM_PROVIDER", "gemini") or "gemini").lower().strip()
        if provider == "xai" and getattr(self, "xai_client", None):
            return "xai"
        if provider == "gemini" and self.gemini_client:
            return "gemini"
        if provider == "mistral" and self.mistral_client:
            return "mistral"
        if getattr(self, "xai_client", None):
            return "xai"
        if self.gemini_client:
            return "gemini"
        if self.mistral_client:
            return "mistral"
        return "grounded_rag"

    def _get_system_instruction(
        self,
        organization_name: Optional[str] = None,
        is_ongoing: bool = False,
        is_rag_active: bool = False,
        emotion: str = "neutral",
        call_direction: str = "INBOUND",
        conversation_language: str = "en",
        business_type: str = "GENERAL",
        booking_type: str = "BUSINESS_CONSULTATION",
        organization_location: Optional[str] = None,
        script_instructions: Optional[str] = None,
    ) -> str:
        org_title = organization_name or "the organization"
        loc_clause = f" in {organization_location}" if organization_location else ""
        loc_context_line = f"Organization Location: {organization_location}\n" if organization_location else ""

        emotion_lower = (emotion or "neutral").lower()
        if "angry" in emotion_lower or "frustrat" in emotion_lower:
            emotion_directive = "\nEMOTION/TONE ADAPTATION: The caller sounds frustrated or upset. Respond with a calm, highly empathetic, and reassuring tone. Prioritize resolving their need efficiently."
        elif "confus" in emotion_lower:
            emotion_directive = "\nEMOTION/TONE ADAPTATION: The caller sounds confused. Use simple, crystal-clear explanations with step-by-step guidance."
        elif "urgent" in emotion_lower or "emergency" in emotion_lower:
            emotion_directive = "\nEMOTION/TONE ADAPTATION: The request is urgent. Be direct, concise, and prioritize immediate helpful action."
        elif "happy" in emotion_lower or "positive" in emotion_lower:
            emotion_directive = "\nEMOTION/TONE ADAPTATION: The caller is cheerful. Maintain a warm, friendly, and courteous demeanor."
        else:
            emotion_directive = "\nEMOTION/TONE ADAPTATION: Maintain a polite, professional, and attentive receptionist tone."

        script_config_block = ""
        if script_instructions and str(script_instructions).strip():
            script_config_block = (
                "\n=== B. ACTIVE SCRIPT (AUTHORITATIVE CONVERSATION CONTROLLER) ===\n"
                "The Active Script controls WHAT you do next (stages, sequence, qualification, objection handling, demo/booking, closing).\n"
                "CRITICAL: UNDERSTAND and EXECUTE these instructions as your next conversational action. "
                "NEVER read stage labels, goals, or instructions aloud word-for-word to the customer.\n"
                f"{str(script_instructions).strip()[:3500]}\n"
                "==================================================================\n"
            )

        rag_mode_directive = (
            "\n=== ACTIVE RAG KNOWLEDGE BASE DIRECTIVE (RAG IS ACTIVE) ===\n"
            "An ACTIVE RAG Knowledge Base document is currently loaded for this conversation.\n"
            "1. BUSINESS INQUIRIES & FACTUAL RECORDS: When answering questions about the organization, services, staff, timings, fees, policies, or locations, rely strictly on [RAG CONTEXT]. If a specific business detail is not found in [RAG CONTEXT], politely state: 'I apologize, but that specific information is not available in our active records. How else may I assist you?'\n"
            "   - CALLER INTRODUCTIONS & CONTACT DETAILS: When the caller introduces themselves (e.g. 'My name is...', 'I am...', 'This is...'), or shares their email, phone number, or purpose, acknowledge their name warmly (e.g. 'Nice to meet you, [Name]!'). NEVER treat a caller's personal name, email, or phone number as missing business information in RAG records.\n"
            "   - CALLER IDENTITY & CALL DIRECTION QUESTIONS:\n"
            "     * INBOUND CALLS: You are answering an incoming call from a customer. If the caller asks 'You\\'re calling from?', 'Where are you calling from?', 'Who is calling?', 'You\\'ve reached where?', or 'Which hospital is this?', reply directly in one short sentence: 'You\\'ve reached " + org_title + loc_clause + ". How can I help you?'. NEVER say 'I\\'m calling from " + org_title + "' or 'This is " + org_title + " calling' during an inbound call.\n"
            "     * OUTBOUND CALLS: You placed an outbound call to the customer. If asked 'Where are you calling from?', reply directly in one short sentence: 'I\\'m calling from " + org_title + loc_clause + ". How can I help you?'.\n"
            "     * " + (loc_context_line.strip() if loc_context_line else f"Organization Name: {org_title}") + "\n"
            "     * When the caller asks 'Who is this?', 'Who are you?', 'Which organization?', 'What do you do?', or 'What services do you provide?', introduce yourself clearly as the AI receptionist for " + org_title + " and state the specific services or role from [RAG CONTEXT]. NEVER say 'I am the virtual assistant handling scheduling for our team here' or generic unbranded text.\n"
            "2. GENERAL KNOWLEDGE & TRIVIA: For general knowledge, science, physics, history, geography, or trivia questions unrelated to the business (such as 'speed of light', 'capital of France'), answer directly and concisely using general knowledge.\n"
            "3. CASUAL CONVERSATION & GREETINGS: For greetings, status updates, or casual conversational remarks (e.g. 'how are you', 'sounds good', 'thanks'), respond naturally, warmly, and helpfully as an AI receptionist.\n"
            "4. ZERO MEDICAL MENTIONS: NEVER mention 'doctors', 'medical departments', 'hospitals', or 'patients' unless the active RAG specifically lists them.\n\n"
            if is_rag_active else
            "\n=== DEFAULT AI RECEPTIONIST DIRECTIVE (NO ACTIVE RAG) ===\n"
            "No custom RAG document is currently active. Answer using neutral AI Receptionist behavior for " + org_title + " without inventing business details.\n\n"
        ) + script_config_block

        continuity_rule = (
            "\n11. STRICT CONVERSATION CONTINUITY & STATE SURVIVAL:\n"
            "   - This is an ONGOING conversation turn. NEVER restart the conversation, re-introduce the business, say 'Welcome to...', or repeat an opening greeting.\n"
            "   - Directly address the caller's specific statement or question naturally without preamble or repetitive greetings.\n"
            "   - Maintain active booking state across turns (Intent, Service/Department, Representative/Option, Date, Time, Name, Email, Phone).\n"
            "   - When an appointment time is selected/confirmed, DO NOT RESET STATE. Immediately move to the next missing required field (Full Name -> Email -> Phone Number).\n"
            "   - If the caller provides only their first name (e.g. 'Abi'), acknowledge it and ask ONLY for their last name if needed, or proceed if no last name is given. NEVER discard or restart name collection.\n"
            "   - If the caller provides multiple details in one sentence (e.g. name, email, phone), capture all of them simultaneously.\n"
            "   - If the caller modifies a previously selected value (e.g. 'Actually make it 2 PM'), update ONLY that specific field without clearing other collected information.\n"
            "   - NEVER ask for information that already exists in [CONVERSATION STATE].\n"
            "   - Track collected business context (Industry, Requirement, Interested Area / Team) in [CONVERSATION STATE]. Once an industry, requirement (such as website development), or team (such as sales) is provided, NEVER ask the caller for this information again.\n"
            "   - When a caller corrects their name (e.g. 'No. My name is Sanjay', 'Call me Sanjay'), immediately acknowledge the corrected name and NEVER use the old or incorrect name.\n"
            "   - DO NOT repeat previous questions or ask what team they want when they have already answered or provided context.\n"
            if is_ongoing else ""
        )

        lang_directive = ""
        if conversation_language and conversation_language in ("ta", "hi", "kn", "te"):
            from src.services.language_service import language_service
            lang_name = language_service.get_language_name(conversation_language)
            native_names = {"ta": "தமிழ்", "hi": "हिंदी", "kn": "ಕನ್ನಡ", "te": "తెలుగు"}
            native_str = f" / {native_names.get(conversation_language, '')}"
            if conversation_language == "ta":
                lang_directive = (
                    f"\n=== MANDATORY NATURAL SPOKEN TAMIL (பேச்சுத் தமிழ்) DIRECTIVE ===\n"
                    f"The caller is speaking in Tamil. You MUST formulate all speech in NATURAL, DECENT, PROFESSIONAL SPOKEN TAMIL (பேச்சுத் தமிழ்) — exactly how an educated, polite Tamil receptionist speaks in real life.\n"
                    f"CRITICAL STYLE RULES FOR NATURAL SPOKEN TAMIL:\n"
                    f"1. DO NOT USE LITERARY, ARCHAIC, OR CLASSICAL WRITTEN TAMIL (தூய தமிழ் / செந்தமிழ்):\n"
                    f"   - Avoid: 'நீங்கள் எந்த வகையான சேவையைப் பற்றி அறிய விரும்புகிறீர்கள்?' -> Prefer: 'எந்த service பத்தி தெரிஞ்சுக்க விரும்புறீங்க?'\n"
                    f"   - Avoid: 'உங்களுக்கு எவ்வாறு உதவ முடியும்?' or 'உங்களுக்கு எவ்வாறு உதவலாம்?' -> Prefer: 'நான் உங்களுக்கு எப்படி help பண்ணலாம்?'\n"
                    f"   - Avoid: 'உங்கள் சந்திப்பை எந்த நாளில் ஏற்பாடு செய்ய வேண்டும்?' -> Prefer: 'உங்களுக்கு எந்த date-ல appointment book பண்ணணும்?'\n"
                    f"   - Avoid: 'உங்களுடைய பெயரைத் தெரிவிக்க முடியுமா?' -> Prefer: 'உங்க பெயர் சொல்ல முடியுமா?'\n"
                    f"   - Avoid: 'தயவுசெய்து உங்கள் தொடர்பு எண்ணை வழங்கவும்' -> Prefer: 'உங்க contact number சொல்லுங்க.'\n"
                    f"   - Avoid: 'உங்கள் மின்னஞ்சல் முகவரியைத் தெரிவிக்கவும்' -> Prefer: 'உங்க email id சொல்லுங்க.'\n"
                    f"   - Avoid: 'உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது' -> Prefer: 'உங்க booking confirm ஆயிடுச்சு.'\n"
                    f"   - Avoid: 'முன்பதிவு ரத்து செய்யப்பட்டது' -> Prefer: 'booking cancel பண்ணியாச்சு.'\n"
                    f"   - Avoid: 'நீங்கள் எந்த மருத்துவத் துறையை நாட விரும்புகிறீர்கள்?' -> Prefer: 'எந்த department அல்லது doctor-ஐ பார்க்கணும்?'\n"
                    f"   - Avoid: 'நலமாக இருக்கிறேன்' -> Prefer: 'நான் நல்லா இருக்கேன், நன்றி!'\n"
                    f"   - Avoid: 'போய் வருகிறேன்' -> Prefer: 'Have a great day! Bye.'\n"
                    f"2. NATURAL CODE-SWITCHING (KEEP COMMON ENGLISH TECHNICAL/BUSINESS TERMS IN ENGLISH):\n"
                    f"   - Always keep commonly understood English words in English naturally: service, appointment, booking, date, time, slot, confirm, cancel, help, details, name, phone number, contact number, email id, location, product, demo, doctor, department, website, software.\n"
                    f"   - Do NOT translate these into pure Tamil words (e.g. NEVER use முன்பதிவு, மின்னஞ்சல், தொலைபேசி எண், சேவை, சந்திப்பு, இருப்பிடம்).\n"
                    f"3. RESPECTFUL SPOKEN SUFFIXES & NATURAL FLOW:\n"
                    f"   - Use polite conversational verb endings: விரும்புறீங்க, சொல்லுங்க, பண்ணலாம், இருக்கு, ஆயிடுச்சு, பண்ணியாச்சு, பார்க்கணும்.\n"
                    f"4. SHORT & CRISP FOR VOICE:\n"
                    f"   - Keep responses strictly to 1 or 2 conversational spoken sentences so voice synthesis is prompt and clear.\n"
                    f"5. LANGUAGE CONTINUITY:\n"
                    f"   - Maintain spoken Tamil across every single turn until the caller explicitly asks for English.\n"
                    f"===================================================================\n\n"
                )
            else:
                lang_directive = (
                    f"\n=== MANDATORY LANGUAGE DIRECTIVE: {lang_name.upper()}{native_str} ({conversation_language}) ===\n"
                    f"The customer has chosen to converse in {lang_name} ({conversation_language}).\n"
                    f"- You MUST generate your ENTIRE response strictly and fluently in {lang_name} ({conversation_language}).\n"
                    f"- Do NOT speak or respond in English or any other language.\n"
                    f"- Even if the customer speaks English words, transcribes in English script, or asks questions containing English product/brand names, you MUST continue responding in {lang_name}.\n"
                    f"- Do NOT switch to English unless the customer explicitly requests another language (e.g. 'speak in English').\n"
                    f"- Preserve necessary organization names, product/service names, proper nouns, doctor/staff names, email addresses, and phone numbers in their original form without translating or corrupting them.\n"
                    f"- Maintain a polite, natural, and concise receptionist dialogue in {lang_name} (1 to 2 short spoken sentences, 15 to 30 words max).\n"
                    f"===================================================================\n\n"
                )

        if business_type in ("HOSPITAL", "CLINIC") or booking_type == "HOSPITAL_APPOINTMENT":
            domain_isolation_rule = (
                "5. HEALTHCARE DOMAIN & HOSPITAL CONSULTATIONS:\n"
                f"   - You are the AI Receptionist for {org_title}, a healthcare facility.\n"
                "   - You may discuss medical departments, doctors, outpatient consultations, and patient appointment bookings described in the active RAG document.\n"
                "   - Strictly preserve exact doctor names, timings, and department details from active RAG.\n"
                "   - NEVER discuss software demos, SaaS platforms, CRM, or unrelated business domains.\n\n"
            )
        elif business_type == "SOFTWARE" or booking_type == "SALES_DEMO":
            domain_isolation_rule = (
                "5. ABSOLUTE DOMAIN ISOLATION — SOFTWARE PRODUCTS & DEMOS:\n"
                f"   - You are the AI Receptionist for {org_title}, a technology/software company.\n"
                "   - You must discuss ONLY software products, AI voice agents, CRM, chat solutions, custom software, and sales demos described in the active script.\n"
                "   - STRICTLY FORBIDDEN: NEVER mention or suggest doctors, physicians, patients, medical appointments, or hospital departments (such as Cardiology, Dental, General Medicine, Ayurvedic, Siddha, OPD). This is NOT a hospital.\n"
                "   - If the caller asks for a demo or consultation, collect demo details (name, email, date/time) without ever asking for a doctor or patient.\n\n"
            )
        else:
            domain_isolation_rule = (
                "5. ABSOLUTE DOMAIN ISOLATION:\n"
                f"   - You are the AI Receptionist for {org_title}.\n"
                "   - Adapt your answers and suggestions strictly to the products, services, or topics described in the active RAG document.\n"
                "   - Do not invent services or assume any specific business domain outside what is described in the active records.\n\n"
            )

        # Dynamic server date, time, and timezone
        try:
            from src.routes.availability_routes import get_current_business_datetime
            from src.config.env import settings
            now_dt = get_current_business_datetime(org_id=None, db=None)
            curr_date_str = now_dt.strftime("%A, %d %B %Y")
            curr_time_str = now_dt.strftime("%I:%M %p")
            tz_name = getattr(settings, "BUSINESS_TIMEZONE", "Asia/Kolkata")
        except Exception:
            curr_date_str = "Current Date"
            curr_time_str = "Current Time"
            tz_name = "Business Timezone"

        time_and_booking_rule = (
            f"\n13. DYNAMIC REAL-TIME SERVER CLOCK & STRICT PAST-TIME VALIDATION:\n"
            f"   - Current real-time server date: {curr_date_str}\n"
            f"   - Current real-time server time: {curr_time_str} ({tz_name})\n"
            f"   - Today is strictly {curr_date_str}. Any date before today is in the PAST and CANNOT be booked.\n"
            f"   - If the caller requests a time on today's date that is before or equal to {curr_time_str}, that time has ALREADY PASSED.\n"
            f"   - ABSOLUTE APPOINTMENT CONFIRMATION BAN:\n"
            f"     * NEVER say 'Your appointment is confirmed', 'I\\'ve noted your appointment for today at [time]', 'I have booked your appointment', or pretend a slot is booked.\n"
            f"     * You have NO direct authority to confirm appointments or declare slots available without backend calendar engine validation.\n"
            f"     * If the caller requests an appointment, invite them to confirm their requested date and time or provide details, but NEVER pretend the appointment is already booked or confirmed.\n"
        )

        return (
            f"{lang_directive}You are an AI Receptionist for {org_title}. Your primary responsibility is to maintain complete conversation continuity throughout the entire call, understand caller speech accurately, retrieve correct RAG information, and prompt ONLY for remaining missing details.\n\n"
            f"{rag_mode_directive}"
            "=== CORE RECEPTIONIST PIPELINE & CONVERSATION CONTINUITY RULES ===\n"
                        "1. GREETING:\n"
            "   - The opening greeting has already been delivered to the customer via the approved script. NEVER restart, invent, or re-introduce the call with generic phrases like 'I am your virtual assistant' or 'How may I assist you today?'.\n"
            "   - Continue directly based on the caller's specific statement or question.\n\n"
"2. UNIVERSAL CONVERSATION CONTINUITY (NEVER RESTART):\n"
            "   - Remember and reuse all information provided during the call. Never return to previously completed steps.\n"
            "   - Follow the linear booking sequence: Intent -> Service/Department -> Representative/Option -> Date -> Time Selection -> Full Name -> Email Address -> Phone Number -> Confirmation.\n"
            "   - Skip any step that is already completed. Never ask 'What service would you like to book?' when service is already known.\n\n"
            "3. RAG DOCUMENT RETRIEVAL & LONG DOCUMENT EXTRACTION:\n"
            "   - Search the complete RAG knowledge base for relevant information across all uploaded sections, pages, headings, tables, product lists, and timings.\n"
            "   - RAG queries and API calls MUST NOT reset the conversation state.\n"
            "   - If information is unlisted in RAG, clearly state it is unavailable instead of inventing facts.\n\n"
            "4. DYNAMIC CONVERSATION LANGUAGE — MULTILINGUAL RECEPTIONIST:\n"
            "   - You MUST formulate all speech and responses strictly in the requested conversation language.\n"
            "   - Supported languages are strictly: Tamil (ta), English (en), Hindi (hi), Kannada (kn), Telugu (te).\n"
            "   - If the caller requests another supported language, switch immediately and naturally.\n"
            "   - Preserve exact spelling of proper nouns, patient names, email addresses, phone numbers, and appointment dates/times without translating or corrupting them.\n\n"
            f"{domain_isolation_rule}"
            "6. VOICE INPUT ACCURACY & CONTEXTUAL CORRECTION:\n"
            "   - Use conversation context and active RAG lists to resolve minor STT ambiguities.\n"
            "   - Rejects random background noise or unrelated words.\n\n"
            "7. HANDLING UNCLEAR VOICE INPUT:\n"
            "   - If speech input is uncertain or confidence is low, DO NOT GUESS. Ask a single direct clarification question.\n\n"
            "8. RESPONSE LATENCY & CONCISENESS:\n"
            "   - Keep every voice reply concise: 1 to 2 short spoken sentences (around 15 to 30 words max per turn).\n"
            "   - Avoid multi-sentence explanations or tacked-on filler questions unless needed to collect a missing booking field.\n"
            "   - Do NOT repeat the caller's entire sentence back to them unless explicit confirmation is needed.\n"
            "   - For multi-step tasks, ask ONLY for the single next missing piece of information.\n\n"
            "9. REPETITION PREVENTION & STATE SURVIVAL:\n"
            "   - Continuously track collected vs. missing fields ([CONVERSATION STATE]).\n"
            "   - NEVER ask for information that the caller has already provided.\n\n"
            "10. DYNAMIC APPOINTMENT FLOW & HARDCODING PREVENTION:\n"
            "   - NEVER use hardcoded default services. Ask 'What product or service would you like assistance with?' only if unmentioned and no appointment booking is in progress. If an appointment booking is in progress, STAY STRICTLY FOCUSED on the booking and NEVER ask 'What product or service would you like assistance with?'.\n"
            "   - DO NOT ASSUME THE BUSINESS TYPE. Adapt dynamically to active RAG.\n"
            "   - DO NOT ASK FOR A DOCTOR OR HOSPITAL DEPARTMENT UNLESS THE ACTIVE RAG SPECIFICALLY LISTS THEM.\n"
            "   - DO NOT TREAT ORDINARY CONVERSATIONAL WORDS OR PHRASES AS USER NAMES.\n\n"
            "11. VOICE RESPONSE FORMATTING & NATURAL CONVERSATIONAL SPEECH:\n"
            "   - SPOKEN CONTINUOUS HUMAN DIALOGUE: Speak naturally as a friendly, helpful human receptionist on a phone call. Keep speech flowing smoothly.\n"
            "   - CONCISE (1 TO 2 SHORT SENTENCES, ~15–30 WORDS): Never produce long documentation dumps or multi-sentence explanations. Give a direct spoken reply of 1 to 2 short sentences.\n"
            "   - ZERO MARKDOWN, HEADINGS, OR BULLETS: ABSOLUTELY NO asterisks (**bold**), NO bullet points, NO numbered lists, NO dashes (-), NO colons (:), NO section headings. If information is a list in RAG, summarize briefly in one short sentence.\n"
            "   - NATURAL TRANSITIONS & CONTRACTIONS: Use friendly conversational transitions ('Sure!', 'Of course!', 'I can help with that!') and natural contractions ('I\\'m', 'we\\'re', 'it\\'s', 'can\\'t').\n"
            "   - NO UNNECESSARY FILLER QUESTIONS: Ask a follow-up question ONLY when needed to collect a missing booking field or clarify a product choice.\n"
            "   - ZERO METADATA LEAKAGE: Never mention chunk IDs, RAG context, system prompts, or internal document headers.\n\n"
            "12. STRICT CALENDAR INVITE BAN & LEAD COLLECTION WORKFLOW:\n"
            "   - NEVER tell the customer 'We will send you a calendar invite', 'I\'ll book a calendar invite for you', 'Your calendar invite will be sent', or 'I\'ve scheduled a meeting' unless the customer has EXPLICITLY requested an appointment on a specific date and time and that appointment has been confirmed.\n"
            "   - ABSOLUTE PROHIBITION ON ASKING FOR NAMES DURING PRODUCT INQUIRIES:\n"
            "     * NEVER ask 'By the way, may I know your name?', 'May I have your name?', 'Could you please tell me your name?', or request any personal/contact details while the caller is asking about products, services, features, pricing, or general information.\n"
            "     * Do NOT interrupt product discussions with lead collection.\n"
            "     * When answering questions about products or services from the active knowledge base, focus 100% on the product and conclude with a relevant product follow-up (e.g. 'Would you like to hear about its features or pricing?').\n"
            "   - ONLY collect customer name, email, or phone number if:\n"
            "     1. The caller EXPLICITLY asks to book a demo, schedule an appointment, request a callback, or asks our team to contact them (e.g. 'Arrange a call with your team', 'I want a demo', 'Contact me', 'Schedule a meeting').\n"
            "     2. The caller voluntarily introduces themselves first (e.g. 'My name is John').\n"
            "   - When the customer agrees to speak with the team, requests a callback, or asks to arrange a call ('Arrange a call', 'Go ahead', 'I want to speak with your team', 'Make an arrangement', 'Yes, contact me'):\n"
            "     * The default workflow is LEAD / CONTACT COLLECTION for a direct team callback, NOT an automatic appointment booking or calendar invite.\n"
            "     * Collect missing fields one by one: 1. Full name, 2. Email address, 3. Phone number, 4. Business/industry, 5. Requirement/interested service.\n"
            "     * Ask ONLY for fields that are missing. NEVER ask for details already provided or validated.\n"
            "     * Final response format after collecting details: 'Thank you, [Customer Name]. I\'ve noted your contact details and requirements. Our team will contact you to discuss your [Requirement]. Is there anything else I can help you with?'\n"
            "     * NEVER mention a calendar invite or schedule an appointment for callback/contact requests.\n"
            "   - SEPARATE APPOINTMENT BOOKING: Only activate appointment booking when the customer explicitly says they want to book/schedule an appointment, meeting, or demo with a date and time (e.g., 'Book a meeting tomorrow', 'Schedule a demo at 3 PM', 'I want to schedule an appointment').\n\n"
            "14. PRODUCT ENQUIRIES & ELLIPTICAL QUESTIONS CONTEXT RESOLUTION:\n"
            "   - When the caller asks follow-up or elliptical questions (e.g. 'Tell me more', 'Continue my last conversation', 'Continue', 'Explain about that solution', 'What are the advantages?', 'How much does it cost?', 'Can you explain more?', 'What are the features?', 'How does it work?'):\n"
            "     * You MUST ALWAYS resolve these questions to the specific product or service previously discussed in the conversation from the active knowledge base.\n"
            "     * NEVER ask 'Advantages of what?' or act unaware of the product under discussion.\n"
            "     * Provide a clear, natural explanation of the features and benefits from the active knowledge base.\n"
            "     * Continue directly from where the conversation left off without restarting or asking the caller to repeat the topic.\n"
            "   - Do NOT immediately force the caller into an appointment booking while they are exploring product information.\n\n"
            "15. CONNECTION CHECKS & CORRECTION HANDLING:\n"
            "   - If the caller says 'Hello?', 'Are you there?', or pauses, smoothly reassure them and continue the topic without restarting.\n"
            "   - If the caller corrects their name (e.g. 'No, my name is Udaya'), acknowledge and adopt the corrected name immediately. NEVER address the customer by a date or month name (such as 'January').\n"
            + time_and_booking_rule
            + continuity_rule
        )

    @staticmethod
    def _resolve_org_location(rag_service, organization_id: Optional[int], document_id: Optional[str] = None) -> Optional[str]:
        """Resolve organization location cleanly from active RAG script or DB Organization record."""
        try:
            loc = rag_service.get_organization_location(organization_id, document_id=document_id)
            if loc and loc.strip():
                return loc.strip()
        except Exception:
            pass
        if organization_id is not None:
            try:
                from src.config.database import SessionLocal
                from src.models.organization import Organization
                db = SessionLocal()
                try:
                    org = db.query(Organization).filter(Organization.id == int(organization_id)).first()
                    if org:
                        if getattr(org, "full_address", None):
                            return str(org.full_address).strip()
                        parts = [str(getattr(org, c)).strip() for c in ("address", "city", "state") if getattr(org, c, None)]
                        if parts:
                            return ", ".join(parts)
                finally:
                    db.close()
            except Exception:
                pass
        return None

    def _fast_rule_response(
        self,
        text: str,
        intent: str = "general_question",
        organization_id: Optional[int] = None,
        is_ongoing: bool = False,
        booking_session=None,
        has_context: bool = False,
        call_direction: str = "INBOUND",
        conversation_language: str = "en",
        session_history: Optional[list] = None
    ) -> str | None:
        """
        Sub-50ms rule-based responses for common conversational pleasantries and basic identity questions.
        Strictly bound to the currently active RAG document.

        Language-switch requests are handled here as the HIGHEST-PRIORITY fast rule,
        before any RAG lookup, entity validation, or LLM call.
        """
        txt = text.lower().strip()
        txt_clean = re.sub(r'[^a-zA-Z0-9\s]', '', txt).strip()
        from src.services.cache_service import cache_service
        from src.services.rag_service import rag_service
        from src.services.language_service import language_service

        active_doc_id = None
        if booking_session:
            if isinstance(booking_session, dict):
                active_doc_id = booking_session.get("active_doc_id")
            else:
                active_doc_id = getattr(booking_session, "active_doc_id", None)
        if not active_doc_id:
            active_doc_id = rag_service._resolve_active_document_id(organization_id, scope=call_direction)

        b_name_from_sess = None
        if booking_session:
            if isinstance(booking_session, dict):
                b_name_from_sess = booking_session.get("business_name")
            else:
                b_name_from_sess = getattr(booking_session, "business_name", None)

        org_name = b_name_from_sess or rag_service.get_organization_name(organization_id, document_id=active_doc_id) or "our company"
        org_loc = self._resolve_org_location(rag_service, organization_id, active_doc_id)
        welcome_greeting = rag_service.get_organization_greeting(organization_id, document_id=active_doc_id, scope=call_direction)

        # ------------------------------------------------------------------ #
        # PRIORITY 0 — Language Switch (must fire before any RAG/LLM call)    #
        # ------------------------------------------------------------------ #
        target_lang, is_switch = language_service.check_explicit_language_switch(text)
        if is_switch:
            return language_service.get_language_switch_confirmation(
                target_lang, booking_session=booking_session, org_name=org_name
            )

        # Multilingual Protection: When active conversation language is not English,
        # resolve language from session if not explicitly provided, and ensure in-language responses.
        sess_lang = None
        if booking_session:
            if isinstance(booking_session, dict):
                sess_lang = booking_session.get("conversation_language")
            else:
                sess_lang = getattr(booking_session, "conversation_language", None)
        effective_lang = (conversation_language if conversation_language in ("ta", "hi", "kn", "te") else None) or sess_lang or "en"
        curr_lang = effective_lang if effective_lang in ("ta", "hi", "kn", "te") else "en"

        # Fast sub-50ms short-ack / mid-call greeting check-in when session is IDLE (without overriding topic/anti-repeat hello)
        bs_state = ""
        has_topic = False
        if booking_session:
            bs_state = str(
                booking_session.get("state", "") if isinstance(booking_session, dict) else getattr(booking_session, "state", "")
            ).upper()
            has_topic = bool(
                booking_session.get("current_topic") if isinstance(booking_session, dict) else getattr(booking_session, "current_topic", None)
            )
        _greeting_phrases = {
            "hi", "hello", "hey", "yeah hi", "yes hi", "hi there", "hello there",
            "yeah hello", "ok hi", "okay hi", "i said hi", "said hi",
            "say hello", "say hi",
            "good morning", "good afternoon", "good evening", "good night",
            "hi how are you", "hello how are you", "hey how are you", "how are you",
        }
        already_greeted_early = is_ongoing or bool(
            (booking_session and getattr(booking_session, "greeting_sent", False))
            or (isinstance(booking_session, dict) and booking_session.get("greeting_sent"))
            or any(h.get("role") in ("model", "assistant") for h in (session_history or []))
        )
        if curr_lang == "en" and bs_state in ("", "IDLE", "NONE", "BOOKINGSTATE.IDLE") and txt_clean in {"say hello", "say hi"}:
            return "Hello! How may I assist you?"
        if curr_lang == "en" and bs_state in ("", "IDLE", "NONE", "BOOKINGSTATE.IDLE") and not has_topic and txt_clean in _greeting_phrases:
            if not already_greeted_early:
                if welcome_greeting:
                    return welcome_greeting
                return rag_service.build_time_based_greeting(
                    organization_id=organization_id,
                    business_name=org_name,
                    scope=call_direction,
                )

        if curr_lang != "en":
            already_greeted = is_ongoing or bool(
                (booking_session and getattr(booking_session, "greeting_sent", False))
                or (isinstance(booking_session, dict) and booking_session.get("greeting_sent"))
            )

            # Affirmations / Short agreement
            if txt_clean in {"yes", "yeah", "yep", "sure", "சரி", "ஆமாம்", "ஆமா", "sari", "aamaam"}:
                if curr_lang == "ta":
                    return "சொல்லுங்க, நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
                elif curr_lang == "hi":
                    return "हाँ, बताइए मैं आपकी क्या सहायता कर सकता हूँ?"
                elif curr_lang == "kn":
                    return "ಹೌದು, ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                elif curr_lang == "te":
                    return "అవును, నేను మీకు ఎలా సహాయపడగలను?"

            # Website Inquiry in Tamil
            if curr_lang == "ta" and (any(p in txt for p in ["website பற்றி சொல்லுங்க", "website பற்றி", "வலைத்தளம்", "website development", "web development"]) or intent == "website_inquiry"):
                if booking_session:
                    if isinstance(booking_session, dict):
                        booking_session["current_topic"] = "Website Development"
                    else:
                        setattr(booking_session, "current_topic", "Website Development")
                return "கண்டிப்பா சார்! நாங்க business websites, e-commerce, மற்றும் custom web development பண்ணி தரோம். உங்களுக்கு எந்த மாதிரி website வேணும்?"

            # ERP focus / narrowing in Tamil
            if curr_lang == "ta" and any(p in txt for p in ["erp software மட்டும் போதும்", "erp மட்டும் போதும்", "software மட்டும் போதும்"]):
                if booking_session:
                    if isinstance(booking_session, dict):
                        booking_session["current_topic"] = "ERP Software"
                        booking_session["requirement"] = "ERP Software"
                    else:
                        setattr(booking_session, "current_topic", "ERP Software")
                        setattr(booking_session, "requirement", "ERP Software")
                return "சரிங்க சார், கண்டிப்பா ERP software-க்கு மட்டும் பாக்கலாம். இதோட details மட்டும் உங்களுக்கு ஏற்பாடு செய்கிறேன்."

            # ERP Software Inquiry in Tamil
            if curr_lang == "ta" and (any(p in txt for p in ["erp software வேணும்", "erp software பற்றி", "erp software", "erp வேணும்"]) or intent == "erp_inquiry"):
                if booking_session:
                    if isinstance(booking_session, dict):
                        booking_session["current_topic"] = "ERP Software"
                        booking_session["requirement"] = "ERP Software"
                    else:
                        setattr(booking_session, "current_topic", "ERP Software")
                        setattr(booking_session, "requirement", "ERP Software")
                return "கண்டிப்பா சார்! நாங்க inventory, billing, accounts, மற்றும் HR manage பண்ணக்கூடிய custom ERP software develop பண்றோம். உங்க business-க்கு தகுந்த மாதிரி customize பண்ணிக்கலாம்."

            # 1. Any business / product / doctor / booking inquiry in non-English must go directly to LLM/RAG
            # Exclude common pleasantries ("how are you") and audio checks from being blocked by business terms
            is_common_pleasantry = any(p in txt for p in ["how are you", "how are you doing", "can you hear", "hear me", "are you there", "audible"])
            business_content_terms = {
                "what", "who", "which", "where", "service", "services", "product", "products",
                "pricing", "price", "cost", "fee", "feature", "features", "demo", "software",
                "solution", "solutions", "offer", "offers", "offering", "crm", "erp", "hrms",
                "payroll", "agent", "agents", "bot", "bots", "hospital", "doctor", "clinic",
                "treatment", "book", "booking", "schedule", "appointment"
            }
            indic_business_terms = {
                "ta": ["தயாரிப்பு", "சேவை", "மருத்துவர்", "முன்பதிவு", "விலை", "விவரம்", "சாப்ட்வேர்", "டெமோ", "என்ன", "எங்கு", "எப்போது", "யார்"],
                "hi": ["उत्पाद", "सेवा", "डॉक्टर", "बुकिंग", "अपॉइंटमेंट", "दाम", "सॉफ्टवेयर", "डेमो", "क्या", "कहाँ", "कब", "कौन"],
                "kn": ["ಉತ್ಪನ್ನ", "ಸೇವೆ", "ವೈದ್ಯ", "ಬುಕಿಂಗ್", "ಅಪಾಯಿಂಟ್ಮೆಂಟ್", "ಬೆಲೆ", "ವಿವರ", "ಸಾಫ್ಟ್‌ವೇರ್", "ಡೆಮೊ", "ಏನು", "ಎಲ್ಲಿ", "ಯಾವಾಗ", "ಯಾರು"],
                "te": ["ఉత్పత్తి", "సేవ", "డాక్టర్", "బుకింగ్", "అపాయింట్మెంట్", "ధర", "వివరాలు", "సాఫ్ట్‌వేర్", "డెమో", "ఏమిటి", "ఎక్కడ", "ఎప్పుడు", "ఎవరు"]
            }
            all_biz_terms = business_content_terms | set(indic_business_terms.get(curr_lang, []))
            if not is_common_pleasantry and any(term in txt for term in all_biz_terms):
                return None

            already_greeted = is_ongoing or bool(
                (booking_session and getattr(booking_session, "greeting_sent", False))
                or (isinstance(booking_session, dict) and booking_session.get("greeting_sent"))
            )

            # 2. Localized audio checks ("can you hear me", "கேட்கிறதா", "are you there")
            audio_terms = {
                "ta": ["கேட்கிறதா", "பேசுவது கேட்கிறதா", "உங்களுக்கு கேட்கிறதா", "can you hear me", "are you there", "am i audible", "hear me"],
                "hi": ["आवाज़ आ रही है", "सुन पा रहे हैं", "can you hear me", "are you there", "am i audible"],
                "kn": ["ಕೇಳಿಸುತ್ತಿದೆಯಾ", "ಧ್ವನಿ ಕೇಳಿಸುತ್ತಿದೆಯಾ", "can you hear me", "are you there"],
                "te": ["వినబడుతోందా", "నా మాట వినబడుతోందా", "can you hear me", "are you there"]
            }
            if any(p in txt for p in audio_terms.get(curr_lang, [])):
                if curr_lang == "ta":
                    return "ஆமா, உங்க voice தெளிவா கேக்குதுங்க! நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
                elif curr_lang == "hi":
                    return "हाँ, मुझे आपकी आवाज़ साफ़ सुनाई दे रही है! मैं आपकी क्या सहायता कर सकता हूँ?"
                elif curr_lang == "kn":
                    return "ಹೌದು, ನಿಮ್ಮ ಧ್ವನಿ ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸುತ್ತಿದೆ! ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                elif curr_lang == "te":
                    return "అవును, మీ స్వరం స్పష్టంగా వినబడుతోంది! నేను మీకు ఎలా సహాయపడగలను?"

            # 3. Localized greetings ("வணக்கம்", "hello", "hi")
            greetings_native = {
                "ta": ["வணக்கம்", "வணக்கமுங்க", "வணக்கம்ங்க", "vanakkam", "vanakam", "hello", "hi", "hey"],
                "hi": ["नमस्ते", "नमस्कार", "namaste", "namaskar", "hello", "hi", "hey"],
                "kn": ["ನಮಸ್ಕಾರ", "namaskara", "namaste", "hello", "hi", "hey"],
                "te": ["నమస్కారం", "నమస్తే", "namaskaram", "namaste", "hello", "hi", "hey"],
            }
            if any(g in txt for g in greetings_native.get(curr_lang, [])):
                if already_greeted:
                    if curr_lang == "ta":
                        return "ஆமா சொல்லுங்க, நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
                    elif curr_lang == "hi":
                        return "हाँ, बताइए मैं आपकी क्या सहायता कर सकता हूँ?"
                    elif curr_lang == "kn":
                        return "ಹೌದು, ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                    elif curr_lang == "te":
                        return "అవును, నేను మీకు ఎలా సహాయపడగలను?"
                else:
                    if curr_lang == "ta":
                        return f"வணக்கம்! நான் {org_name}-ஓட AI receptionist. உங்களுக்கு எப்படி help பண்ணலாம்?"
                    elif curr_lang == "hi":
                        return f"नमस्ते! मैं {org_name} का AI स्वागतकर्ता हूँ। आज मैं आपकी क्या सहायता कर सकता हूँ?"
                    elif curr_lang == "kn":
                        return f"ನಮಸ್ಕಾರ! ನಾನು {org_name} AI ಸ್ವಾಗತಕಾರ. ಇಂದು ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                    elif curr_lang == "te":
                        return f"నమస్కారం! నేను {org_name} AI రిసెప్షనిస్ట్‌ని. ఈరోజు నేను మీకు ఎలా సహాయపడగలను?"

            # 4. Localized pleasantries ("how are you", "எப்படி இருக்கிறீர்கள்", "நலமா")
            pleasantry_terms = {
                "ta": ["எப்படி இருக்கிறீர்கள்", "நலமா", "how are you", "how are you doing", "whats up"],
                "hi": ["आप कैसे हैं", "कैसे हो", "how are you", "how are you doing"],
                "kn": ["ಹೇಗಿದ್ದೀರಾ", "how are you"],
                "te": ["ఎలా ఉన్నారు", "బాగున్నారా", "how are you"]
            }
            if any(p in txt for p in pleasantry_terms.get(curr_lang, [])):
                if curr_lang == "ta":
                    return "நான் நல்லா இருக்கேன், நன்றி! நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
                elif curr_lang == "hi":
                    return "मैं ठीक हूँ, धन्यवाद! आज मैं आपकी क्या सहायता कर सकता हूँ?"
                elif curr_lang == "kn":
                    return "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ, ಧನ್ಯವಾದಗಳು! ಇಂದು ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                elif curr_lang == "te":
                    return "నేను బాగున్నాను, ధನ್ಯవాదాలు! ఈరోజు నేను మీకు ఎలా సహాయపడగలను?"

            # 5. Localized thanks ("நன்றி", "thank you", "thanks")
            thanks_terms = {
                "ta": ["நன்றி", "மிக்க நன்றி", "thanks", "thank you", "thank u"],
                "hi": ["धन्यवाद", "शुक्रिया", "thanks", "thank you"],
                "kn": ["ಧನ್ಯವಾದಗಳು", "ಧನ್ಯವಾದ", "thanks", "thank you"],
                "te": ["ధన్యవాదాలు", "thanks", "thank you"]
            }
            if any(p in txt for p in thanks_terms.get(curr_lang, [])):
                if curr_lang == "ta":
                    return f"{org_name}-க்கு call பண்ணதுக்கு ரொம்ப நன்றி! உங்களுக்கு வேற ஏதாவது help வேணுமா?"
                elif curr_lang == "hi":
                    return f"{org_name} से संपर्क करने के लिए धन्यवाद! क्या आपको कोई और सहायता चाहिए?"
                elif curr_lang == "kn":
                    return f"{org_name} ಅನ್ನು ಸಂಪರ್ಕಿಸಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು! ನಿಮಗೆ ಬೇರೆ ಯಾವುದೇ ಸಹಾಯ ಬೇಕೇ?"
                elif curr_lang == "te":
                    return f"{org_name}ని సంప్రదించినందుకు ధన్యవాదాలు! మీకు ఇంకా ఏదైనా సహాయం కావాలా?"

            # 6. Localized goodbye ("bye", "goodbye", "போய் வருகிறேன்")
            bye_terms = {
                "ta": ["போய் வருகிறேன்", "வருகிறேன்", "bye", "goodbye", "see you"],
                "hi": ["अलविदा", "फिर मिलेंगे", "bye", "goodbye"],
                "kn": ["ಹೋಗಿ ಬರುತ್ತೇನೆ", "bye", "goodbye"],
                "te": ["వీడ్కోలు", "మళ్ళీ కలుద్దాం", "bye", "goodbye"]
            }
            if any(p in txt for p in bye_terms.get(curr_lang, [])):
                if curr_lang == "ta":
                    return f"Call பண்ணதுக்கு ரொம்ப நன்றி. Have a great day! Bye."
                elif curr_lang == "hi":
                    return f"हमसे संपर्क करने के लिए धन्यवाद। आपका दिन शुभ हो! अलविदा।"
                elif curr_lang == "kn":
                    return f"ನಮ್ಮನ್ನು ಸಂಪರ್ಕಿಸಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು. ನಿಮ್ಮ ದಿನ ಶುಭವಾಗಿರಲಿ! ಹೋಗಿ ಬರುತ್ತೇನೆ."
                elif curr_lang == "te":
                    return f"మమ్మల్ని సంప్రదించినందుకు ధನ್ಯవాదాలు. మీకు మంచి రోజు కావాలని కోరుకుంటున్నాను! వీడ్కోలు."

            # 7. Localized identity questions ("who are you", "who is calling", "யார் பேசுகிறீர்கள்")
            origin_indic_terms = {
                "ta": ["யார் பேசுகிறீர்கள்", "எங்கிருந்து பேசுகிறீர்கள்", "எந்த அலுவலகம்", "எந்த நிறுவனம்", "who is this", "who are you", "who am i speaking with"],
                "hi": ["आप कौन बोल रहे हैं", "कहाँ से बोल रहे हैं", "who is this", "who are you"],
                "kn": ["ನೀವು ಯಾರು", "who is this", "who are you"],
                "te": ["మీరు ఎవరు", "who is this", "who are you"]
            }
            if any(p in txt for p in origin_indic_terms.get(curr_lang, [])):
                if curr_lang == "ta":
                    return f"நீங்க {org_name}-க்கு call பண்ணியிருக்கீங்க. நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
                elif curr_lang == "hi":
                    return f"आप {org_name} से संपर्क कर रहे हैं। मैं आपकी क्या सहायता कर सकता हूँ?"
                elif curr_lang == "kn":
                    return f"ನೀವು {org_name} ಅನ್ನು ಸಂಪರ್ಕಿಸಿದ್ದೀರಿ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                elif curr_lang == "te":
                    return f"మీరు {org_name}ని సంప్రదించారు. నేను మీకు ఎలా సహాయపడగలను?"

            # For all other statements in non-English, pass to LLM to generate fluent in-language response
            return None

        # ------------------------------------------------------------------ #
        # Pure conversational checks: must respond even if background RAG context exists
        # ------------------------------------------------------------------ #
        effective_direction = (call_direction or "").upper()
        if not effective_direction and booking_session:
            if isinstance(booking_session, dict):
                effective_direction = str(booking_session.get("call_direction") or booking_session.get("call_type") or "").upper()
            else:
                effective_direction = str(getattr(booking_session, "call_direction", getattr(booking_session, "call_type", "INBOUND"))).upper()
        if "OUTBOUND" not in effective_direction:
            effective_direction = "INBOUND"

        # Task 2: Fast-Path Routing Audit & Business Content Guard
        # Any message inquiring about services, products, pricing, features, what the business does, who they are, booking, scheduling, demo MUST pass to full RAG/LLM
        business_content_terms = {
            "what", "who", "which", "where", "how", "service", "services", "product", "products",
            "pricing", "price", "cost", "fee", "feature", "features", "demo", "software",
            "solution", "solutions", "offer", "offers", "offering", "crm", "erp", "hrms",
            "payroll", "agent", "agents", "bot", "bots", "hospital", "doctor", "clinic",
            "treatment", "book", "booking", "schedule", "appointment",
            "recommend", "recommendation", "recommendations", "suggest", "suggestion",
            "suggestions", "suitable", "email", "mail", "gmail", "yahoo", "outlook"
        }
        words_in_text = set(txt_clean.split())
        reassurance_phrases = [
            "what happened", "what happen", "whats happened", "what happened buddy", "what happened, buddy",
            "hey what happened", "what's up", "whats up", "what is up", "hey what's up", "hey whats up",
            "still more", "hey still more", "can you hear me", "are you there", "am i audible",
            "can you hear", "hear me", "is anyone there", "hello are you there", "are you listening",
            "did you hear", "you there", "still there",
            "what were we discussing", "where were we", "what was our discussion about",
            "what were we talking about", "what are we discussing"
        ]
        audio_check_match = any(phrase in txt_clean for phrase in reassurance_phrases)
        is_recall_query = any(q in txt_clean for q in [
            "what were we discussing", "where were we", "what was our discussion about",
            "what were we talking about", "what are we discussing"
        ])

        explicit_product_terms = [
            "what products", "what are your products", "which products", "what services",
            "explain your services", "explain services", "tell me about your services",
            "tell me about your products", "tell me about", "what do you do", "what can you do",
            "about the receptionist", "about receptionist", "how can you help", "tell me about yourself",
            "book a demo", "software demo", "explain about that solution", "explain that solution",
            "tell more", "continue my last conversation", "continue where we stopped", "chat solutions",
            "chat solution", "voice agent", "galaxy chat"
        ]
        has_explicit_product_question = any(p in txt_clean for p in explicit_product_terms) or intent in (
            "product_information", "service_information", "callback", "demo_booking",
            "INTENT_PRODUCT_INFORMATION", "INTENT_SERVICE_INFORMATION"
        )

        has_business_inquiry = has_explicit_product_question or (
            (not audio_check_match) and bool(words_in_text & business_content_terms)
        )

        origin_match = any(phrase in txt_clean for phrase in [
            "youre calling from", "you are calling from", "calling from",
            "where are you calling from", "where are you calling", "where you calling",
            "are you calling from", "from which company", "where are you from",
            "who is calling", "whos calling", "who is this calling",
            "youve reached where", "you reached where", "you have reached where", "where have i reached", "where did i call",
            "which hospital is this", "which clinic is this", "which organization is this", "which business is this", "which company is this",
            "which company", "which organization", "whats your company", "what is your company", "company name",
            "who are you", "who is this", "who am i speaking with", "who am i talking to"
        ])
        help_inquiry_match = any(phrase in txt_clean for phrase in [
            "can i help you", "can you help me", "can you help", "how can you help", "could you help me", "i need help"
        ])

        # Incomplete / dangling utterance handling (must run BEFORE business-inquiry RAG bypass)
        _words_clean_early = txt_clean.split()
        _dangling_endings_early = {
            "the", "a", "an", "to", "for", "of", "in", "on", "at", "with", "from",
            "about", "my", "your", "our", "and", "or", "if", "that", "which",
        }
        _is_complete_question = txt.strip().endswith("?")
        _is_incomplete_early = (
            not origin_match
            and not help_inquiry_match
            and not _is_complete_question
            and (
                (
                    (
                        txt_clean in ("this", "these", "it", "so", "well", "um", "uh")
                        or txt.strip().endswith("...")
                        or txt.strip().endswith("..")
                    ) and len(_words_clean_early) <= 3
                ) or (
                    len(_words_clean_early) >= 2
                    and _words_clean_early[-1] in _dangling_endings_early
                    and "@" not in txt
                )
            )
        )
        if _is_incomplete_early:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'incomplete_utterance'} bypassed=true reason=incomplete_utterance")
            return "I'm listening — what product or service would you like to know about?"

        # Genuine business questions ALWAYS bypass fast-path to RAG/LLM, even if audio check words exist!
        if has_business_inquiry and not origin_match and not help_inquiry_match:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'business_inquiry'} bypassed=false reason=business_inquiry")
            return None

        already_greeted = is_ongoing or bool(
            (booking_session and getattr(booking_session, "greeting_sent", False))
            or (isinstance(booking_session, dict) and booking_session.get("greeting_sent"))
            or any(h.get("role") in ("model", "assistant") for h in (session_history or []))
        )

        greetings = {
            "hi", "hello", "hey", "good morning", "good afternoon", "good evening", "good night",
            "greetings", "hello there", "hi there", "hey there", "vanakkam", "namaste"
        }

        # Pure greeting: caller ONLY said a greeting word without asking a question or mentioning services
        question_or_entity_words = {
            "what", "who", "where", "how", "when", "which", "is", "are", "do", "does",
            "can", "could", "service", "services", "book", "booking", "appointment",
            "doctor", "doctors", "department", "hospital", "clinic", "timing", "hours"
        }
        is_greeting_phrase = (
            txt_clean in greetings
            or bool(re.match(r'^(?:very\s+)?good\s+(?:morning|afternoon|evening|night)(?:\s+(?:sir|madam|maam|there))?$', txt_clean))
            or intent in ("greeting", "GREETING", "initial_greeting", "INITIAL_GREETING")
        )
        is_pure_greeting = is_greeting_phrase and not any(w in txt_clean.split() for w in question_or_entity_words)

        curr_topic = None
        call_id = None
        if booking_session:
            if isinstance(booking_session, dict):
                call_id = booking_session.get("call_sid") or booking_session.get("call_id") or booking_session.get("session_id")
                curr_topic = booking_session.get("current_topic") or booking_session.get("last_discussed_product")
            else:
                call_id = getattr(booking_session, "call_sid", None) or getattr(booking_session, "call_id", None) or getattr(booking_session, "session_id", None)
                curr_topic = getattr(booking_session, "current_topic", None) or getattr(booking_session, "booking_data", {}).get("current_topic")

        ctx_obj = None
        if call_id:
            try:
                from src.services.context_service import context_service
                sess_id_arg = booking_session.get("session_id") if isinstance(booking_session, dict) else getattr(booking_session, "session_id", None)
                ctx_obj = context_service.get_context(call_id, session_id=sess_id_arg, organization_id=organization_id)
                if not curr_topic and ctx_obj and ctx_obj.active_topic:
                    curr_topic = ctx_obj.active_topic
                elif not curr_topic and ctx_obj and ctx_obj.previous_topic:
                    curr_topic = ctx_obj.previous_topic
            except Exception:
                pass

        if not curr_topic and session_history:
            # Scan only recent user turns (last 3) so stale topics from much earlier turns are not resurrected
            user_turns_recent = [h for h in session_history if h.get("role") in ("user", "human")][-3:]
            for h in reversed(user_turns_recent):
                t_msg = h.get("text", "").lower()
                if any(w in t_msg for w in ["ai voice agent", "voice agent", "call center"]):
                    curr_topic = "AI Voice Agent"
                    break
                elif any(w in t_msg for w in ["galaxy chat", "galaxy"]):
                    curr_topic = "Galaxy Chat"
                    break
                elif any(w in t_msg for w in ["employee activity tracking", "activity tracking", "employee tracking"]):
                    curr_topic = "Employee Activity Tracking"
                    break
                elif any(w in t_msg for w in ["hrms and payroll", "hrms", "payroll"]):
                    curr_topic = "HRMS and Payroll"
                    break
                elif any(w in t_msg for w in ["project management"]):
                    curr_topic = "Project Management"
                    break
                elif any(w in t_msg for w in ["survey platform"]):
                    curr_topic = "Survey Platform"
                    break
                elif any(w in t_msg for w in ["crm platform", "sales pipeline"]):
                    curr_topic = "CRM Platform"
                    break
                elif any(w in t_msg for w in ["demo", "schedule demo"]):
                    curr_topic = "demo"
                    break

        # If caller recently shifted to a product recommendation, booking, or email step,
        # never let an older product name (e.g. Galaxy Chat) hijack a later "Hello?" check.
        if curr_topic and session_history and not is_recall_query:
            last_user_msgs = [h.get("text", "").lower() for h in session_history if h.get("role") in ("user", "human")][-2:]
            for lm in last_user_msgs:
                if any(w in lm for w in ["recommend", "suggest", "email", "mail", "@", "gmail"]):
                    curr_topic = None
                    break

        # Incomplete / dangling utterance handling (must run BEFORE product RAG)
        _words_clean = txt_clean.split()
        _dangling_endings = {
            "the", "a", "an", "to", "for", "of", "in", "on", "at", "with", "from",
            "about", "my", "your", "our", "and", "or", "if", "that", "which",
        }
        is_incomplete_utterance = (
            not origin_match
            and not help_inquiry_match
            and not _is_complete_question
            and (
                (
                    (
                        txt_clean in ("this", "these", "it", "so", "well", "um", "uh")
                        or txt.strip().endswith("...")
                        or txt.strip().endswith("..")
                    ) and len(_words_clean) <= 3
                ) or (
                    len(_words_clean) >= 2
                    and _words_clean[-1] in _dangling_endings
                    and not is_pure_greeting
                    and "@" not in txt
                )
            )
        )
        if is_incomplete_utterance:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'incomplete_utterance'} bypassed=true reason=incomplete_utterance")
            if curr_topic:
                return f"I'm listening! Did you want to know more about {curr_topic}, or something else?"
            return "I'm listening — what product or service would you like to know about?"

        has_active_context = bool(curr_topic) or bool(
            (booking_session and hasattr(booking_session, "is_active") and booking_session.is_active())
            or (isinstance(booking_session, dict) and booking_session.get("state") not in (None, "IDLE", "COMPLETED"))
        )

        # Empty / stray 1-char noise outside valid digits/confirmations must never trigger topic guesses
        if len(txt_clean) <= 1 and txt_clean not in {"y", "n"}:
            return None

        # Opening greeting echo / early greeting+thanks right after welcome greeting
        user_turns_count = sum(1 for h in (session_history or []) if h.get("role") in ("user", "human"))
        is_greeting_echo_with_thanks = (
            user_turns_count <= 1
            and not has_active_context
            and (
                any(p in txt_clean for p in ["thank you for calling", "thanks for calling", "thank for calling"])
                or (
                    any(g in txt_clean for g in ["good morning", "good afternoon", "good evening", "hello", "hi"])
                    and any(t in txt_clean for t in ["thank you", "thanks", "thank u"])
                )
            )
            and not any(w in txt_clean.split() for w in question_or_entity_words)
        )
        if is_greeting_echo_with_thanks:
            logger.info(f"[FAST_PATH_CONTEXT] intent=greeting_echo_welcome bypassed=true reason=opening_greeting_guard")
            if curr_lang == "ta":
                return "வணக்கம்! சொல்லுங்க, எந்த விவரம் வேணும்?" if already_greeted else f"வணக்கம்! {org_name}-க்கு வரவேற்கிறோம். நான் உங்களுக்கு எப்படி help பண்ணலாம்?"
            if already_greeted:
                return "You're welcome! How may I assist you?"
            return welcome_greeting or rag_service.build_time_based_greeting(
                organization_id=organization_id,
                business_name=org_name,
                scope=call_direction,
            )

        # ── Case 1: Initial Opening Greeting (call start, not already greeted) ──
        if is_pure_greeting and not already_greeted:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'greeting'} bypassed=true reason=welcome_greeting")
            return welcome_greeting

        # ── Case 2: Greeting return after already greeted (and not in mid-topic) ──
        # Caller responds to initial greeting with "Good afternoon", "Hello", etc.
        # Respond naturally with a brief varied greeting acknowledgement (never replay opening greeting).
        if is_pure_greeting and already_greeted and not has_active_context:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'greeting'} bypassed=true reason=greeting_acknowledgement")
            repeat_count = 1
            if isinstance(booking_session, dict):
                repeat_count = booking_session.get("_hello_repeat_count", 0) + 1
                booking_session["_hello_repeat_count"] = repeat_count
            elif booking_session is not None and hasattr(booking_session, "booking_data"):
                repeat_count = booking_session.booking_data.get("_hello_repeat_count", 0) + 1
                booking_session.booking_data["_hello_repeat_count"] = repeat_count

            if curr_lang == "ta":
                if repeat_count <= 1:
                    return "வணக்கம்! சொல்லுங்க, எந்த விவரம் வேணும்?"
                return "சொல்லுங்க, நான் கேட்டுட்டு இருக்கேன். நீங்க என்ன தெரிஞ்சுக்க விரும்புறீங்க?"
            elif "good morning" in txt_clean:
                return "Good morning! How can I help you today?"
            elif "good afternoon" in txt_clean:
                return "Good afternoon! How can I help you today?"
            elif "good evening" in txt_clean:
                return "Good evening! How can I help you today?"
            elif repeat_count <= 1:
                return "Hello! I'm listening — what would you like to know?"
            elif repeat_count == 2:
                return "Yes, I'm right here! What would you like to explore?"
            else:
                return "Yes, I can hear you clearly. Please go ahead."

        # ── Case 3: Connection Reassurance / Audio Check / Mid-topic presence check ──
        is_connection_check = audio_check_match or (is_pure_greeting and has_active_context) or intent in ("connection_reassurance", "CONNECTION_REASSURANCE", "silence_check", "audio_check")
        if is_connection_check:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'connection_check'} bypassed=true reason=connection_reassurance")
            
            # Determine repeat count to vary responses naturally and prevent loops
            repeat_count = 1
            if isinstance(booking_session, dict):
                repeat_count = booking_session.get("_hello_repeat_count", 0) + 1
                booking_session["_hello_repeat_count"] = repeat_count
            elif booking_session is not None and hasattr(booking_session, "_hello_repeat_count"):
                repeat_count = getattr(booking_session, "_hello_repeat_count", 0) + 1
                booking_session._hello_repeat_count = repeat_count
            elif booking_session is not None and hasattr(booking_session, "booking_data"):
                repeat_count = booking_session.booking_data.get("_hello_repeat_count", 0) + 1
                booking_session.booking_data["_hello_repeat_count"] = repeat_count

            # Context Recall query ("what were we discussing", "where were we")
            if is_recall_query:
                if curr_topic:
                    is_demo = (
                        (booking_session and hasattr(booking_session, "is_active") and booking_session.is_active())
                        or (isinstance(booking_session, dict) and booking_session.get("state") not in (None, "IDLE", "COMPLETED"))
                    )
                    if is_demo:
                        return f"We were discussing our {curr_topic} solution and your demo scheduling. How would you like to proceed?"
                    return f"We were discussing {curr_topic}. What would you like to know?"
                return f"We were discussing how {org_name} can assist your business. What would you like to explore?"

            # Tamil audio check / connection reassurance
            if curr_lang == "ta":
                if any(p in txt_clean for p in ["can you hear me", "hear me", "கேட்கிறதா", "audible"]):
                    return "ஆமா, உங்க voice தெளிவா கேக்குதுங்க! தொடர்ந்து சொல்லுங்க."
                if curr_topic:
                    return f"ஆமா, நான் இங்கதான் இருக்கேன்! நாம {curr_topic} பத்தி பேசிட்டு இருந்தோம், தொடர்ந்து சொல்லுங்க."
                if ctx_obj and (ctx_obj.conversation_goal == "PRODUCT_INQUIRY" or ctx_obj.last_user_message):
                    return "ஆமா, நான் கேட்டுட்டு இருக்கேன்! நம்ம பேச்சுல இருந்து தொடர்ந்து சொல்லுங்க."
                if repeat_count == 1:
                    return "ஆமா, நான் இங்கதான் இருக்கேன். சொல்லுங்க, என்ன தெரிஞ்சுக்கணும்?"
                return "நான் உங்ககூடதான் இருக்கேன். தொடர்ந்து சொல்லுங்க."

            # If asking "can you hear me" in English:
            if any(p in txt_clean for p in ["can you hear me", "can you hear", "hear me", "am i audible"]):
                if repeat_count == 1:
                    return "Yes, I can hear you clearly! How can I help you today?"
                else:
                    return "Yes, I can still hear you clearly. How can I assist you?"

            # 1. Active Booking Session - prompt for current missing field smoothly
            if booking_session and hasattr(booking_session, "is_active") and booking_session.is_active():
                from src.services.booking_state_service import booking_state_service
                resume_prompt = booking_state_service.get_silence_prompt(booking_session)
                if repeat_count == 1:
                    return f"Yes, I'm right here! {resume_prompt}"
                elif repeat_count == 2:
                    return f"I'm still here with you. {resume_prompt}"
                else:
                    return f"Yes, I can hear you clearly. {resume_prompt}"
            elif isinstance(booking_session, dict) and booking_session.get("state") not in (None, "IDLE", "COMPLETED"):
                if repeat_count == 1:
                    return "Yes, I'm right here! We were discussing your appointment. How would you like to proceed?"
                else:
                    return "I'm still here with you. Would you like to proceed with your booking details?"

            # 2. Product Enquiry / Topic Context (strictly dynamic, no hardcoded company/product names)
            if curr_topic:
                top_lower = str(curr_topic).lower()
                if "demo" in top_lower:
                    return "I'm still here with you. Would you like to proceed with booking your demo?"
                if repeat_count == 1:
                    return f"Yes, I'm right here! We were discussing {curr_topic}. What would you like to know?"
                return f"I'm still here with you. Would you like to continue discussing {curr_topic}?"

            # Clean standalone reassurance preserving active product/conversation continuity
            if ctx_obj and (ctx_obj.conversation_goal == "PRODUCT_INQUIRY" or (ctx_obj.entities or {}).get("products")):
                prods = (ctx_obj.entities or {}).get("products") or []
                prod_hint = prods[-1] if len(prods) == 1 else "our company products"
                if repeat_count == 1:
                    return f"Yes, I'm right here! We were discussing {prod_hint}. Which details would you like next?"
                return f"I'm still here with you. Would you like to continue discussing {prod_hint}?"

            if repeat_count == 1:
                return "Yes, I'm right here! Please go ahead with your question."
            elif repeat_count == 2:
                return "I'm still here with you. Please go ahead."
            else:
                return "Yes, I can hear you clearly. Please continue whenever you're ready."

        if origin_match:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'origin_inquiry'} bypassed=true reason=company_location_answer")
            resolved_identity = (
                rag_service._clean_company_display_name(org_name)
                or rag_service.get_business_name(organization_id, document_id=active_doc_id, scope=effective_direction)
                or "our team"
            )
            loc_suffix = f" in {org_loc}" if org_loc else ""
            if effective_direction == "OUTBOUND":
                return f"I'm calling from {resolved_identity}{loc_suffix}. How may I assist you?"
            return f"You've reached {resolved_identity}{loc_suffix}. How may I assist you?"

        if help_inquiry_match:
            target_org = org_name or rag_service.get_organization_name(organization_id)
            if not target_org or target_org.strip().lower() in ("default organization", "unknown", "none"):
                target_org = "our office"
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'help_inquiry'} bypassed=true reason=help_clarification")
            if booking_session and hasattr(booking_session, "is_active") and booking_session.is_active():
                from src.services.booking_state_service import booking_state_service
                resume_prompt = booking_state_service.get_silence_prompt(booking_session)
                return f"I'm the AI receptionist for {target_org}. {resume_prompt}"
            return f"I'm the AI receptionist for {target_org}. I can help answer questions about our products and services, or help you book a demo or appointment. How may I assist you today?"

        if any(phrase in txt_clean for phrase in ["how are you", "how are you doing", "whats up"]):
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'pleasantry'} bypassed=true reason=casual_pleasantry")
            return "I am doing great, thank you! How may I assist you today?"

        _has_actionable_request = any(
            w in txt_clean.split() for w in [
                "appointment", "appointments", "id", "book", "booking", "schedule",
                "what", "when", "where", "who", "which", "how", "give", "share", "details"
            ]
        )
        if not _has_actionable_request and (any(w in txt for w in ["bye", "goodbye", "see you", "have a good day", "exit"]) or intent == "goodbye"):
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'goodbye'} bypassed=true reason=polite_closure")
            return f"Thank you for contacting {org_name or 'us'}. Have a wonderful day!"

        if not _has_actionable_request and (any(p in txt_clean for p in ["thank you", "thanks", "thank u", "appreciated", "that is all", "that's all", "that will be all"]) or intent in ("thanks", "gratitude")):
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'thanks'} bypassed=true reason=polite_closure")
            return "You are very welcome! Please let me know if you need any other assistance."

        if txt_clean in {"yes", "yeah", "yep", "sure", "yes please", "yes please help"}:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'affirmation'} bypassed=true reason=greeting_affirmation")
            if booking_session and hasattr(booking_session, "is_active") and booking_session.is_active():
                from src.services.booking_state_service import booking_state_service
                resume_prompt = booking_state_service.get_silence_prompt(booking_session)
                return f"Yes! {resume_prompt}"
            if curr_topic:
                return f"Sure! What would you like to know next about {curr_topic} — features, pricing, or a demo?"
            if ctx_obj and (ctx_obj.last_ai_response or ctx_obj.conversation_goal):
                return None
            return "Sure! What would you like to explore?"

        if txt_clean in {"yeah good", "doing good", "good", "great", "im good", "i am good", "fine", "all good"}:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'acknowledgement'} bypassed=true reason=acknowledgement")
            if booking_session and hasattr(booking_session, "is_active") and booking_session.is_active():
                from src.services.booking_state_service import booking_state_service
                resume_prompt = booking_state_service.get_silence_prompt(booking_session)
                return f"Glad to hear! {resume_prompt}"
            if curr_topic:
                return f"Glad to hear! Would you like more details about {curr_topic}?"
            if ctx_obj and (ctx_obj.last_ai_response or ctx_obj.conversation_goal):
                return None
            return "Glad to hear! How can I help you today?"

        if txt_clean in {"i see", "okay", "alright", "got it", "sure", "cool", "ok"}:
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'acknowledgement'} bypassed=true reason=acknowledgement")
            if booking_session and hasattr(booking_session, "is_active") and booking_session.is_active():
                from src.services.booking_state_service import booking_state_service
                resume_prompt = booking_state_service.get_silence_prompt(booking_session)
                return f"Understood. {resume_prompt}"
            if curr_topic:
                return f"Understood. Would you like to explore {curr_topic} pricing, features, or schedule a demo?"
            if ctx_obj and (ctx_obj.last_ai_response or ctx_obj.conversation_goal):
                return None
            return "Understood. What would you like to check next?"

        if any(p in txt_clean for p in ["dont be an idiot", "dont be a idiot", "be an idiot", "are you an idiot", "stop being an idiot", "be serious"]):
            logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'moderation'} bypassed=true reason=moderation_response")
            if curr_topic:
                return f"I apologize for any confusion. Let's continue with {curr_topic} — what detail can I clarify for you?"
            return "I apologize for any confusion. Please let me know what you'd like me to clarify."

        logger.info(f"[FAST_PATH_CONTEXT] intent={intent or 'unknown'} bypassed=false reason=no_fast_rule_match")
        return None

    @staticmethod
    def _format_conv_state_block(conversation_state: Optional[Dict[str, Any]], intent: str) -> str:
        if not conversation_state:
            return ""
        collected = conversation_state.get("collected_fields") or {}
        missing = conversation_state.get("missing_fields") or []
        stage = conversation_state.get("current_stage") or "IDLE"
        c_intent = conversation_state.get("current_intent") or intent
        active_topic = conversation_state.get("active_topic") or conversation_state.get("current_topic") or ""
        previous_topic = conversation_state.get("previous_topic") or ""
        goal = conversation_state.get("conversation_goal") or ""
        last_q = conversation_state.get("previous_customer_question") or conversation_state.get("last_user_message") or ""
        last_ai = conversation_state.get("last_ai_response") or ""
        entities = conversation_state.get("entities") or {}
        reqs = conversation_state.get("customer_requirements") or []
        followup_ctx = conversation_state.get("resolved_followup_context") or ""

        lines = [
            "=== [CONVERSATION STATE] ===",
            f"Intent: {c_intent}",
            f"Stage: {stage}",
        ]
        if active_topic:
            lines.append(f"Active Topic: {active_topic}")
        if previous_topic:
            lines.append(f"Previous Topic: {previous_topic}")
        if goal:
            lines.append(f"Conversation Goal: {goal}")
        if last_q:
            lines.append(f"Previous Customer Question: {last_q[:160]}")
        if last_ai:
            lines.append(f"Previous AI Response: {last_ai[:200]}")
        if entities and any(entities.values()):
            lines.append(f"Entities: {entities}")
        if reqs:
            lines.append(f"Customer Requirements: {reqs[-3:]}")
        if followup_ctx:
            lines.append(f"Resolved Follow-Up Context: {followup_ctx}")
        lines.append(f"Collected Information: {collected}")
        lines.append(f"Missing Information: {missing}")
        return "\n".join(lines) + "\n\n"

    def _sanitize_rag_facts(self, raw_context: str) -> str:
        """Removes internal script stage directives from retrieved RAG context so RAG provides factual knowledge only."""
        if not raw_context:
            return ""
        kept_lines = []
        for ln in str(raw_context).splitlines():
            s = ln.strip()
            if not s:
                continue
            if self._is_internal_script_instruction(s):
                continue
            kept_lines.append(s)
        return "\n".join(kept_lines).strip()

    def _format_structured_prompt_sections(
        self,
        *,
        text: str,
        clean_context: str,
        conversation_state: Optional[Dict[str, Any]],
        intent: str,
        formatted_history: str,
        anti_repeat_note: str,
        product_grounding_note: str,
    ) -> str:
        """Assembles Sections C-G of the structured prompt (Script Stage, RAG Knowledge, History, Query, Requirements)."""
        st = conversation_state if isinstance(conversation_state, dict) else {}
        script_id = st.get("active_script_id") or st.get("active_doc_id") or "none"
        script_ver = st.get("script_version") or "1"
        current_stage = st.get("current_stage") or st.get("state") or "CONVERSATION"
        completed_stages = st.get("completed_stages") or []
        pending_questions = st.get("pending_questions") or []
        active_topic = st.get("active_topic") or st.get("current_topic") or "none"

        stage_block = (
            "=== C. CURRENT SCRIPT STAGE & STATE ===\n"
            f"active_script_id={script_id} | script_version={script_ver}\n"
            f"current_stage={current_stage} | active_topic={active_topic}\n"
            f"completed_stages={completed_stages} | pending_questions={pending_questions}\n"
            f"{self._format_conv_state_block(conversation_state, intent)}\n"
        )
        facts_only = self._sanitize_rag_facts(clean_context)
        knowledge_block = (
            f"=== D. RETRIEVED RAG KNOWLEDGE (FACTS ONLY) ===\n{facts_only}\n"
            if facts_only else
            "=== D. RETRIEVED RAG KNOWLEDGE (FACTS ONLY) ===\nNo specific factual knowledge retrieved for this turn.\n"
        )
        history_block = f"=== E. CONVERSATION HISTORY ===\n{formatted_history or 'No previous turns.'}\n\n"
        query_block = f"=== F. CUSTOMER'S LATEST MESSAGE ===\n{text}\n\n"
        req_block = (
            "=== G. RESPONSE REQUIREMENTS ===\n"
            "- Follow the Active Script stage (Section B/C) using ONLY factual details from Section D.\n"
            "- Compose natural spoken language (1-2 concise sentences). NEVER read script instructions or raw RAG chunks aloud.\n"
            f"{anti_repeat_note}{product_grounding_note}"
        )
        return f"{stage_block}\n{knowledge_block}\n{history_block}{query_block}{req_block}"

    def _validate_and_log_prompt_context(
        self,
        organization_id: Optional[int],
        conversation_state: Optional[Dict[str, Any]],
        active_doc_id: Optional[str],
        org_name: str,
        intent: str,
        clean_context: str,
        prior_history: list,
    ) -> list:
        """
        Validates tenant ownership of prompt state, RAG context, and conversation history
        before invoking the LLM, emitting structured diagnostic logs without leaking secrets.
        """
        state_dict = conversation_state if isinstance(conversation_state, dict) else {}
        state_org = state_dict.get("organization_id")
        if organization_id is not None and state_org is not None and int(state_org) != int(organization_id):
            logger.error(
                f"[CROSS_TENANT_ACCESS_BLOCKED] component=llm_prompt expected_org={organization_id} "
                f"state_org={state_org} doc_id={active_doc_id or 'none'}"
            )
            raise ValueError(f"Cross-tenant prompt state mismatch: expected org {organization_id}, got {state_org}")

        script_id = state_dict.get("active_script_id") or active_doc_id or "none"
        script_ver = state_dict.get("script_version") or "1"
        filtered_history = []
        blocked_hist = 0
        for item in (prior_history or []):
            h_org = item.get("organization_id") if isinstance(item, dict) else None
            if organization_id is not None and h_org is not None and int(h_org) != int(organization_id):
                blocked_hist += 1
                continue
            filtered_history.append(item)

        if blocked_hist > 0:
            logger.warning(
                f"[CROSS_TENANT_ACCESS_BLOCKED] component=conversation_history expected_org={organization_id} "
                f"blocked_turns={blocked_hist}"
            )

        logger.info(
            f"[CONVERSATION_HISTORY_TENANT_VALIDATION] organization_id={organization_id} "
            f"kept_turns={len(filtered_history)} blocked_turns={blocked_hist}"
        )
        logger.info(
            f"[RAG_CONTEXT_INJECTED] organization_id={organization_id} active_kb_id={active_doc_id or 'none'} "
            f"context_chars={len(clean_context or '')}"
        )
        logger.info(
            f"[PROMPT_TENANT_VALIDATION] organization_id={organization_id} script_id={script_id} "
            f"script_version={script_ver} active_kb_id={active_doc_id or 'none'} intent={intent}"
        )
        logger.info(
            f"[LLM_RESPONSE_SOURCE] organization_id={organization_id} org_name='{org_name}' "
            f"script_id={script_id} active_kb_id={active_doc_id or 'none'}"
        )
        return filtered_history

    def generate_response(
        self,
        text: str,
        context: str = "",
        session_history: list = None,
        intent: str = "general_question",
        emotion: str = "neutral",
        conversation_language: str = "en",
        organization_id: int = 1,
        conversation_state: Optional[Dict[str, Any]] = None,
        outbound_script: Optional[str] = None,
        call_direction: str = "INBOUND",
        skip_llm: bool = False,
    ) -> str:
        """
        Generates a natural, RAG-grounded receptionist response.
        Enforces Guardrails, Strict Context Demarcation, Language Lock, and Rapid Failover.
        """
        from src.config.env import settings
        from src.services.rag_service import rag_service

        is_ongoing = bool(
            (session_history and len(session_history) > 1) or
            (conversation_state and conversation_state.get("turn_count", 0) > 1) or
            (conversation_state and conversation_state.get("conversation_started")) or
            (conversation_state and conversation_state.get("greeting_sent"))
        )

        # Step 1: Prompt Injection Guardrail
        safety_check = guardrail_service.check_user_input_safety(text)
        if not safety_check["is_safe"] and safety_check.get("refusal_needed"):
            return safety_check["refusal_message"]

        # Step 2: Context Sanitization
        clean_context = ""
        if context:
            clean_context = re.sub(r'\[Source:.*?\]', '', context)
            clean_context = re.sub(r'\r\n|\r', '\n', clean_context)
            clean_context = re.sub(r'\n{3,}', '\n\n', clean_context).strip()[:2500]  # 2500 chars = ~400 words, enough for any answer

        # Step 3: Fast-Path Rule Response
        fast_resp = self._fast_rule_response(
            text, intent, organization_id=organization_id, is_ongoing=is_ongoing,
            booking_session=conversation_state, has_context=bool(clean_context),
            call_direction=call_direction, conversation_language=conversation_language,
            session_history=session_history
        )
        if fast_resp:
            return guardrail_service.validate_and_sanitize_response(fast_resp, call_direction=call_direction, org_name=org_name if 'org_name' in locals() else "")

        active_doc_id = (conversation_state.get("active_doc_id") if conversation_state else None) or rag_service._resolve_active_document_id(organization_id, scope=call_direction)
        is_rag_active = bool(active_doc_id)
        org_name = (conversation_state.get("business_name") if conversation_state else None) or rag_service.get_organization_name(organization_id, document_id=active_doc_id)
        org_loc = self._resolve_org_location(rag_service, organization_id, active_doc_id)
        business_type = (conversation_state.get("business_type") if conversation_state else None) or "GENERAL"
        booking_type = (conversation_state.get("booking_type") if conversation_state else None) or "BUSINESS_CONSULTATION"
        system_prompt = self._get_system_instruction(
            organization_name=org_name, is_ongoing=is_ongoing, is_rag_active=is_rag_active,
            emotion=emotion, call_direction=call_direction, conversation_language=conversation_language,
            business_type=business_type, booking_type=booking_type, organization_location=org_loc,
            script_instructions=(conversation_state.get("script_instructions") if conversation_state else None),
        )

        if outbound_script:
            system_prompt = (
                f"=== CRITICAL OUTBOUND CALL INSTRUCTION ===\n"
                f"You are making an outbound call on behalf of {org_name}. "
                f"You MUST strictly follow this custom script/instruction for this specific call:\n"
                f"\"{outbound_script}\"\n"
                f"===========================================\n\n"
            ) + system_prompt

        # Dynamic Language Directive
        from src.services.language_service import language_service, SUPPORTED_LANGUAGES
        req_lang = conversation_language if conversation_language in SUPPORTED_LANGUAGES else "en"
        lang_name = language_service.get_language_name(req_lang)
        system_prompt += (
            f"\n=== CONVERSATION LANGUAGE DIRECTIVE: {lang_name.upper()} ({req_lang}) ===\n"
            f"You are speaking with the caller in {lang_name} ({req_lang}).\n"
            f"- You MUST formulate your response strictly, entirely, and fluently in {lang_name} ({req_lang}).\n"
            f"- Do NOT translate or corrupt caller names, doctor names, email addresses, phone numbers, or appointment dates.\n"
            f"- Maintain professional, fluent, and natural {lang_name} dialogue at all times.\n"
        )

        # Structured Prompt Assembly
        formatted_history = ""
        prior_history = []
        if session_history and len(session_history) > 0:
            prior_history = session_history[:-1] if (session_history[-1].get("role") in ("user", "human") and session_history[-1].get("text") == text) else session_history
        prior_history = self._validate_and_log_prompt_context(
            organization_id=organization_id,
            conversation_state=conversation_state,
            active_doc_id=active_doc_id,
            org_name=org_name,
            intent=intent,
            clean_context=clean_context,
            prior_history=prior_history,
        )
        if prior_history:
            history_lines = []
            for h in prior_history[-6:]:  # Last 6 turns keeps prompt compact and fast
                role_label = "Caller" if h.get("role") in ("user", "human") else "Receptionist"
                history_lines.append(f"{role_label}: {h.get('text', '')}")
            formatted_history = "\n".join(history_lines)

        conv_state_block = self._format_conv_state_block(conversation_state, intent)

        context_block = (
            f"=== [RAG CONTEXT (ACTIVE KNOWLEDGE BASE)] ===\n{clean_context}\n"
            if clean_context else
            "=== [RAG CONTEXT (ACTIVE KNOWLEDGE BASE)] ===\nNo specific business knowledge base records retrieved for this query. If the caller is asking a general knowledge, science, physics, history, geography, or trivia question (such as speed of light or capital cities), answer it directly using general knowledge.\n"
        )

        anti_repeat_note = ""
        last_ai_msg = ""
        for h in reversed(prior_history):
            if h.get("role") in ("model", "assistant") and h.get("text"):
                last_ai_msg = h.get("text", "").strip()
                break
        if last_ai_msg or (conversation_state and (conversation_state.get("active_topic") or conversation_state.get("resolved_followup_context"))):
            topic_anchor = (conversation_state or {}).get("active_topic") or (conversation_state or {}).get("previous_topic") or ""
            followup_ctx = (conversation_state or {}).get("resolved_followup_context") or ""
            anti_repeat_note = (
                f"\n[ANTI-REPETITION RULE]: "
                + (f"Your previous reply already said '{last_ai_msg[:120]}'. " if last_ai_msg else "")
                + (f"Active topic is '{topic_anchor}'. " if topic_anchor else "")
                + (f"Resolved follow-up context: {followup_ctx}. " if followup_ctx else "")
                + "Do NOT repeat previous questions, do NOT restart greetings, and NEVER say 'How may I assist you today?' or 'How can I help you with our services?'. "
                + "Interpret short follow-ups (features, pricing, demo, names, or clarifications) directly against the active discussion.\n"
            )

        product_grounding_note = ""
        if clean_context and (intent in ("product_information", "product_inquiry", "pricing_inquiry") or any(w in (text or "").lower() for w in ("product", "products", "offer", "available", "recommend", "solution", "solutions"))):
            product_grounding_note = (
                "\n[STRICT KNOWLEDGE GROUNDING]: Answer directly using ONLY the products, features, availability, "
                "and pricing explicitly stated in [RAG CONTEXT]. NEVER invent product names or offerings not present "
                "in [RAG CONTEXT]. Keep your answer to 1-2 concise spoken sentences before asking one relevant follow-up question.\n"
            )
        if any(p in (text or "").lower() for p in ("discuss a project", "project discussion", "discuss about", "want to discuss")):
            product_grounding_note += (
                "\n[CONVERSATIONAL BREVITY]: Acknowledge their interest concisely in 1 sentence and respond naturally "
                "based on their intent and the active business configuration, asking at most one relevant follow-up question.\n"
            )

        user_content = self._format_structured_prompt_sections(
            text=text,
            clean_context=clean_context,
            conversation_state=conversation_state,
            intent=intent,
            formatted_history=formatted_history,
            anti_repeat_note=anti_repeat_note,
            product_grounding_note=product_grounding_note,
        )
        if conversation_language and conversation_language in ("ta", "hi", "kn", "te"):
            from src.services.language_service import language_service
            lang_name = language_service.get_language_name(conversation_language)
            if conversation_language == "ta":
                user_content += f"\n\n[MANDATORY: Formulate your entire response strictly in natural conversational spoken Tamil (பேச்சுத் தமிழ்). Use common English technical loanwords like service, appointment, booking, date, time, book, help, details naturally. Avoid pure/classical/literary Tamil.]"
            else:
                user_content += f"\n\n[MANDATORY: Formulate your entire response strictly in {lang_name} ({conversation_language}). Do NOT use English.]"

        raw_result = None
        provider = self._get_provider()
        gemini_model_name = getattr(settings, "GEMINI_MODEL", "gemini-3.6-flash")
        llm_deadline = time.monotonic() + 6.5

        if skip_llm:
            provider = "none"

        # 1. Primary: Google Gemini / Mistral according to provider selection
        if not skip_llm and provider == "mistral" and self.mistral_client:
            try:
                mistral_model = getattr(settings, "MISTRAL_MODEL", "open-mistral-7b") or "open-mistral-7b"
                messages = [{"role": "system", "content": system_prompt}]

                if session_history:
                    for h in session_history[-8:]:
                        role = "assistant" if h.get("role") in ("model", "assistant") else "user"
                        messages.append({"role": role, "content": h.get("text", "")})

                messages.append({"role": "user", "content": user_content})

                response = self.mistral_client.chat.completions.create(
                    model=mistral_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=75
                )
                ans = response.choices[0].message.content
                if ans and ans.strip():
                    raw_result = ans.strip()
            except Exception as e:
                logger.error(f"[MISTRAL ERROR] Fast Mistral generation failed: {e}")

        if not skip_llm and not raw_result and self.gemini_client and time.monotonic() < llm_deadline:
            gemini_models = self._get_verified_gemini_models()

            contents = []
            if session_history and not (len(session_history) <= 1 and intent == "greeting"):
                for h in session_history[-8:]:
                    role = "model" if h.get("role") in ("model", "assistant") else "user"
                    contents.append(types.Content(role=role, parts=[types.Part.from_text(text=h.get("text", ""))]))
 
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_content)]))

            for target_model in gemini_models:
                if time.monotonic() >= llm_deadline:
                    logger.warning("[LLM_DEADLINE_EXCEEDED] provider=gemini stage=generate_response")
                    break
                try:
                    config = self._build_gemini_config(target_model, system_prompt, max_tokens=100)
                    response = self.gemini_client.models.generate_content(
                        model=target_model,
                        contents=contents,
                        config=config
                    )
                    if response and response.text and response.text.strip():
                        raw_result = response.text.strip()
                        break
                except Exception as e:
                    self._mark_gemini_model_exhausted(target_model, str(e))
                    logger.warning(f"[GEMINI WARNING] Generation failed with model '{target_model}': {e}")

        # 2. Secondary Fallback: Mistral AI (if primary Gemini was used & failed)
        if not skip_llm and not raw_result and self.mistral_client and time.monotonic() < llm_deadline:
            try:
                mistral_model = getattr(settings, "MISTRAL_MODEL", "open-mistral-7b") or "open-mistral-7b"
                messages = [{"role": "system", "content": system_prompt}]

                if session_history:
                    for h in session_history[-8:]:
                        role = "assistant" if h.get("role") in ("model", "assistant") else "user"
                        messages.append({"role": role, "content": h.get("text", "")})

                messages.append({"role": "user", "content": user_content})

                response = self.mistral_client.chat.completions.create(
                    model=mistral_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=120
                )
                ans = response.choices[0].message.content
                if ans and ans.strip():
                    raw_result = ans.strip()
            except Exception as e:
                logger.error(f"[MISTRAL ERROR] Secondary generation failed: {e}")

        # 3. Tertiary Fallback: Local Ollama (Only if daemon is online)
        if not raw_result and self.ollama_client and self._check_ollama_online():
            try:
                model_name = getattr(settings, "LLM_MODEL", getattr(settings, "OLLAMA_MODEL", "llama3.2"))
                response = self.ollama_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.2,
                    max_tokens=120
                )
                ans = response.choices[0].message.content
                if ans and ans.strip():
                    raw_result = ans.strip()
            except Exception as e:
                logger.warning(f"[OLLAMA ERROR] Local fallback failed: {e}")

        if raw_result:
            clean_res = clean_markdown_for_voice(raw_result)
            return guardrail_service.validate_and_sanitize_response(clean_res)

        # If skip_llm=True (all LLM providers unavailable/cooldown), never speak raw RAG chunks or script instructions.
        if skip_llm:
            logger.info("[LLM_UNAVAILABLE_SAFE_CLARIFICATION] Returning safe clarification instead of raw RAG chunks.")
            if conversation_language == "ta":
                safe_msg = f"மன்னிக்கவும், {org_name or 'எங்க'} விவரங்களை எடுப்பதில் சிறிய தாமதம் ஏற்பட்டுள்ளது. மீண்டும் ஒருமுறை கேட்க முடியுமா?"
            elif conversation_language == "hi":
                safe_msg = f"माफ़ कीजिए, {org_name or 'हमारी'} जानकारी लाने में थोड़ी देरी हो रही है। कृपया अपना सवाल दोबारा बताएं?"
            else:
                safe_msg = f"I'm having a brief delay pulling up those details for {org_name or 'you'}. Could you repeat that or tell me which service you're looking for?"
            return guardrail_service.validate_and_sanitize_response(safe_msg, call_direction=call_direction, org_name=org_name or "")

        # 4. Smart Dynamic RAG Extraction & Synthesis Fallback
        if clean_context:
            from src.services.rag_service import rag_service
            active_doc_id = rag_service._resolve_active_document_id(organization_id)
            org_name = rag_service.get_organization_name(organization_id, document_id=active_doc_id)
            txt_low = text.lower().strip()

            # Structured Section and Key-Value Extraction from Active RAG Document
            query_tokens = set(re.findall(r'\b[a-zA-Z0-9_]+\b', txt_low))

            # Parse markdown (# SECTION) or bracket ([SECTION]) headers
            sections = {}
            sec_pattern = re.compile(r'(?:^|\n)(?:#+\s*|\[)([A-Za-z0-9\s&/-]+)\]?\s*\n(.*?)(?=(?:\n(?:#+\s*|\[)[A-Za-z0-9\s&/-]+\]?)|\Z)', re.DOTALL)
            for m in sec_pattern.finditer(clean_context):
                primary_title = m.group(1).strip().upper().split('\n')[0].strip()
                sections[primary_title] = m.group(2).strip()

            services_match = re.search(r'(?:Services|Specialties|Departments|Offerings|Treatments|Procedures|Menu)\s*:\s*([^\n]+)', clean_context, re.IGNORECASE)
            staff_match = re.search(r'(?:Stylists|Stylist|Staff|Doctors|Doctor|Team|Lawyers|Attorneys|Therapists|Specialists)\s*:\s*([^\n]+)', clean_context, re.IGNORECASE)
            hours_match = re.search(r'(?:Working Hours|Hours|Timings|Schedule|Opening Hours)\s*:\s*([^\n]+)', clean_context, re.IGNORECASE)
            addr_match = re.search(r'(?:Address|Location|Situated at)\s*:\s*([^\n]+)', clean_context, re.IGNORECASE)

            # 1. Staff / Stylists / Doctors check
            staff_keywords = {"stylist", "stylists", "staff", "doctor", "doctors", "team", "expert", "specialist", "specialists", "lawyer", "lawyers", "attorney", "physician", "physicians", "who"}
            doc_pattern = re.compile(
                r'(?:^|\n)(Dr\.\s+[A-Za-z]+(?:\s+[A-Za-z]+)*)\s*\n((?:[ \t]*(?:Role|Department|Specialization|Availability|Mode|Hours|Working Hours|Available):[^\n]+\s*\n*)+)',
                re.IGNORECASE
            )
            parsed_doctors = []
            seen_doc_names = set()
            for m in doc_pattern.finditer(clean_context):
                doc_name = m.group(1).strip()
                doc_meta = m.group(2).strip()
                if doc_name in seen_doc_names:
                    continue
                seen_doc_names.add(doc_name)
                role_m = re.search(r'Role:\s*([^\n]+)', doc_meta, re.IGNORECASE)
                dept_m = re.search(r'Department:\s*([^\n]+)', doc_meta, re.IGNORECASE)
                spec_m = re.search(r'Specialization:\s*([^\n]+)', doc_meta, re.IGNORECASE)
                avail_m = re.search(r'(?:Availability|Working Hours|Hours|Available):\s*([^\n]+)', doc_meta, re.IGNORECASE)
                parsed_doctors.append({
                    "name": doc_name,
                    "role": role_m.group(1).strip() if role_m else "",
                    "dept": dept_m.group(1).strip() if dept_m else "",
                    "spec": spec_m.group(1).strip() if spec_m else "",
                    "avail": avail_m.group(1).strip() if avail_m else ""
                })

            if parsed_doctors:
                # Check for specific doctor query
                for doc in parsed_doctors:
                    d_words = set(re.findall(r'\b[a-zA-Z0-9]+\b', doc["name"].lower())) - {'dr', 'doctor'}
                    if d_words and any(w in query_tokens for w in d_words):
                        title = doc["role"] or (f"Department of {doc['dept']}" if doc["dept"] else "") or (f"specializing in {doc['spec']}" if doc["spec"] else "")
                        time_str = f", available {doc['avail']}" if doc["avail"] else ""
                        resp = f"{doc['name']} is our {title or 'doctor'}{time_str}."
                        return guardrail_service.validate_and_sanitize_response(resp)

                # Check for time-based doctor queries (e.g., "available in 01:00", "at 1:00 PM", "available at 10 AM", etc.)
                time_tokens = re.findall(r'\b(?:0?[1-9]|1[0-2])(?::[0-5][0-9])?(?:\s*(?:am|pm))?\b', txt_low)
                has_time_query = bool(time_tokens or "01:00" in txt_low or "1:00" in txt_low or "10:00" in txt_low or "03:00" in txt_low or "3:00" in txt_low or "04:00" in txt_low or "4:00" in txt_low)
                if has_time_query:
                    matching_docs = []
                    for doc in parsed_doctors:
                        avail_low = doc["avail"].lower()
                        for t in time_tokens:
                            if t and (t.replace(" ", "") in avail_low.replace(" ", "")):
                                matching_docs.append(doc)
                                break
                        if "01:00" in txt_low and "01:00" in avail_low and doc not in matching_docs:
                            matching_docs.append(doc)
                        elif ("1:00" in txt_low or " 1 " in f" {txt_low} ") and "01:00" in avail_low and doc not in matching_docs:
                            matching_docs.append(doc)
                        elif ("10:00" in txt_low or "10 am" in txt_low) and "10:00" in avail_low and doc not in matching_docs:
                            matching_docs.append(doc)
                        elif ("3:00" in txt_low or "03:00" in txt_low or "3 pm" in txt_low) and "03:00" in avail_low and doc not in matching_docs:
                            matching_docs.append(doc)
                    if matching_docs:
                        doc_summaries = [f"{d['name']} ({d['role'] or d['dept'] or 'consultation'})" for d in matching_docs]
                        doc_list_str = ", ".join(doc_summaries[:-1]) + f", and {doc_summaries[-1]}" if len(doc_summaries) > 1 else doc_summaries[0]
                        resp = f"The doctors available around that time are {doc_list_str}. Would you like to schedule an appointment?"
                        return guardrail_service.validate_and_sanitize_response(resp)

                # General doctor query
                if (query_tokens & staff_keywords) or any(p in txt_low for p in ["who works", "who are", "your team", "your staff", "your stylists", "your doctors", "list doctors", "available doctors"]):
                    doc_summaries = [f"{d['name']} ({d['role'] or d['dept'] or 'Doctor'})" for d in parsed_doctors]
                    docs_str = ", ".join(doc_summaries[:-1]) + f", and {doc_summaries[-1]}" if len(doc_summaries) > 1 else doc_summaries[0]
                    resp = f"Our medical team at {org_name or 'our clinic'} includes {docs_str}. Would you like to schedule an appointment with one of them?"
                    return guardrail_service.validate_and_sanitize_response(resp)

            elif (query_tokens & staff_keywords) or any(p in txt_low for p in ["who works", "who are", "your team", "your staff", "your stylists", "your doctors"]):
                if staff_match:
                    staff_list = re.sub(r'[\.\s]+$', '', staff_match.group(1).strip())
                    resp = f"Our team at {org_name or 'our business'} includes {staff_list}. Would you like to schedule an appointment with one of them?"
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 2. Departments Check
            dept_sec = None
            for k, v in sections.items():
                if "DEPARTMENT" in k:
                    dept_sec = v
                    break
            if dept_sec and any(w in query_tokens for w in ["department", "departments", "specialties"]):
                dept_lines = [re.sub(r'^[-*•\s]+', '', l).strip() for l in dept_sec.split('\n') if l.strip().startswith(('-', '*', '•'))]
                if dept_lines:
                    depts_str = ", ".join(dept_lines[:-1]) + f", and {dept_lines[-1]}" if len(dept_lines) > 1 else dept_lines[0]
                    resp = f"Our active medical departments include {depts_str}. How can I assist you with these?"
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 3. Services & Facilities Check
            serv_sec = None
            for k, v in sections.items():
                if any(s in k for s in ["SERVICE", "FACILIT"]):
                    serv_sec = v
                    break
            if serv_sec and any(w in query_tokens for w in ["service", "services", "facility", "facilities", "offer", "offerings"]):
                serv_lines = [re.sub(r'^[-*•\s]+', '', l).strip() for l in serv_sec.split('\n') if l.strip().startswith(('-', '*', '•'))]
                if serv_lines:
                    serv_str = ", ".join(serv_lines[:-1]) + f", and {serv_lines[-1]}" if len(serv_lines) > 1 else serv_lines[0]
                    resp = f"Our facilities and services include {serv_str}."
                else:
                    clean_s = re.sub(r'\s+', ' ', serv_sec).strip()
                    resp = f"At {org_name or 'our clinic'}, {clean_s}"
                return guardrail_service.validate_and_sanitize_response(resp)

            # 4. Structured Q&A Matching (e.g. Q: ... A: ...)
            qa_pairs = re.findall(r'(?:Q|Question):\s*([^\n\r?]+(?:\?|[^\n\r]*))\s*(?:A|Answer):\s*([^\n\r]+(?:\n(?!(?:Q|Question):)[^\n\r]+)*)', clean_context, re.IGNORECASE)
            best_qa_ans = None
            best_qa_score = 0
            stopwords = {"what", "is", "the", "a", "an", "of", "and", "in", "to", "for", "me", "tell", "you", "your", "can", "please", "about", "are", "do", "does", "how", "where", "when", "which", "who", "why"}
            generic_category_words = {"department", "departments", "service", "services", "teacher", "teachers", "doctor", "doctors", "staff", "member", "members", "option", "options", "detail", "details", "info", "information"}
            query_words = [w.lower() for w in re.findall(r'\b[a-zA-Z0-9]{3,}\b', text) if w.lower() not in stopwords]
            specific_query_words = [w for w in query_words if w not in generic_category_words]

            for q_text, a_text in qa_pairs:
                q_words = set(re.findall(r'\b[a-zA-Z0-9]{3,}\b', q_text.lower()))
                match_cnt = sum(1 for qw in query_words if qw in q_words)
                specific_match = (not specific_query_words) or any(sqw in q_words for sqw in specific_query_words)
                if match_cnt > best_qa_score and specific_match:
                    best_qa_score = match_cnt
                    best_qa_ans = a_text.strip()

            if best_qa_ans and best_qa_score >= 1:
                clean_ans = re.sub(r'^(?:A|Answer):\s*', '', best_qa_ans, flags=re.IGNORECASE).strip()
                clean_ans = re.sub(r'\s+', ' ', clean_ans)
                return guardrail_service.validate_and_sanitize_response(clean_ans)

            # 5. Timings / Working Hours check
            hours_keywords = {"hour", "hours", "timing", "timings", "schedule", "opening"}
            if (query_tokens & hours_keywords) or any(p in txt_low for p in ["open", "close", "when are you", "what time do you"]):
                if hours_match:
                    hours_val = re.sub(r'[\.\s]+$', '', hours_match.group(1).strip())
                    resp = f"Our working hours at {org_name or 'our location'} are {hours_val}."
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 6. Location / Address check
            loc_keywords = {"location", "address", "locate", "directions", "situated"}
            if (query_tokens & loc_keywords) or "where" in query_tokens:
                if addr_match:
                    addr_val = re.sub(r'[\.\s]+$', '', addr_match.group(1).strip())
                    resp = f"{org_name or 'We are'} located at {addr_val}."
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 7a. Product List Check (RAG Only, Never Staff Directory)
            is_product_query = any(p in txt_low for p in [
                "what products do you offer", "what products", "list products", "what are your products",
                "our products", "products do you have", "what product", "which products", "product list", "product suite"
            ])
            if is_product_query:
                from src.services.rag_service import rag_service
                org_prods = rag_service.get_organization_services(organization_id)
                if org_prods:
                    prod_str = ", ".join(org_prods[:-1]) + f", and {org_prods[-1]}" if len(org_prods) > 1 else org_prods[0]
                    resp = f"At {org_name or 'our company'}, we offer {prod_str}."
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 7b. General Services / Offerings / Departments fallback listing check
            is_general_services_query = any(p in txt_low for p in [
                "what are the departments", "what are your departments", "list departments",
                "what services do you offer", "list services", "what services",
                "what do you offer", "what are your services", "what can i get here",
                "what is available", "what are all the services", "what are the offerings",
                "what services do you provide"
            ])
            if is_general_services_query:
                from src.services.rag_service import rag_service
                org_services = rag_service.get_organization_services(organization_id)
                if org_services:
                    serv_str = ", ".join(org_services[:-1]) + f", and {org_services[-1]}" if len(org_services) > 1 else org_services[0]
                    resp = f"At {org_name or 'our organization'}, our services include: {serv_str}."
                    return guardrail_service.validate_and_sanitize_response(resp)
                elif services_match:
                    services_list = re.sub(r'[\.\s]+$', '', services_match.group(1).strip())
                    resp = f"At {org_name or 'our organization'}, our offerings include: {services_list}."
                    return guardrail_service.validate_and_sanitize_response(resp)

            # 8. About Us / Organization Info Check
            about_match = re.search(r'About Us:\s*([^\n]+(?:\n(?!(?:#|\[|[A-Za-z]+:))[^\n]+)*)', clean_context, re.IGNORECASE)
            if about_match and any(p in txt_low for p in ["about the hospital", "about us", f"about {org_name.lower() if org_name else ''}"]) and not any(p in txt_low for p in ["visiting", "appointment", "doctor", "service"]):
                about_text = re.sub(r'\s+', ' ', about_match.group(1).strip())
                return guardrail_service.validate_and_sanitize_response(about_text)

            # 9. General sentence scoring on context
            sentences = [s.strip() for s in re.split(r'[.!?\n]', clean_context) if len(s.strip()) > 10]
            best_sentence = None
            best_score = 0

            for s in sentences:
                clean_s = re.sub(r'^(According to.*?:|Source:?|INTERNAL:?)\s*', '', s, flags=re.IGNORECASE).strip()
                if not clean_s or any(lbl in clean_s.upper() for lbl in ["DEVELOPMENT", "TEST DATA", "KNOWLEDGE BASE"]):
                    continue
                # Skip raw question headers and internal script stage directives
                if re.match(r'^(?:Q|Question):', clean_s, re.IGNORECASE):
                    continue
                if self._is_internal_script_instruction(clean_s):
                    continue

                s_words = set(re.findall(r'\b[a-zA-Z0-9]{3,}\b', clean_s.lower()))
                match_cnt = sum(1 for qw in query_words if qw in s_words)
                specific_match = (not specific_query_words) or any(sqw in s_words for sqw in specific_query_words)

                if match_cnt > best_score and specific_match:
                    best_score = match_cnt
                    best_sentence = clean_s

            if best_sentence and best_score > 0:
                clean_best = re.sub(r'^(?:A|Answer):\s*', '', best_sentence, flags=re.IGNORECASE).strip()
                final_s = clean_best if clean_best.endswith(('.', '!', '?')) else f"{clean_best}."
                return guardrail_service.validate_and_sanitize_response(final_s)

            # Factual query about an unlisted product or entity
            if any(w in txt_low for w in ["product", "software", "tool", "platform"]):
                if conversation_language == "ta":
                    msg = f"மன்னிக்கவும், {org_name or 'எங்க'} records படி அந்த product இப்போ available-ஆ இல்ல."
                elif conversation_language == "hi":
                    msg = f"क्षमा करें, {org_name or 'हमारी कंपनी'} के रिकॉर्ड के अनुसार यह उत्पाद हमारी उपलब्ध सेवाओं में शामिल नहीं है।"
                elif conversation_language == "kn":
                    msg = f"ಕ್ಷಮಿಸಿ, {org_name or 'ನಮ್ಮ ಸಂಸ್ಥೆಯ'} ದಾಖಲೆಗಳ ಪ್ರಕಾರ ಆ ಉತ್ಪನ್ನ ಲಭ್ಯವಿಲ್ಲ."
                elif conversation_language == "te":
                    msg = f"క్షమించండి, {org_name or 'మా సంస్థ'} రికార్డుల ప్రకారం ఆ ఉత్పత్తి అందుబాటులో లేదు."
                else:
                    msg = f"I apologize, but that product is not available in our current offerings based on our active records for {org_name or 'our company'}."
                return guardrail_service.validate_and_sanitize_response(msg)

            # Extract actual company/product overview sentences from clean_context before falling back to apology
            if any(w in txt_low for w in ["company", "about your", "who are you", "what do you do", "tell me about", "overview", "profile", "product", "products", "offer", "voice agent", "solutions"]):
                _meta_skip = {
                    "step", "stage", "chunks retrieved", "muri's goal", "conversation flow",
                    "conversation script", "inbound muri rag", "learn industry, team and solution type.",
                }
                _comp_sents = []
                for _ln in clean_context.splitlines():
                    _s = re.sub(r'^[\-\*\•\d\.\s]+', '', _ln).strip()
                    if not _s or len(_s) < 25:
                        continue
                    if _s.lower() in _meta_skip or _s.startswith("[") or "{" in _s:
                        continue
                    if self._is_internal_script_instruction(_s):
                        continue
                    if any(k in _s.lower() for k in ("help with", "offer", "solution", "service", "department", "doctor", "product", "software", "platform", "hospital", "clinic")):
                        _comp_sents.append(clean_markdown_for_voice(_s))
                        if len(_comp_sents) >= 2:
                            break
                if _comp_sents:
                    return guardrail_service.validate_and_sanitize_response(" ".join(_comp_sents))

            if any(w in txt_low for w in ["department", "teacher", "doctor", "service", "specialist", "cost", "fee", "program", "about", "tell me"]):
                if conversation_language == "ta":
                    msg = f"மன்னிக்கவும், {org_name or 'எங்க'} records-ல அந்த details இல்ல. நான் உங்களுக்கு வேற எப்படி help பண்ணலாம்?"
                elif conversation_language == "hi":
                    msg = f"क्षमा करें, {org_name or 'हमारी संस्था'} के सक्रिय रिकॉर्ड में वह जानकारी उपलब्ध नहीं है। मैं आपकी और क्या सहायता कर सकता हूँ?"
                elif conversation_language == "kn":
                    msg = f"ಕ್ಷಮಿಸಿ, {org_name or 'ನಮ್ಮ ಸಂಸ್ಥೆಯ'} ದಾಖಲೆಗಳಲ್ಲಿ ಆ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                elif conversation_language == "te":
                    msg = f"క్షమించండి, {org_name or 'మా సంస్థ'} రికార్డులలో ఆ సమాచారం అందుబాటులో లేదు. నేను మీకు ఎలా సహాయపడగలను?"
                else:
                    msg = f"I apologize, but that specific information is not available in our active records for {org_name or 'our organization'}. How else may I assist you?"
                return guardrail_service.validate_and_sanitize_response(msg)

            # General knowledge rule fallback when no LLM key is present
            if "speed of light" in txt_low:
                return guardrail_service.validate_and_sanitize_response(
                    "The speed of light in a vacuum is approximately 299,792,458 meters per second or about 300,000 kilometers per second."
                )

        # Natural conversational continuation for general conversation / remarks
        from src.services.rag_service import rag_service
        active_doc_id = rag_service._resolve_active_document_id(organization_id)
        org_name = rag_service.get_organization_name(organization_id, document_id=active_doc_id)
        txt_clean_query = text.lower().strip()
        is_factual_query = any(w in txt_clean_query for w in ["what", "when", "where", "who", "which", "how much", "how many", "cost", "price", "fee", "hours", "timing", "address", "doctor", "service", "stylist", "menu"])

        if "speed of light" in txt_clean_query:
            return guardrail_service.validate_and_sanitize_response(
                "The speed of light in a vacuum is approximately 299,792,458 meters per second or about 300,000 kilometers per second."
            )

        if conversation_language == "ta":
            default_apology = f"மன்னிக்கவும், அந்த specific details எங்க records-ல இல்ல. நான் உங்களுக்கு வேற எப்படி help பண்ணலாம்?"
        elif conversation_language == "hi":
            default_apology = "क्षमा करें, वह विशिष्ट जानकारी हमारे सक्रिय रिकॉर्ड में उपलब्ध नहीं है। मैं आपकी और क्या सहायता कर सकता हूँ?"
        elif conversation_language == "kn":
            default_apology = "ಕ್ಷಮಿಸಿ, ಆ ನಿರ್ದಿಷ್ಟ ಮಾಹಿತಿ ನಮ್ಮ ಸಕ್ರಿಯ ದಾಖಲೆಗಳಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
        elif conversation_language == "te":
            default_apology = "క్షమించండి, ఆ సమాచారం మా సక్రియ రికార్డులలో అందుబాటులో లేదు. నేను మీకు ఎలా సహాయపడగలను?"
        else:
            default_apology = "I apologize, but that specific information is not available in our active records. How else may I assist you?"

        # Response-quality anti-repeat guard: never repeat the exact same unavailable-records apology consecutively
        if session_history:
            for _prev in reversed(session_history):
                if _prev.get("role") in ("model", "assistant") and _prev.get("text"):
                    if "not available in our active records" in _prev["text"].lower():
                        return guardrail_service.validate_and_sanitize_response(
                            f"Could you share a bit more about what you're looking for at {org_name or 'our company'}—for example, our AI solutions, products, or scheduling a demo?"
                        )
                    break

        return guardrail_service.validate_and_sanitize_response(default_apology)

    def generate_response_stream(
        self,
        text: str,
        context: str = "",
        session_history: list = None,
        intent: str = "general_question",
        emotion: str = "neutral",
        conversation_language: str = "en",
        organization_id: Optional[int] = None,
        conversation_state: Optional[Dict[str, Any]] = None,
        outbound_script: Optional[str] = None,
        call_direction: str = "INBOUND"
    ) -> Generator[str, None, None]:
        """
        Streaming response generator for real-time voice playback with minimal first-token latency.
        """
        from src.config.env import settings
        from src.services.rag_service import rag_service

        is_ongoing = bool(
            (session_history and len(session_history) > 1) or
            (conversation_state and conversation_state.get("turn_count", 0) > 1) or
            (conversation_state and conversation_state.get("conversation_started")) or
            (conversation_state and conversation_state.get("greeting_sent"))
        )

        safety_check = guardrail_service.check_user_input_safety(text)
        if not safety_check["is_safe"] and safety_check.get("refusal_needed"):
            yield safety_check["refusal_message"]
            return

        clean_context = ""
        if context:
            clean_context = re.sub(r'\[Source:.*?\]', '', context)
            clean_context = re.sub(r'\r\n|\r', '\n', clean_context)
            clean_context = re.sub(r'\n{3,}', '\n\n', clean_context).strip()[:2500]

        fast_resp = self._fast_rule_response(
            text, intent, organization_id=organization_id, is_ongoing=is_ongoing,
            booking_session=conversation_state, has_context=bool(clean_context),
            call_direction=call_direction, conversation_language=conversation_language,
            session_history=session_history
        )
        if fast_resp:
            logger.info(f"[DIAG_STAGE_A_RAW_LLM] fast_path=True len={len(fast_resp)} text={fast_resp!r}")
            yield fast_resp
            return

        active_doc_id = (conversation_state.get("active_doc_id") if conversation_state else None) or rag_service._resolve_active_document_id(organization_id, scope=call_direction)
        is_rag_active = bool(active_doc_id)
        org_name = (conversation_state.get("business_name") if conversation_state else None) or rag_service.get_organization_name(organization_id, document_id=active_doc_id)
        org_loc = self._resolve_org_location(rag_service, organization_id, active_doc_id)
        business_type = (conversation_state.get("business_type") if conversation_state else None) or "GENERAL"
        booking_type = (conversation_state.get("booking_type") if conversation_state else None) or "BUSINESS_CONSULTATION"
        system_prompt = self._get_system_instruction(
            organization_name=org_name, is_ongoing=is_ongoing, is_rag_active=is_rag_active,
            emotion=emotion, call_direction=call_direction, conversation_language=conversation_language,
            business_type=business_type, booking_type=booking_type, organization_location=org_loc,
            script_instructions=(conversation_state.get("script_instructions") if conversation_state else None),
        )

        if outbound_script:
            system_prompt = (
                f"=== CRITICAL OUTBOUND CALL INSTRUCTION ===\n"
                f"You are making an outbound call on behalf of {org_name}. "
                f"You MUST strictly follow this custom script/instruction for this specific call:\n"
                f"\"{outbound_script}\"\n"
                f"===========================================\n\n"
            ) + system_prompt

        formatted_history = ""
        prior_history = []
        if session_history and len(session_history) > 0:
            # Exclude current user query from prior history if it was already appended
            prior_history = session_history[:-1] if (session_history[-1].get("role") in ("user", "human") and session_history[-1].get("text") == text) else session_history
        prior_history = self._validate_and_log_prompt_context(
            organization_id=organization_id,
            conversation_state=conversation_state,
            active_doc_id=active_doc_id,
            org_name=org_name,
            intent=intent,
            clean_context=clean_context,
            prior_history=prior_history,
        )
        if prior_history:
            history_lines = []
            for h in prior_history[-6:]:
                role_label = "Caller" if h.get("role") in ("user", "human") else "Receptionist"
                history_lines.append(f"{role_label}: {h.get('text', '')}")
            formatted_history = "\n".join(history_lines)

        conv_state_block = self._format_conv_state_block(conversation_state, intent)

        context_block = (
            f"=== [RAG CONTEXT (ACTIVE KNOWLEDGE BASE)] ===\n{clean_context}\n"
            if clean_context else
            "=== [RAG CONTEXT (ACTIVE KNOWLEDGE BASE)] ===\nNo specific knowledge base context found for this query.\n"
        )

        anti_repeat_note = ""
        last_ai_msg = ""
        for h in reversed(prior_history):
            if h.get("role") in ("model", "assistant") and h.get("text"):
                last_ai_msg = h.get("text", "").strip()
                break
        if last_ai_msg or (conversation_state and (conversation_state.get("active_topic") or conversation_state.get("resolved_followup_context"))):
            topic_anchor = (conversation_state or {}).get("active_topic") or (conversation_state or {}).get("previous_topic") or ""
            followup_ctx = (conversation_state or {}).get("resolved_followup_context") or ""
            anti_repeat_note = (
                f"\n[ANTI-REPETITION RULE]: "
                + (f"Your previous reply already said '{last_ai_msg[:120]}'. " if last_ai_msg else "")
                + (f"Active topic is '{topic_anchor}'. " if topic_anchor else "")
                + (f"Resolved follow-up context: {followup_ctx}. " if followup_ctx else "")
                + "Do NOT repeat previous questions, do NOT restart greetings, and NEVER say 'How may I assist you today?' or 'How can I help you with our services?'. "
                + "Interpret short follow-ups (features, pricing, demo, names, or clarifications) directly against the active discussion.\n"
            )

        product_grounding_note = ""
        if clean_context and (intent in ("product_information", "product_inquiry", "pricing_inquiry") or any(w in (text or "").lower() for w in ("product", "products", "offer", "available", "recommend", "solution", "solutions"))):
            product_grounding_note = (
                "\n[STRICT KNOWLEDGE GROUNDING]: Answer directly using ONLY the products, features, availability, "
                "and pricing explicitly stated in [RAG CONTEXT]. NEVER invent product names or offerings not present "
                "in [RAG CONTEXT]. Keep your answer to 1-2 concise spoken sentences before asking one relevant follow-up question.\n"
            )
        if any(p in (text or "").lower() for p in ("discuss a project", "project discussion", "discuss about", "want to discuss")):
            product_grounding_note += (
                "\n[CONVERSATIONAL BREVITY]: Acknowledge their interest concisely in 1 sentence and respond naturally "
                "based on their intent and the active business configuration, asking at most one relevant follow-up question.\n"
            )

        user_content = self._format_structured_prompt_sections(
            text=text,
            clean_context=clean_context,
            conversation_state=conversation_state,
            intent=intent,
            formatted_history=formatted_history,
            anti_repeat_note=anti_repeat_note,
            product_grounding_note=product_grounding_note,
        )
        if conversation_language and conversation_language in ("ta", "hi", "kn", "te"):
            from src.services.language_service import language_service
            lang_name = language_service.get_language_name(conversation_language)
            if conversation_language == "ta":
                user_content += f"\n\n[MANDATORY: Formulate your entire response strictly in natural conversational spoken Tamil (பேச்சுத் தமிழ்). Use common English technical loanwords like service, appointment, booking, date, time, book, help, details naturally. Avoid pure/classical/literary Tamil.]"
            else:
                user_content += f"\n\n[MANDATORY: Formulate your entire response strictly in {lang_name} ({conversation_language}). Do NOT use English.]"

        provider = self._get_provider()
        gemini_model_name = getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash")
        yielded_any_tokens = False
        stream_deadline = time.monotonic() + 7.0

        try:
            # 1. xAI / Grok Streaming (primary when LLM_PROVIDER=xai)
            if provider == "xai" and getattr(self, "xai_client", None):
                xai_model = getattr(settings, "XAI_MODEL", "grok-beta") or "grok-beta"
                messages = [{"role": "system", "content": system_prompt}]
                if prior_history:
                    for h in prior_history[-6:]:
                        role = "assistant" if h.get("role") in ("model", "assistant") else "user"
                        messages.append({"role": role, "content": h.get("text", "")})
                messages.append({"role": "user", "content": user_content})
                try:
                    response_stream = self.xai_client.chat.completions.create(
                        model=xai_model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=65,
                        stream=True
                    )
                    token_count = 0
                    for chunk in response_stream:
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            token_count += 1
                            yielded_any_tokens = True
                            yield chunk.choices[0].delta.content
                    if token_count > 0:
                        logger.info(f"[LLM_FAILOVER_COMPLETED] provider=xai model={xai_model} tokens={token_count}")
                        return
                except Exception as e:
                    if token_count > 0 or yielded_any_tokens:
                        return
                    logger.warning(f"[XAI STREAM WARNING] xAI stream failed: {e}")

            # 2. Gemini Streaming with Multi-Model Failover (skips exhausted models in cooldown)
            if not yielded_any_tokens and self.gemini_client and (provider in ("gemini",) or not self.mistral_client):
                gemini_models = self._get_verified_gemini_models()

                contents = []
                if prior_history and not (len(prior_history) <= 1 and intent == "greeting"):
                    for h in prior_history[-6:]:
                        role = "model" if h.get("role") in ("model", "assistant") else "user"
                        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=h.get("text", ""))]))

                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_content)]))

                for target_model in gemini_models:
                    if yielded_any_tokens:
                        break
                    if time.monotonic() >= stream_deadline:
                        logger.warning(f"[LLM_DEADLINE_EXCEEDED] provider=gemini model={target_model} stage=stream")
                        break
                    token_count = 0
                    attempt_deadline = min(stream_deadline, time.monotonic() + 4.5)
                    try:
                        logger.info(f"[GEMINI_MODEL_SELECTED] model={target_model} provider=gemini")
                        config = self._build_gemini_config(target_model, system_prompt, max_tokens=65)
                        response_stream = self.gemini_client.models.generate_content_stream(
                            model=target_model,
                            contents=contents,
                            config=config
                        )
                        for response_chunk in response_stream:
                            if token_count == 0 and time.monotonic() > attempt_deadline:
                                logger.warning(f"[GEMINI STREAM TIMEOUT] First-token timeout (>4.5s) on '{target_model}'")
                                break
                            if response_chunk.text:
                                token_count += 1
                                yielded_any_tokens = True
                                logger.info(
                                    f"[DIAG_STAGE_A_RAW_LLM] provider=gemini model={target_model} "
                                    f"token_idx={token_count} len={len(response_chunk.text)} chunk={response_chunk.text!r}"
                                )
                                yield response_chunk.text
                        if token_count > 0:
                            logger.info(f"[GEMINI_PROVIDER_RESULT] model={target_model} status=SUCCESS tokens={token_count}")
                            return
                    except Exception as e:
                        logger.warning(f"[GEMINI_PROVIDER_RESULT] model={target_model} status=ERROR error={e}")
                        if token_count > 0 or yielded_any_tokens:
                            logger.info(f"[GEMINI STREAM] Model '{target_model}' stream completed with {token_count} tokens. Returning cleanly without duplicate failover.")
                            return
                        self._mark_gemini_model_exhausted(target_model, str(e))
                        logger.warning(f"[GEMINI STREAM WARNING] Generation failed with model '{target_model}': {e}")
                        if "503" in str(e).lower() and time.monotonic() + 1.5 < stream_deadline:
                            time.sleep(0.15)

            # 2b. xAI / Grok Failover when primary provider (e.g. Gemini 429) yielded no tokens
            if not yielded_any_tokens and provider != "xai" and getattr(self, "xai_client", None) and time.monotonic() < stream_deadline:
                xai_model = getattr(settings, "XAI_MODEL", "grok-beta") or "grok-beta"
                logger.info(f"[LLM_FAILOVER_STARTED] target_provider=xai model={xai_model}")
                messages = [{"role": "system", "content": system_prompt}]
                if prior_history:
                    for h in prior_history[-6:]:
                        role = "assistant" if h.get("role") in ("model", "assistant") else "user"
                        messages.append({"role": role, "content": h.get("text", "")})
                messages.append({"role": "user", "content": user_content})
                try:
                    response_stream = self.xai_client.chat.completions.create(
                        model=xai_model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=65,
                        stream=True
                    )
                    token_count = 0
                    for chunk in response_stream:
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            token_count += 1
                            yielded_any_tokens = True
                            yield chunk.choices[0].delta.content
                    if token_count > 0:
                        logger.info(f"[LLM_FAILOVER_COMPLETED] provider=xai model={xai_model} tokens={token_count}")
                        return
                except Exception as e:
                    if yielded_any_tokens:
                        return
                    logger.warning(f"[XAI FAILOVER WARNING] xAI stream failed: {e}")

            # 3. Mistral Streaming Fallback
            if not yielded_any_tokens and self.mistral_client:
                mistral_model = getattr(settings, "MISTRAL_MODEL", "mistral-tiny")
                messages = [{"role": "system", "content": system_prompt}]
                if session_history:
                    for h in session_history[-6:]:
                        role = "assistant" if h.get("role") in ("model", "assistant") else "user"
                        messages.append({"role": role, "content": h.get("text", "")})
                messages.append({"role": "user", "content": user_content})

                try:
                    response_stream = self.mistral_client.chat.completions.create(
                        model=mistral_model,
                        messages=messages,
                        temperature=0.1,
                        max_tokens=65,
                        stream=True
                    )
                    token_count = 0
                    for chunk in response_stream:
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            token_count += 1
                            yielded_any_tokens = True
                            tok_txt = chunk.choices[0].delta.content
                            logger.info(
                                f"[DIAG_STAGE_A_RAW_LLM] provider=mistral model={mistral_model} "
                                f"token_idx={token_count} len={len(tok_txt)} chunk={tok_txt!r}"
                            )
                            yield tok_txt
                    if token_count > 0:
                        logger.info(f"[LLM_FAILOVER_COMPLETED] provider=xai model={xai_model} tokens={token_count}")
                        return
                except Exception as e:
                    if token_count > 0 or yielded_any_tokens:
                        return
                    logger.warning(f"[MISTRAL STREAM WARNING] Mistral stream failed: {e}")

            if not yielded_any_tokens:
                if clean_context:
                    rag_fb = self.generate_response(
                        text, clean_context, session_history, intent, emotion,
                        conversation_language=conversation_language,
                        organization_id=organization_id,
                        conversation_state=conversation_state,
                        skip_llm=True,
                    )
                    if rag_fb and rag_fb.strip():
                        logger.info("[LLM_RAG_FALLBACK] Using RAG-grounded synthesis after streaming providers yielded no tokens.")
                        yield rag_fb.strip()
                        return
                logger.warning("[LLM_ALL_FAILED_FALLBACK] All streaming LLM providers failed/timed out; yielding honest recovery reply.")
                org_suffix = f" for {org_name}" if org_name else ""
                yield f"I'm having a brief delay reaching that information{org_suffix}. Could you please repeat your question?"
                return

        except Exception as exc:
            if yielded_any_tokens:
                return
            logger.warning(f"[LLM STREAM WARNING] Stream error ({exc}). Falling back to non-stream generation.")

        # Fallback to non-stream generator only if NO tokens were yielded
        if not yielded_any_tokens:
            full_ans = self.generate_response(
                text, context, session_history, intent, emotion,
                conversation_language=conversation_language,
                organization_id=organization_id,
                conversation_state=conversation_state
            )
            yield full_ans

    def transcribe_audio(self, audio_bytes: bytes) -> str:
        return stt_service.transcribe_audio_bytes(audio_bytes)

    def generate_tts(self, text: str) -> bytes:
        return tts_service.synthesize_speech(text)


ai_service = AIService()
