import time
from datetime import datetime
from unittest.mock import patch, AsyncMock

from src.services.ai_service import ai_service
from src.services.booking_state_service import booking_state_service, BookingState
from src.services.calendar_verification_service import calendar_verification_service
from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services import murf_tts as murf_tts_mod
from src.services.sip_call_handler import SipCallSession, _split_tts_chunks
from src.services.tts_service import TTSService


def _drive_coro(coro):
    """Drive a coroutine whose awaits resolve without event-loop socketpair I/O."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_short_response_prompt_and_tight_token_budget():
    prompt = ai_service._get_system_instruction(
        organization_name="Aminoid AI",
        is_ongoing=True,
        is_rag_active=True,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
        organization_location="Chennai, India",
    )
    assert "1 to 2 short spoken sentences" in prompt
    assert "15 to 30 words max" in prompt
    assert "Chennai, India" in prompt

    cfg = ai_service._build_gemini_config("gemini-3.5-flash-lite", prompt)
    assert cfg.max_output_tokens <= 120


def test_opening_greeting_guard_avoids_you_are_very_welcome():
    history = [
        {"role": "model", "text": "Good morning! Thank you for calling Aminoid AI. How may I assist you?"}
    ]
    with patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"), \
         patch("src.services.rag_service.rag_service.get_organization_greeting", return_value="Good morning! Thank you for calling Aminoid AI."), \
         patch("src.services.ai_service.AIService._resolve_org_location", return_value=None):
        resp1 = ai_service._fast_rule_response(
            "Good morning, thank you for calling.",
            organization_id=1,
            is_ongoing=True,
            session_history=history,
        )
        assert resp1 is not None
        assert "you are very welcome" not in resp1.lower()
        assert "welcome to aminoid ai" in resp1.lower() or "help you" in resp1.lower()


def test_company_location_answer_where_are_you_calling_from():
    with patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"), \
         patch("src.services.ai_service.AIService._resolve_org_location", return_value="Chennai, Tamil Nadu"):
        resp = ai_service._fast_rule_response(
            "Where are you calling from?",
            organization_id=1,
            call_direction="INBOUND",
            is_ongoing=True,
        )
        assert resp is not None
        assert "Aminoid AI" in resp
        assert "Chennai, Tamil Nadu" in resp
        assert len(resp.split()) <= 20


def test_no_stale_ai_voice_agent_guess_from_opening_greeting():
    history = [
        {
            "role": "model",
            "text": "Hello! I'm MURI, the AI assistant for Aminoid AI. I can help with AI voice agents, chatbots, and custom software.",
        }
    ]
    with patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"), \
         patch("src.services.ai_service.AIService._resolve_org_location", return_value=None):
        resp = ai_service._fast_rule_response(
            "Hello?",
            organization_id=1,
            is_ongoing=True,
            session_history=history,
        )
        assert resp is not None
        assert "ai voice agent" not in resp.lower()


def test_date_parsing_never_replaces_march_12_with_tomorrow():
    ref = datetime(2026, 12, 7, 11, 0, 0)
    history = [
        {"role": "model", "text": "Would tomorrow or another date work for you?"}
    ]
    parsed = calendar_verification_service.parse_date("March 12", default=None, reference_now=ref)
    assert parsed is not None
    assert parsed.month == 3 and parsed.day == 12
    assert (parsed.year, parsed.month, parsed.day) != (2026, 12, 8)

    sess = booking_state_service.get_session("test_date_march12", organization_id=1, business_type="SOFTWARE", booking_type="SALES_DEMO")
    sess.state = BookingState.WAITING_FOR_DATE
    sess.last_asked_field = "date"
    booking_state_service.extract_slots("March 12 please", sess)
    assert sess.date is not None and sess.date.endswith("-03-12")


def test_caller_name_capture_preserves_full_name_and_rejects_single_initial():
    assert booking_state_service.clean_person_name("M") is None
    assert booking_state_service.is_valid_person_name("M") is False
    assert booking_state_service.clean_person_name("Mati") == "Mati"
    assert booking_state_service.clean_person_name("Madi Nate") == "Madi Nate"
    assert booking_state_service.is_valid_person_name("Mati") is True
    assert booking_state_service.is_valid_person_name("Madi Nate") is True


def test_deepgram_session_uses_fast_env_endpointing():
    dg = DeepgramStreamingSession(call_id="test_dg_fast")
    assert dg.endpointing_ms <= 300
    # Deepgram API strictly requires utterance_end_ms >= 1000 to avoid HTTP 400 handshake failures
    assert dg.utterance_end_ms >= 1000
    url = dg._build_ws_url()
    assert "utterance_end_ms=1000" in url


def test_deepgram_ws_connect_retries_without_keyterm_on_http_400():
    dg = DeepgramStreamingSession(call_id="test_dg_retry", utterance_end_ms=700)
    assert dg.utterance_end_ms >= 1000

    attempted_urls = []
    fake_ws = object()

    async def mock_connect(url, **kwargs):
        attempted_urls.append(url)
        if "keyterm=" in url:
            raise RuntimeError("server rejected WebSocket connection: HTTP 400")
        return fake_ws

    with patch("src.services.deepgram_stt_service.get_deepgram_api_key", return_value="test_key"), \
         patch("src.services.deepgram_stt_service.websockets.connect", new=AsyncMock(side_effect=mock_connect)):
        ok = _drive_coro(dg._connect_ws())

    assert ok is True
    assert dg._connected is True
    assert len(attempted_urls) == 2
    assert "keyterm=" not in attempted_urls[1]


def test_feed_audio_queues_fallback_when_deepgram_disconnected():
    from src.services import sip_call_handler

    assert sip_call_handler._PRE_SPEECH_FRAMES >= 1

    sess = SipCallSession(caller_phone="+919092649453", call_sid="test_fallback_queue", organization_id=1)
    sess.deepgram_session._connected = False
    sess.feed_audio(b"\x90" * 160)
    assert sess._audio_queue.qsize() == 1


def test_murf_and_tts_fast_failover_timeout():
    assert 1.5 <= murf_tts_mod.MURF_STREAM_TIMEOUT_S <= 3.0
    assert 1.5 <= murf_tts_mod.MURF_MAX_WALL_S <= 3.0
    assert 1.5 <= TTSService._MURF_ASYNC_TIMEOUT_S <= 3.0

    # Ensure Murf stream timeout fails fast without waiting on /v1/speech/generate
    called_urls = []

    def fake_urlopen(req, timeout=None):
        called_urls.append((getattr(req, "full_url", str(req)), timeout))
        raise TimeoutError("timed out")

    with patch.object(murf_tts_mod.murf_tts, "get_credentials", return_value=("k", "en-IN-isha", "GEN2")), \
         patch.dict("os.environ", {"APP_ENV": "production"}, clear=False) as env_patch, \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        env_patch.pop("PYTEST_CURRENT_TEST", None)
        res = murf_tts_mod.murf_tts.synthesize("Hello there", voice_id="en-IN-isha", model="GEN2", format="MP3")

    assert res == b""
    assert len(called_urls) == 1
    assert "/v1/speech/stream" in called_urls[0][0]
    assert called_urls[0][1] <= 3.0


def test_booking_confirmation_and_email_prompts_concise():
    sess = booking_state_service.get_session("test_concise_confirm", organization_id=1, business_type="SOFTWARE", booking_type="SALES_DEMO")
    sess.booking_consent = True
    sess.patient_name = "Mati"
    sess.caller_name = "Mati"
    sess.contact_number = "9092649453"
    sess.service = "Demo"
    sess.date = "2026-12-12"
    sess.time = "11:00 AM"

    # Prompt for missing email should be brief
    email_prompt = booking_state_service.process_booking_turn("11 AM", sess)
    assert len(email_prompt.split()) <= 16

    # Supplying email advances to concise read-back confirmation (omitting 10-digit phone dump)
    confirm_prompt = booking_state_service.process_booking_turn("mati@gmail.com", sess)
    assert sess.state == BookingState.WAITING_FOR_CONFIRMATION
    assert "9092649453" not in confirm_prompt
    assert len(confirm_prompt.split()) <= 24


def test_product_recommendation_and_stale_topic_handling():
    # Recommendation query must bypass fast-path so RAG/LLM answers
    with patch("src.services.rag_service.rag_service.get_organization_name", return_value="Aminoid AI"), \
         patch("src.services.ai_service.AIService._resolve_org_location", return_value=None):
        rec_fast = ai_service._fast_rule_response(
            "What product do you recommend for my retail business?",
            organization_id=1,
            is_ongoing=True,
            session_history=[{"role": "user", "text": "Tell me about Galaxy Chat"}],
        )
        assert rec_fast is None

        # Old "Galaxy Chat" from >3 user turns ago (or superseded by recommendation) must NOT hijack "Hello?"
        old_history = [
            {"role": "user", "text": "Tell me about Galaxy Chat"},
            {"role": "model", "text": "Galaxy Chat is our chat solution."},
            {"role": "user", "text": "What product do you recommend for retail?"},
            {"role": "model", "text": "Our HRMS and ERP tools fit retail well."},
            {"role": "user", "text": "Can you share pricing?"},
            {"role": "model", "text": "Pricing starts based on team size."},
        ]
        hello_resp = ai_service._fast_rule_response(
            "Hello?",
            organization_id=1,
            is_ongoing=True,
            session_history=old_history,
        )
        assert hello_resp is not None
        assert "galaxy chat" not in hello_resp.lower()


def test_split_tts_chunks_splits_long_text_preserving_abbreviations_and_email():
    long_text = (
        "Thank you, Dr. Arun! Your demo is scheduled with Mr. Raj at 10:00 a.m. tomorrow, "
        "and we will send confirmation details to arun.raj@gmail.com shortly. How else can I help?"
    )
    chunks = _split_tts_chunks(long_text, max_chars=90)
    assert len(chunks) >= 2
    assert all("Dr." not in c or "Arun" in c for c in chunks)
    assert any("arun.raj@gmail.com" in c for c in chunks)


def test_email_turn_advances_immediately_and_preserves_caller_name():
    sess = booking_state_service.get_session(
        "test_andre_email_log",
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
    )
    sess.workflow_mode = "LEAD_COLLECTION"
    sess.patient_name = "Andre"
    sess.caller_name = "Andre"
    sess.booking_data["patient_name"] = "Andre"
    sess.booking_data["caller_name"] = "Andre"
    sess.requirement = "ERP"
    sess.state = BookingState.COLLECTING_EMAIL
    sess.last_asked_field = "email"

    resp_email = booking_state_service.process_lead_collection_turn(
        "My email address is SanjayKumar@Gmail.com.", sess
    )
    assert sess.email == "sanjaykumar@gmail.com"
    assert sess.booking_data.get("email") == "sanjaykumar@gmail.com"
    assert sess.patient_name == "Andre"
    assert sess.caller_name == "Andre"
    assert "phone" in resp_email.lower() or "number" in resp_email.lower()

    # Subsequent local-part echo must never overwrite "Andre" with "Sanjay"
    booking_state_service.extract_slots("Sanjay Kumar", sess)
    assert sess.patient_name == "Andre"


def test_lead_capture_confirms_details_before_completion():
    sess = booking_state_service.get_session(
        "test_lead_confirm_step",
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
    )
    sess.workflow_mode = "LEAD_COLLECTION"
    sess.patient_name = "Andre"
    sess.caller_name = "Andre"
    sess.email = "sanjaykumar@gmail.com"
    sess.requirement = "ERP"
    sess.state = BookingState.COLLECTING_PHONE
    sess.last_asked_field = "contact_number"

    # Phone provided -> must ask confirmation before wrapping up
    confirm_prompt = booking_state_service.process_lead_collection_turn("(909) 264-9453", sess)
    assert sess.contact_number is not None
    assert sess.state == BookingState.WAITING_FOR_CONFIRMATION
    assert sess.is_completed is False
    assert "andre" in confirm_prompt.lower()
    assert "have a wonderful day" not in confirm_prompt.lower()

    # Affirmative confirmation completes lead capture
    done_prompt = booking_state_service.process_lead_collection_turn("Yes", sess)
    assert sess.is_completed is True
    assert "andre" in done_prompt.lower()


def test_post_thanks_appointment_id_turn_not_replaced_by_goodbye():
    from src.services.sip_call_handler import _is_genuine_closing_phrase

    assert _is_genuine_closing_phrase("Thank you, please give me some appointments. ID.") is False

    sess = booking_state_service.get_session(
        "test_post_thanks_appt_id",
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
    )
    sess.workflow_mode = "LEAD_COLLECTION"
    sess.patient_name = "Andre"
    sess.email = "sanjaykumar@gmail.com"
    sess.contact_number = "9092649453"
    sess.requirement = "ERP"
    sess.is_completed = True
    sess.state = BookingState.COMPLETED

    # Even with "Thank you" present, appointment/ID query must not trigger canned goodbye
    fast = ai_service._fast_rule_response(
        "Thank you, please give me some appointments. ID.",
        organization_id=1,
        is_ongoing=True,
    )
    assert fast is None

    lead_resp = booking_state_service.process_lead_collection_turn(
        "Thank you, please give me some appointments. ID.", sess
    )
    assert "have a wonderful day" not in lead_resp.lower()
    assert "appointment" in lead_resp.lower() or "team" in lead_resp.lower()


def test_repeated_tamil_name_prompts_vary_and_break_loop():
    sess = booking_state_service.get_session(
        "test_tamil_name_loop_break",
        organization_id=1,
        business_type="SOFTWARE",
        booking_type="SALES_DEMO",
    )
    sess.conversation_language = "ta"
    sess.booking_consent = True
    sess.service = "Demo"
    sess.date = "2026-12-12"
    sess.time = "11:00 AM"
    sess.availability_verified = True
    sess.state = BookingState.COLLECTING_PATIENT_NAME
    sess.last_asked_field = "patient_name"

    prompts = []
    for i in range(4):
        resp = booking_state_service.process_booking_turn(f"அது {i}", sess)
        prompts.append(resp)
        assert "galaxy chat" not in resp.lower()

    # Must not repeat the exact same prompt across consecutive turns
    for idx in range(1, len(prompts)):
        assert prompts[idx] != prompts[idx - 1]

    # By turn 4, loop breaker must advance out of patient_name prompt
    assert sess.last_asked_field != "patient_name"
    assert sess.booking_data.get("patient_name_skipped") is True


def test_noisy_low_confidence_utterance_guard():
    from src.services.sip_call_handler import _is_noisy_unclear_turn

    sess = booking_state_service.get_session("test_noisy_guard", organization_id=1)
    sess.last_asked_field = "patient_name"

    # Garbled short noise at conf=0.61 -> flagged noisy (skip RAG/LLM)
    assert _is_noisy_unclear_turn("ம்ம் ஆ", 0.61, sess) is True
    assert _is_noisy_unclear_turn("uh", 0.55, sess) is True

    # Real name / product / affirmation / email must NOT be blocked
    assert _is_noisy_unclear_turn("Andre", 0.61, sess) is False
    assert _is_noisy_unclear_turn("Yes", 0.50, sess) is False
    assert _is_noisy_unclear_turn("Tell me about Galaxy Chat", 0.61, sess) is False
    assert _is_noisy_unclear_turn("andre@gmail.com", 0.45, sess) is False


def test_dynamic_dotenv_override_and_murf_gen3_default(tmp_path, monkeypatch):
    from src.config.env import (
        find_active_dotenv_path,
        reload_env_settings,
        get_dynamic_env_value,
        settings,
    )
    from src.services.murf_tts import murf_tts, parse_voice_and_model
    from src.services.tts_service import TTSService
    from src.services.deepgram_stt_service import get_deepgram_api_key
    from src.services.sarvam_service import sarvam_service

    orig_env_path = find_active_dotenv_path()
    fake_env = tmp_path / ".env"
    fake_env.write_text(
        "\n".join([
            "MURF_API_KEY=ap2_test_dynamic_key_9999",
            "GEMINI_API_KEY=gemini_test_dynamic_key_8888",
            "DEEPGRAM_API_KEY=dg_test_dynamic_key_7777",
            "SARVAM_API_KEY=sarvam_test_dynamic_key_6666",
            "TTS_VOICE_ID=Anusha",
            "TTS_MODEL=Falcon",
        ]),
        encoding="utf-8",
    )

    # Simulate stale inherited OS env vars that must be overridden by .env
    monkeypatch.setenv("MURF_API_KEY", "stale_os_murf_key")
    monkeypatch.setenv("GEMINI_API_KEY", "stale_os_gemini_key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "stale_os_dg_key")
    monkeypatch.setenv("SARVAM_API_KEY", "stale_os_sarvam_key")

    try:
        # Simulate stuck Murf circuit breaker before startup reload
        TTSService._murf_disabled_until = time.monotonic() + 3600.0
        TTSService._murf_consecutive_failures = 3

        refreshed = reload_env_settings(dotenv_path=str(fake_env), force=True)
        assert refreshed.MURF_API_KEY == "ap2_test_dynamic_key_9999"
        assert settings.MURF_API_KEY == "ap2_test_dynamic_key_9999"
        assert get_dynamic_env_value("MURF_API_KEY") == "ap2_test_dynamic_key_9999"
        assert get_deepgram_api_key() == "dg_test_dynamic_key_7777"
        assert sarvam_service.api_key == "sarvam_test_dynamic_key_6666"

        # Startup initialization resets stuck circuit breaker cleanly
        from src.services.tts_service import tts_service
        monkeypatch.setenv("TTS_PROVIDER", "murf")
        tts_service.initialize_model()
        assert TTSService._murf_disabled_until == 0.0
        assert TTSService._murf_consecutive_failures == 0

        # Murf modelVersion must default to GEN3 even when TTS_MODEL=Falcon
        api_key, voice_id, model_ver = murf_tts.get_credentials()
        assert api_key == "ap2_test_dynamic_key_9999"
        assert voice_id == "en-IN-isha"
        assert model_ver == "GEN3"
        assert parse_voice_and_model("Anusha", "Falcon") == ("en-IN-isha", "GEN3")
        assert parse_voice_and_model("ta-IN-iniya", "GEN1") == ("ta-IN-iniya", "GEN1")

        # Updating MURF_API_KEY again at runtime (without restart) resets cooldown
        TTSService._murf_disabled_until = time.monotonic() + 3600.0
        TTSService._murf_consecutive_failures = 3
        monkeypatch.setenv("MURF_API_KEY", "ap2_rotated_runtime_key_1234")
        new_key, _, _ = murf_tts.get_credentials()
        assert new_key == "ap2_rotated_runtime_key_1234"
        assert TTSService._murf_disabled_until == 0.0
        assert TTSService._murf_consecutive_failures == 0
    finally:
        monkeypatch.undo()
        reload_env_settings(dotenv_path=orig_env_path, force=True)
        TTSService._murf_disabled_until = 0.0
        TTSService._murf_consecutive_failures = 0


def test_ai_service_syncs_clients_and_clears_cooldowns_on_key_change(monkeypatch):
    from src.services.ai_service import AIService
    from src.config.env import find_active_dotenv_path, reload_env_settings

    orig_env_path = find_active_dotenv_path()
    created_keys = []

    class DummyClient:
        def __init__(self, api_key=None):
            self.api_key = api_key
            created_keys.append(api_key)

    try:
        monkeypatch.setenv("GEMINI_API_KEY", "gem_key_alpha_1111")
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        with patch("src.services.ai_service.genai") as mock_genai:
            mock_genai.Client.side_effect = lambda api_key: DummyClient(api_key=api_key)
            svc = AIService()
            assert svc.gemini_client is not None
            assert svc.gemini_client.api_key == "gem_key_alpha_1111"

            # Simulate exhausted model cooldown
            svc._exhausted_gemini_models["gemini-3.5-flash-lite"] = time.monotonic() + 1800.0

            # Rotate key -> _get_provider() must rebuild client and clear cooldown
            monkeypatch.setenv("GEMINI_API_KEY", "gem_key_beta_2222")
            provider = svc._get_provider()
            assert provider == "gemini"
            assert svc.gemini_client.api_key == "gem_key_beta_2222"
            assert svc._exhausted_gemini_models == {}
            assert created_keys == ["gem_key_alpha_1111", "gem_key_beta_2222"]
    finally:
        monkeypatch.undo()
        reload_env_settings(dotenv_path=orig_env_path, force=True)


def _make_valid_wav_bytes(sample_rate: int = 16000, duration_ms: int = 80) -> bytes:
    import io
    import struct
    import wave

    n_samples = int(sample_rate * duration_ms / 1000)
    pcm = b"".join(struct.pack("<h", 1200 if (i % 8) < 4 else -1200) for i in range(n_samples))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_sarvam_tts_integration_tamil_tanglish_and_config_validation(monkeypatch):
    import base64
    from unittest.mock import MagicMock
    from src.services.sarvam_service import SarvamService

    svc = SarvamService()
    wav_bytes = _make_valid_wav_bytes(sample_rate=16000, duration_ms=100)
    b64_audio = base64.b64encode(wav_bytes).decode("ascii")

    # 1. Rejects Murf-specific Anusha / Falcon settings instead of silently mapping
    bad_model = svc.synthesize_tts_with_metadata("Hello", language="ta", voice_id="ishita", model="Falcon")
    assert bad_model["audio_bytes"] == b""
    assert bad_model["api_status"] == "invalid_config"
    assert "Murf" in bad_model["error"]

    bad_voice = svc.synthesize_tts_with_metadata("Hello", language="ta", voice_id="Anusha", model="bulbul:v3")
    assert bad_voice["audio_bytes"] == b""
    assert bad_voice["api_status"] == "invalid_config"
    assert "Anusha" in bad_voice["error"]

    # 2. Tamil native script and Tanglish synthesis hit POST /text-to-speech with api-subscription-key
    captured = []
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {"audios": [b64_audio], "request_id": "req_sarvam_1"}

    mock_client_instance = MagicMock()
    def _fake_post(url, headers=None, json=None):
        captured.append((url, headers, json))
        return mock_resp
    mock_client_instance.post.side_effect = _fake_post
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_client_instance
    mock_cm.__exit__.return_value = False

    env_prod = {k: v for k, v in __import__("os").environ.items() if k not in ("PYTEST_CURRENT_TEST",)}
    env_prod.update({
        "APP_ENV": "production",
        "SARVAM_API_KEY": "sk_sarvam_secret_test_key",
        "SARVAM_BASE_URL": "https://api.sarvam.ai",
        "SARVAM_TTS_MODEL": "bulbul:v3",
        "SARVAM_TTS_VOICE_ID": "ishita",
    })
    with patch.dict("os.environ", env_prod, clear=True), \
         patch("src.services.sarvam_service.httpx.Client", return_value=mock_cm):
        # Tamil native script
        res_ta = svc.synthesize_tts_with_metadata("வணக்கம்! எப்படி help பண்ணலாம்?", language="ta")
        assert res_ta["api_status"] == "200"
        assert res_ta["audio_bytes"] == wav_bytes
        # Tanglish input
        res_tanglish = svc.synthesize_tts_with_metadata("Vanakkam! Appointment book pannalama?", language="tanglish")
        assert res_tanglish["api_status"] == "200"
        assert res_tanglish["audio_bytes"] == wav_bytes

    assert len(captured) == 2
    for url, headers, payload in captured:
        assert url == "https://api.sarvam.ai/text-to-speech"
        assert headers["api-subscription-key"] == "sk_sarvam_secret_test_key"
        assert payload["target_language_code"] == "ta-IN"
        assert payload["model"] == "bulbul:v3"
        assert payload["speaker"] == "ishita"
        assert payload["pace"] == 1.08

    # 3. Decode real WAV output -> PCMU/PCM16 conversion & 20ms RTP framing
    from src.services.sip_call_handler import convert_tts_to_pcmu_and_pcm16
    pcmu, pcm16 = convert_tts_to_pcmu_and_pcm16(wav_bytes, tts_provider="sarvam")
    assert len(pcmu) > 400
    assert len(pcm16) == len(pcmu) * 2


def test_explicit_provider_routing_no_silent_gtts_and_honest_diagnostics(monkeypatch, caplog):
    import logging
    from src.services.tts_service import TTSService
    from src.services.language_service import language_service
    from src.services.sarvam_service import sarvam_service

    svc = TTSService()
    TTSService._murf_disabled_until = 0.0
    TTSService._murf_consecutive_failures = 0

    env_prod = {k: v for k, v in __import__("os").environ.items() if k not in ("PYTEST_CURRENT_TEST",)}
    env_prod.update({
        "APP_ENV": "production",
        "TTS_PROVIDER": "murf",
        "TTS_ENGLISH_PROVIDER": "murf",
        "TTS_TAMIL_PROVIDER": "sarvam",
        "SARVAM_TTS_TAMIL_VOICE_ID": "ishita",
        "SARVAM_TTS_MODEL": "bulbul:v3",
        "TTS_FALLBACK_ENABLED": "false",
        "MURF_MODEL_VERSION": "GEN3",
    })
    async def _fake_to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    async def _fake_wait_for(coro, timeout=None):
        return await coro

    with patch.dict("os.environ", env_prod, clear=True), \
         patch("src.services.tts_service.asyncio.to_thread", side_effect=_fake_to_thread), \
         patch("src.services.tts_service.asyncio.wait_for", side_effect=_fake_wait_for):
        # Language routing check: en -> murf GEN3, ta -> sarvam bulbul:v3
        v_en, m_en, p_en = language_service.get_tts_voice_and_model("en")
        v_ta, m_ta, p_ta = language_service.get_tts_voice_and_model("ta")
        assert p_en == "murf" and m_en == "GEN3"
        assert p_ta == "sarvam" and m_ta == "bulbul:v3" and v_ta == "ishita"

        # 1. When Murf fails and TTS_FALLBACK_ENABLED=false, do NOT silently switch to gTTS
        with patch.object(murf_tts_mod.murf_tts, "get_credentials", return_value=("k", "en-IN-isha", "GEN3")), \
             patch.object(murf_tts_mod.murf_tts, "synthesize", return_value=b"") as mock_murf, \
             patch.object(svc, "_synthesize_gtts", return_value=b"GTTS_FAKE") as mock_gtts:
            murf_tts_mod.murf_tts.last_synthesis_meta = {
                "provider": "murf", "voice_id": "en-IN-isha", "model": "GEN3",
                "api_status": "400", "latency_ms": 120.0, "error": "HTTP 400",
            }
            res = _drive_coro(svc.synthesize_speech_async_with_metadata("Hello", language="en"))
            assert mock_murf.called
            assert not mock_gtts.called
            assert res.audio_bytes == b""
            assert res.requested_provider == "murf"
            assert res.actual_provider == "none"

        # 2. When TTS_FALLBACK_ENABLED=true, log actual_provider=gtts (NEVER provider=murf status=success)
        with patch.dict("os.environ", {"TTS_FALLBACK_ENABLED": "true"}, clear=False):
            caplog.clear()
            with caplog.at_level(logging.INFO):
                with patch.object(murf_tts_mod.murf_tts, "get_credentials", return_value=("k", "en-IN-isha", "GEN3")), \
                     patch.object(murf_tts_mod.murf_tts, "synthesize", return_value=b""), \
                     patch.object(svc, "_synthesize_gtts", return_value=b"GTTS_VALID_AUDIO_" + b"x" * 60):
                    res_fb = _drive_coro(svc.synthesize_speech_async_with_metadata("Fallback check", language="en"))
        assert res_fb.requested_provider == "murf"
        assert res_fb.actual_provider == "gtts"
        assert res_fb.fallback_used is True
        assert "actual_provider=gtts" in caplog.text
        assert "provider=murf status=success" not in caplog.text

        # 3. Tamil explicitly routes to Sarvam (not Murf or gTTS)
        wav_bytes = _make_valid_wav_bytes(sample_rate=16000, duration_ms=60)
        with patch.object(sarvam_service, "synthesize_tts_with_metadata", return_value={
            "audio_bytes": wav_bytes,
            "provider": "sarvam",
            "model": "bulbul:v3",
            "voice_id": "ishita",
            "language": "ta-IN",
            "api_status": "200",
            "latency_ms": 95.0,
            "error": "",
        }) as mock_sarvam:
            res_ta = _drive_coro(svc.synthesize_speech_async_with_metadata("வணக்கம்", language="ta"))
        assert mock_sarvam.called
        assert res_ta.requested_provider == "sarvam"
        assert res_ta.actual_provider == "sarvam"
        assert res_ta.audio_bytes == wav_bytes

    TTSService._murf_disabled_until = 0.0
    TTSService._murf_consecutive_failures = 0


def test_murf_upgrades_gen2_to_gen3_and_retries_http_400_for_tamil():
    import io
    import json
    import urllib.error
    from unittest.mock import MagicMock

    sent_payloads = []
    wav_bytes = _make_valid_wav_bytes(sample_rate=16000, duration_ms=100)

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        sent_payloads.append((getattr(req, "full_url", str(req)), body))
        if body.get("modelVersion") == "GEN1":
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"Invalid value GEN1 for ModelVersion. Possible values: GEN3"}'),
            )
        resp_cm = MagicMock()
        resp_mock = MagicMock()
        resp_mock.read.return_value = wav_bytes
        resp_cm.__enter__.return_value = resp_mock
        resp_cm.__exit__.return_value = False
        return resp_cm

    env_prod = {k: v for k, v in __import__("os").environ.items() if k not in ("PYTEST_CURRENT_TEST",)}
    env_prod.update({"APP_ENV": "production"})

    with patch.dict("os.environ", env_prod, clear=True), \
         patch.object(murf_tts_mod.murf_tts, "get_credentials", return_value=("k", "en-IN-isha", "GEN3")), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        murf_tts_mod._TTS_CACHE.clear()
        # 1. Passing deprecated Gen2 upgrades directly to GEN3 before HTTP call
        out_en = murf_tts_mod.murf_tts.synthesize("Hello", voice_id="en-IN-isha", model="Gen2", format="WAV")
        assert out_en == wav_bytes
        assert sent_payloads[0][1]["modelVersion"] == "GEN3"

        # 2. If Tamil voice tries GEN1 and Murf responds HTTP 400 GEN3-only, retries with GEN3
        sent_payloads.clear()
        murf_tts_mod._TTS_CACHE.clear()
        # /v1/speech/generate returns JSON encodedAudio
        import base64
        gen_b64 = base64.b64encode(wav_bytes).decode("ascii")
        def fake_gen_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            sent_payloads.append((req.full_url, body))
            if body.get("modelVersion") == "GEN1":
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b'{"error":"Invalid value GEN1 for ModelVersion. Possible values: GEN3"}'),
                )
            resp_cm = MagicMock()
            resp_mock = MagicMock()
            resp_mock.read.return_value = json.dumps({"encodedAudio": gen_b64}).encode("utf-8")
            resp_cm.__enter__.return_value = resp_mock
            resp_cm.__exit__.return_value = False
            return resp_cm

        with patch("urllib.request.urlopen", side_effect=fake_gen_urlopen):
            out_ta = murf_tts_mod.murf_tts.synthesize("வணக்கம்", voice_id="ta-IN-iniya", model="GEN1", format="WAV")
        assert out_ta == wav_bytes
        assert [p[1]["modelVersion"] for p in sent_payloads] == ["GEN1", "GEN3"]
        assert sent_payloads[0][1]["rate"] == 8

    # Crisp short 2-sentence turn (<= 140 chars) must stay in one chunk without split overhead
    short_turn = "Sure, I can schedule a demo for you. May I have your preferred date and time?"
    assert len(_split_tts_chunks(short_turn)) == 1


def test_stt_llm_tts_latency_optimizations_and_connection_reuse():
    from unittest.mock import MagicMock
    from src.services.sarvam_service import SarvamService

    # 1. STT supports ultra-fast 150ms override while keeping >=1000ms Deepgram utterance_end_ms contract
    dg_150 = DeepgramStreamingSession(call_id="dg_150", endpointing_ms=150)
    assert dg_150.endpointing_ms == 150
    assert dg_150.utterance_end_ms >= 1000

    # 2. Gemini config disables/minimizes thinking across Flash variants with tight 100-token cap
    for model_name in ("gemini-2.5-flash", "gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3-flash-preview"):
        cfg = ai_service._build_gemini_config(model_name, "Short prompt")
        assert cfg.max_output_tokens == 100
        assert getattr(cfg, "thinking_config", None) is not None

    # 3. Murf and Sarvam keep-alive HTTP clients reuse a single connection pool across calls
    c1 = murf_tts_mod._get_murf_http_client()
    c2 = murf_tts_mod._get_murf_http_client()
    assert c1 is not None and c1 is c2

    sarvam = SarvamService()
    s1 = sarvam._get_http_client()
    s2 = sarvam._get_http_client()
    assert s1 is not None and s1 is s2

    # 4. Murf keep-alive helper wraps HTTP errors and timeouts consistently
    fake_client = MagicMock()
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.content = b"AUDIO_DATA_BYTES"
    fake_client.post.return_value = fake_resp
    with patch("src.services.murf_tts._get_murf_http_client", return_value=fake_client):
        out = murf_tts_mod._murf_post_bytes("https://example.test/stream", b"{}", {"Content-Type": "application/json"}, 2.0)
    assert out == b"AUDIO_DATA_BYTES"










