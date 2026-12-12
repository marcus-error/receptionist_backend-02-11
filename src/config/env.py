"""
Central production configuration for the receptionist backend.

Place at:
    receptionist-backend/src/config/env.py

Secrets are loaded from environment variables / .env and are never returned
by API responses. OAuth access/refresh tokens should be encrypted before
persistent storage; this module exposes TOKEN_ENCRYPTION_KEY for that purpose.

Required/optional integrations:
- Twilio
- WhatsApp Cloud API
- Google OAuth
- Microsoft OAuth
- LLM
- STT
- TTS
- SMTP/email
- Database
- API authentication
- Webhook validation
- Background workers
- Production deployment
"""

import logging
import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_CANDIDATES = ("receptionist_backend-02-11/.env", "backend/.env", ".env")
_LAST_DOTENV_STATE: tuple[Optional[str], Optional[float]] = (None, None)
_PINNED_DOTENV_PATH: Optional[str] = None


def find_active_dotenv_path(explicit_path: Optional[str] = None) -> Optional[str]:
    """Return the first existing .env file path from explicit path, pinned path, or standard candidates."""
    if explicit_path and os.path.isfile(explicit_path):
        return str(Path(explicit_path).resolve())
    if _PINNED_DOTENV_PATH and os.path.isfile(_PINNED_DOTENV_PATH):
        return _PINNED_DOTENV_PATH
    for candidate in _ENV_CANDIDATES:
        if os.path.isfile(candidate):
            return str(Path(candidate).resolve())
    module_env = Path(__file__).resolve().parents[2] / ".env"
    if module_env.is_file():
        return str(module_env)
    return None


def sync_dotenv_if_changed(explicit_path: Optional[str] = None, force: bool = False) -> Optional[str]:
    """
    Load .env with override=True if forced or if the .env file changed on disk.
    Returns the active .env path if loaded.
    """
    global _LAST_DOTENV_STATE, _PINNED_DOTENV_PATH
    if explicit_path and os.path.isfile(explicit_path):
        _PINNED_DOTENV_PATH = str(Path(explicit_path).resolve())
    active_path = find_active_dotenv_path(explicit_path)
    if not active_path:
        if force:
            load_dotenv(override=True)
        return None
    try:
        mtime = os.path.getmtime(active_path)
    except OSError:
        mtime = None
    if force or _LAST_DOTENV_STATE != (active_path, mtime):
        load_dotenv(dotenv_path=active_path, override=True)
        _LAST_DOTENV_STATE = (active_path, mtime)
        return active_path
    return None


# Ensure .env overrides inherited shell env vars before Settings initialization
sync_dotenv_if_changed(force=True)


class Settings(BaseSettings):
    # ------------------------------------------------------------------
    # Application / database
    # ------------------------------------------------------------------
    APP_ENV: str = Field(default="development")
    APP_NAME: str = Field(default="AI Receptionist")
    APP_HOST: str = Field(default="0.0.0.0")
    APP_PORT: int = Field(default=8000)
    PORT: Optional[int] = Field(default=None)  # Railway dynamic PORT support

    @field_validator("PORT", mode="before")
    @classmethod
    def empty_port_to_none(cls, value):
        if value == "" or value is None:
            return None
        return value
    API_PREFIX: str = Field(default="/api/v1")
    DATABASE_URL: str = Field(default="sqlite:///./receptionist.db")
    DB_AUTO_CREATE: bool = Field(default=True)
    RAG_DATABASE_PATH: str = Field(default="./rag.sqlite")
    CHROMA_DB_PATH: str = Field(default="./chroma_db")

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def empty_db_to_default(cls, value):
        if not value:
            return "sqlite:///./receptionist.db"
        return value

    @field_validator("CHROMA_DB_PATH", mode="before")
    @classmethod
    def empty_chroma_to_default(cls, value):
        if not value:
            return "./chroma_db"
        return value

    # API authentication
    API_AUTH_ENABLED: bool = Field(default=True)
    API_SECRET_KEY: str = Field(default="")
    JWT_SECRET_KEY: str = Field(default="")
    JWT_ALGORITHM: str = Field(default="HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60)

    # Secure credential/token encryption
    TOKEN_ENCRYPTION_KEY: str = Field(default="")
    CREDENTIAL_ENCRYPTION_ENABLED: bool = Field(default=True)

    # ------------------------------------------------------------------
    # Twilio (Legacy - Preserved)
    # ------------------------------------------------------------------
    TWILIO_ACCOUNT_SID: Optional[str] = None
    TWILIO_AUTH_TOKEN: Optional[str] = None
    TWILIO_PHONE_NUMBER: Optional[str] = None
    TWILIO_PHONE_NUMBER_SID: Optional[str] = None
    TWILIO_API_KEY_SID: Optional[str] = None
    TWILIO_API_KEY_SECRET: Optional[str] = None
    TWILIO_WEBHOOK_URL: Optional[str] = None
    TWILIO_STATUS_CALLBACK_URL: Optional[str] = None
    TWILIO_RECORDING_CALLBACK_URL: Optional[str] = None

    # ------------------------------------------------------------------
    # SIP Telephony Configuration
    # ------------------------------------------------------------------
    SIP_HOST: Optional[str] = None
    SIP_ACCOUNT_NAME: Optional[str] = None
    SIP_SERVER: Optional[str] = None
    SIP_PROXY: Optional[str] = None
    SIP_USERNAME: Optional[str] = None
    SIP_DOMAIN: Optional[str] = None
    SIP_LOGIN: Optional[str] = None
    SIP_PASSWORD: Optional[str] = None
    SIP_DISPLAY_NAME: Optional[str] = None
    SIP_VOICEMAIL_NUMBER: Optional[str] = None
    SIP_DIALING_PREFIX: Optional[str] = None
    SIP_DIAL_PLAN: Optional[str] = None
    SIP_HIDE_CALLER_ID: str = "Disabled"
    SIP_MEDIA_ENCRYPTION: str = "Disabled"
    SIP_TRANSPORT: str = "UDP"
    SIP_PUBLIC_ADDRESS: str = "Auto"
    SIP_REGISTER_REFRESH: int = 300
    SIP_KEEP_ALIVE: int = 15
    SIP_PUBLISH_PRESENCE: bool = False
    SIP_ALLOW_IP_REWRITE: bool = False
    SIP_ICE: bool = False
    SIP_DISABLE_SESSION_TIMERS: bool = False
    SIP_PORT: int = 5060
    SIP_DID_NUMBER: Optional[str] = None
    SIP_WEBHOOK_BASE_URL: Optional[str] = None
    SIP_EXTENSION: Optional[str] = None
    SIP_WS_URL: Optional[str] = None
    STUN_SERVER: Optional[str] = None
    CALL_INACTIVITY_TIMEOUT_SECONDS: int = Field(default=600)

    # ------------------------------------------------------------------
    # WhatsApp Cloud API
    # ------------------------------------------------------------------
    WHATSAPP_ENABLED: bool = False
    WHATSAPP_ACCESS_TOKEN: Optional[str] = None
    WHATSAPP_PHONE_NUMBER_ID: Optional[str] = None
    WHATSAPP_WABA_ID: Optional[str] = None
    WHATSAPP_VERIFY_TOKEN: Optional[str] = None
    WHATSAPP_APP_SECRET: Optional[str] = None
    WHATSAPP_GRAPH_VERSION: str = "v23.0"
    WHATSAPP_LANGUAGE: str = "en_US"
    WHATSAPP_REMINDER_TEMPLATE: str = "appointment_reminder"

    # ------------------------------------------------------------------
    # Google OAuth
    # ------------------------------------------------------------------
    GOOGLE_CLIENT_ID: Optional[str] = None
    GOOGLE_CLIENT_SECRET: Optional[str] = None
    GOOGLE_REDIRECT_URI: Optional[str] = None
    GOOGLE_SCOPES: str = (
        "https://www.googleapis.com/auth/calendar "
        "https://www.googleapis.com/auth/userinfo.email"
    )

    # ------------------------------------------------------------------
    # Microsoft OAuth
    # ------------------------------------------------------------------
    MICROSOFT_CLIENT_ID: Optional[str] = None
    MICROSOFT_CLIENT_SECRET: Optional[str] = None
    MICROSOFT_REDIRECT_URI: Optional[str] = None
    MICROSOFT_TENANT_ID: str = "common"

    # ------------------------------------------------------------------
    # LLM (Gemini / Mistral / xAI Grok / Ollama)
    # ------------------------------------------------------------------
    LLM_PROVIDER: str = "gemini"  # "gemini", "mistral", "xai", "grok", "ollama", "openai"
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    MISTRAL_API_KEY: Optional[str] = None
    MISTRAL_MODEL: str = "mistral-tiny"
    MISTRAL_BASE_URL: str = "https://api.mistral.ai/v1"
    XAI_API_KEY: Optional[str] = None
    XAI_MODEL: str = "grok-4.6"
    XAI_BASE_URL: str = "https://api.x.ai/v1"
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_MODEL: str = "llama3.2"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-3-5-sonnet-latest"

    # ------------------------------------------------------------------
    # RAG & Embeddings Configuration
    # ------------------------------------------------------------------
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.35
    ORGANIZATION_ID: str = "default_org"

    # ------------------------------------------------------------------
    # STT (Deepgram Streaming / Open-Source Fallback)
    # ------------------------------------------------------------------
    STT_PROVIDER: str = "deepgram"  # "deepgram", "faster-whisper", "whisper", "local"
    DEEPGRAM_API_KEY: Optional[str] = None
    DEEPGRAM_MODEL: str = "nova-3"
    DEEPGRAM_LANGUAGE: str = "en"
    DEEPGRAM_ENDPOINTING_MS: int = 300
    DEEPGRAM_UTTERANCE_END_MS: int = 1000
    STT_MODEL_SIZE: str = "tiny"
    STT_API_KEY: Optional[str] = None
    WHISPER_MODEL: str = "tiny"
    CUSTOMER_SILENCE_END_MS: int = Field(default=400)
    # Maximum idle time (seconds) before a live call is gracefully ended.
    # Default: 600s (10 minutes). Configurable via CALL_INACTIVITY_TIMEOUT_SECONDS in .env
    CALL_INACTIVITY_TIMEOUT_SECONDS: int = Field(default=600)


    # ------------------------------------------------------------------
    # NLP / Intent Detection (Local Open-Source)
    # ------------------------------------------------------------------
    NLP_MODEL: str = "local"

    # ------------------------------------------------------------------
    # Sarvam AI (Indian Multilingual Speech / Translation / LLM)
    # ------------------------------------------------------------------
    SARVAM_API_KEY: Optional[str] = None
    SARVAM_BASE_URL: str = "https://api.sarvam.ai"
    SARVAM_TTS_ENDPOINT: str = "/text-to-speech"
    SARVAM_TTS_MODEL: str = "bulbul:v3"
    SARVAM_TTS_VOICE_ID: Optional[str] = None
    SARVAM_TTS_TAMIL_VOICE_ID: Optional[str] = None
    SARVAM_TTS_ENGLISH_VOICE_ID: Optional[str] = None
    SARVAM_TTS_PACE: float = 1.08

    # ------------------------------------------------------------------
    # Emotion Detection (External API only)
    # ------------------------------------------------------------------
    EMOTION_API_KEY: Optional[str] = None
    EMOTION_API_URL: Optional[str] = None
    EMOTION_API_TIMEOUT: float = 1.5

    # ------------------------------------------------------------------
    # TTS Configuration (Murf AI / Sarvam AI / ElevenLabs / Local)
    # ------------------------------------------------------------------
    TTS_PROVIDER: str = "murf"  # "murf", "sarvam", "elevenlabs", "local", "gtts"
    TTS_ENGLISH_PROVIDER: Optional[str] = None
    TTS_ENGLISH_VOICE_ID: Optional[str] = None
    TTS_TAMIL_PROVIDER: Optional[str] = None
    TTS_TAMIL_VOICE_ID: Optional[str] = None
    TTS_FALLBACK_ENABLED: bool = False
    TTS_FALLBACK_PROVIDER: str = "gtts"
    TTS_MODEL: str = "default"
    TTS_VOICE_ID: Optional[str] = None
    MURF_API_KEY: Optional[str] = None
    MURF_VOICE_ID: Optional[str] = None
    MURF_MODEL: str = "GEN3"
    MURF_MODEL_VERSION: str = "GEN3"
    MURF_API_URL: str = "https://api.murf.ai/v1/speech/generate"
    ELEVENLABS_API_KEY: Optional[str] = None
    ELEVENLABS_VOICE_ID: str = "p9aflnsbBe1o0aDeQa97"
    ELEVENLABS_MODEL_ID: str = "eleven_multilingual_v2"
    TTS_SPEECH_SPEED: float = 1.0
    MURF_VOICE_RATE: int = 8

    # ------------------------------------------------------------------
    # Email / SMTP
    # ------------------------------------------------------------------
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USERNAME: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None
    SMTP_FROM_EMAIL: Optional[str] = None
    SMTP_FROM_NAME: str = "AI Receptionist"
    SMTP_ENCRYPTION: str = "TLS"
    EMAIL_REMINDER_TEMPLATE: str = "appointment_reminder"

    # ------------------------------------------------------------------
    # Database & Privileged Provisioning
    # ------------------------------------------------------------------
    PROVISIONING_DATABASE_URL: Optional[str] = None

    # ------------------------------------------------------------------
    # Webhook security
    # ------------------------------------------------------------------
    WEBHOOK_VALIDATION_ENABLED: bool = True
    WEBHOOK_TIMESTAMP_TOLERANCE_SECONDS: int = 300
    TWILIO_ENABLED: bool = False
    TWILIO_VALIDATE_SIGNATURE: bool = True

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = (
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    LOG_FILE: Optional[str] = None

    # ------------------------------------------------------------------
    # Background workers / reminders
    # ------------------------------------------------------------------
    REMINDER_WORKER_ENABLED: bool = True
    REMINDER_WORKER_INTERVAL_SECONDS: int = 60
    REMINDER_MAX_ATTEMPTS: int = 3

    # ------------------------------------------------------------------
    # Production deployment
    # ------------------------------------------------------------------
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:5174,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:5174,http://127.0.0.1:3000"
    TRUSTED_HOSTS: str = "localhost,127.0.0.1"
    FORWARDED_ALLOW_IPS: str = "*"
    HTTPS_REQUIRED: bool = False
    TIMEZONE: str = Field(default="Asia/Kolkata")
    BUSINESS_TIMEZONE: str = Field(default="Asia/Kolkata")

    model_config = SettingsConfigDict(
        env_file=("receptionist_backend-02-11/.env", "backend/.env", ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("APP_ENV")
    @classmethod
    def validate_environment(cls, value):
        value = value.lower().strip()
        allowed = {"development", "test", "staging", "production"}
        if value not in allowed:
            raise ValueError(f"APP_ENV must be one of {sorted(allowed)}")
        return value

    @field_validator("TTS_SPEECH_SPEED")
    @classmethod
    def validate_speed(cls, value):
        return max(0.5, min(2.0, value))

    @field_validator("MURF_VOICE_RATE")
    @classmethod
    def validate_murf_rate(cls, value):
        return max(-50, min(50, int(value)))

    @field_validator("SARVAM_TTS_PACE")
    @classmethod
    def validate_sarvam_pace(cls, value):
        return max(0.5, min(2.0, float(value)))

    @property
    def cors_origins(self) -> list[str]:
        return [x.strip() for x in self.CORS_ORIGINS.split(",") if x.strip()]

    @property
    def trusted_hosts(self) -> list[str]:
        return [x.strip() for x in self.TRUSTED_HOSTS.split(",") if x.strip()]

    def validate_production_security(self):
        """
        Fail fast on unsafe production defaults.

        Development may use local defaults, but production must explicitly
        provide authentication/encryption/webhook secrets.
        """
        if self.APP_ENV != "production":
            return

        missing = []
        if self.API_AUTH_ENABLED and not self.API_SECRET_KEY:
            missing.append("API_SECRET_KEY")
        if self.API_AUTH_ENABLED and not self.JWT_SECRET_KEY:
            missing.append("JWT_SECRET_KEY")
        if self.CREDENTIAL_ENCRYPTION_ENABLED and not self.TOKEN_ENCRYPTION_KEY:
            missing.append("TOKEN_ENCRYPTION_KEY")

        if self.WEBHOOK_VALIDATION_ENABLED:
            if self.WHATSAPP_ENABLED:
                if not self.WHATSAPP_VERIFY_TOKEN:
                    missing.append("WHATSAPP_VERIFY_TOKEN")
            if self.TWILIO_ENABLED and self.TWILIO_VALIDATE_SIGNATURE:
                if not self.TWILIO_ACCOUNT_SID:
                    missing.append("TWILIO_ACCOUNT_SID")
                if not self.TWILIO_AUTH_TOKEN:
                    missing.append("TWILIO_AUTH_TOKEN")

        if missing:
            raise RuntimeError(
                "Missing required production security settings: "
                + ", ".join(missing)
            )


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_production_security()
    return settings


settings = get_settings()


def mask_secret_status(value: Optional[str]) -> str:
    """Return a non-secret status string for logging key availability without exposing secrets."""
    val = (value or "").strip()
    if not val:
        return "unset"
    if len(val) <= 8:
        return f"set(len={len(val)})"
    return f"set(len={len(val)}, tail=***{val[-4:]})"


def reload_env_settings(dotenv_path: Optional[str] = None, force: bool = True) -> Settings:
    """
    Reload .env with override=True, clear @lru_cache on get_settings, and refresh
    the shared `settings` singleton in-place so all callers see updated keys.
    """
    sync_dotenv_if_changed(explicit_path=dotenv_path, force=force)
    get_settings.cache_clear()
    fresh = get_settings()
    settings.__dict__.update(fresh.__dict__)
    return settings


def get_dynamic_env_value(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Dynamically resolve the latest config/API key value at call time.
    Automatically syncs .env (override=True) if changed on disk, then checks live
    os.environ before falling back to cached settings and default.
    """
    if sync_dotenv_if_changed(force=False):
        get_settings.cache_clear()
        fresh = get_settings()
        settings.__dict__.update(fresh.__dict__)

    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    attr_val = getattr(settings, key, None)
    if attr_val is not None and str(attr_val).strip():
        return str(attr_val).strip()

    return default


def get_dynamic_bool_value(key: str, default: bool = False) -> bool:
    """Resolve a boolean environment/settings flag dynamically."""
    raw = get_dynamic_env_value(key)
    if raw is None:
        return bool(default)
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return bool(default)


def configure_logging():
    """Configure application-wide structured-enough logging."""
    handlers = [logging.StreamHandler()]

    if settings.LOG_FILE:
        handlers.append(logging.FileHandler(settings.LOG_FILE, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format=settings.LOG_FORMAT,
        handlers=handlers,
        force=True,
    )


def generate_secret(length: int = 48) -> str:
    """Generate a cryptographically secure secret for deployment setup."""
    return secrets.token_urlsafe(length)


def production_uvicorn_command() -> str:
    """
    Recommended production process command.

    For multiple processes, run a process manager/container orchestration layer
    and keep the reminder worker enabled in only one dedicated worker process
    to avoid duplicate reminder delivery.
    """
    port = settings.PORT or settings.APP_PORT
    return (
        f"uvicorn main:app --host {settings.APP_HOST} "
        f"--port {port} --workers {settings.WORKERS}"
    )


def migration_commands() -> dict:
    """
    Standard Alembic migration lifecycle.

    The application should use migrations in production rather than relying on
    create_all() for schema changes.
    """
    return {
        "create": "alembic revision --autogenerate -m \"schema update\"",
        "upgrade": "alembic upgrade head",
        "downgrade": "alembic downgrade -1",
    }
