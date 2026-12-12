"""
Multi-Tenant Database Provisioning & Strict Tenant Resolution Service.

Each organisation gets its own isolated database and encrypted connection record
stored in the central `tenant_databases` registry. Tenant resolution never falls
back to another organisation's database.
"""
import logging
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import quote_plus, urlparse

from fastapi import HTTPException, status
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config.database import Base, SessionLocal
from src.config.env import settings
from src.models.organization import Organization
from src.models.tenant_database import TenantDatabase
from src.utils.security import decrypt_secret, encrypt_secret

logger = logging.getLogger(__name__)


class TenantDatabaseError(RuntimeError):
    """Raised when a tenant database cannot be resolved, provisioned, or reached."""


def _slugify_org(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (name or "org").lower()).strip("_")
    return (cleaned[:24] or "org")


def _default_persistent_tenant_dir() -> Path:
    env_dir = os.environ.get("TENANT_DB_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    # Keep SQLite tenant DBs outside ephemeral release directories
    backend_root = Path(__file__).resolve().parent.parent.parent
    return (backend_root.parent / "callzenza_tenant_dbs").resolve()


def _sanitize_db_error(exc: Exception) -> str:
    """Strip any URL-embedded credentials before logging or returning an error."""
    return re.sub(r"://([^:/@\s]+):([^/@\s]+)@", r"://\1:***@", str(exc))


def _validate_sql_identifier(identifier: str, label: str = "identifier") -> str:
    if not identifier or not re.fullmatch(r"[A-Za-z0-9_]+", identifier):
        raise TenantDatabaseError(f"Unsafe or invalid SQL {label}: {identifier!r}")
    return identifier


def _register_all_models() -> None:
    """Ensure every SQLAlchemy model is registered on Base.metadata before create_all."""
    from src.models import appointment, call_log, knowledge_doc, staff, user  # noqa: F401
    from src.models import organization, permission, subscription, department  # noqa: F401
    from src.models import settings as settings_model  # noqa: F401
    from src.models import twilio_config, sip_config  # noqa: F401
    from src.models import email_config, whatsapp_config, calendar_config, gemini_account  # noqa: F401
    from src.models import workflow, lead, webhook, audit_log, block_time  # noqa: F401
    from src.models import tenant_database, crm, conversation_message  # noqa: F401
    from src.services.reminder_service import Reminder  # noqa: F401


def _configure_sqlite_engine(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        try:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
            except Exception:
                pass
            try:
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=5000")
                cursor.execute("PRAGMA foreign_keys=ON")
            except Exception:
                pass
            cursor.close()
        except Exception:
            pass


def _build_engine_for_url(db_url: str) -> Engine:
    if db_url.startswith("sqlite"):
        eng = create_engine(
            db_url,
            connect_args={"check_same_thread": False, "timeout": 15},
            echo=False,
        )
        _configure_sqlite_engine(eng)
        return eng
    return create_engine(db_url, pool_pre_ping=True, echo=False)


def _sync_schema(target_engine: Engine) -> None:
    """Create tables and apply additive column migrations on a tenant database."""
    _register_all_models()
    Base.metadata.create_all(bind=target_engine)
    inspector = inspect(target_engine)
    existing_tables = inspector.get_table_names()
    with target_engine.begin() as conn:
        for table_name, table in Base.metadata.tables.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            for col in table.columns:
                if col.name not in existing_cols:
                    col_type = col.type.compile(target_engine.dialect)
                    default_str = ""
                    if col.default is not None and col.default.arg is not None:
                        if isinstance(col.default.arg, (str, int, float, bool)):
                            val = col.default.arg
                            if isinstance(val, bool):
                                val = 1 if val else 0
                            elif isinstance(val, str):
                                val = f"'{val}'"
                            default_str = f" DEFAULT {val}"
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col.name} {col_type}{default_str}"))


class TenantDBManager:
    """Manages isolated per-organisation database engines and sessions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engines: Dict[int, Engine] = {}
        self._session_factories: Dict[int, sessionmaker] = {}
        self._tenant_dir = _default_persistent_tenant_dir()

    def set_tenant_root_dir(self, path: Path) -> None:
        with self._lock:
            self._tenant_dir = Path(path)

    def clear_cache(self, org_id: Optional[int] = None) -> None:
        with self._lock:
            if org_id is None:
                for eng in self._engines.values():
                    try:
                        eng.dispose()
                    except Exception:
                        pass
                self._engines.clear()
                self._session_factories.clear()
            else:
                oid = int(org_id)
                eng = self._engines.pop(oid, None)
                self._session_factories.pop(oid, None)
                if eng is not None:
                    try:
                        eng.dispose()
                    except Exception:
                        pass

    def _build_tenant_connection_spec(
        self,
        org: Organization,
        existing_db_name: Optional[str] = None,
    ) -> dict:
        base_url = settings.DATABASE_URL
        slug = _slugify_org(org.name)
        default_db_name = f"callzenza_org_{int(org.id)}_{slug}"
        db_name = (existing_db_name or default_db_name).strip()

        if base_url.startswith("sqlite"):
            self._tenant_dir.mkdir(parents=True, exist_ok=True)
            db_filename = db_name if db_name.endswith(".db") else f"org_{int(org.id)}_{slug}.db"
            db_file = (self._tenant_dir / db_filename).resolve()
            tenant_url = f"sqlite:///{db_file}".replace("\\", "/")
            return {
                "db_driver": "sqlite",
                "db_name": db_file.name,
                "db_host": "localhost",
                "db_port": None,
                "db_username": f"tenant_{int(org.id)}",
                "db_password": secrets.token_urlsafe(24),
                "db_url": tenant_url,
            }

        db_name = _validate_sql_identifier(db_name, "database name")
        prov_url = (
            os.environ.get("PROVISIONING_DATABASE_URL", "").strip()
            or (getattr(settings, "PROVISIONING_DATABASE_URL", None) or "").strip()
        )
        if not prov_url:
            if getattr(settings, "APP_ENV", "development") == "production":
                raise TenantDatabaseError(
                    "PROVISIONING_DATABASE_URL is required for privileged tenant database provisioning."
                )
            prov_url = base_url

        parsed = urlparse(prov_url)
        app_parsed = urlparse(base_url)
        if not parsed.scheme or not parsed.hostname or not parsed.username:
            raise TenantDatabaseError("PROVISIONING_DATABASE_URL is invalid or missing connection credentials.")

        app_family = (app_parsed.scheme or parsed.scheme).split("+")[0].lower()
        prov_family = parsed.scheme.split("+")[0].lower()
        if app_family != prov_family:
            raise TenantDatabaseError(
                f"PROVISIONING_DATABASE_URL dialect '{prov_family}' does not match DATABASE_URL dialect '{app_family}'."
            )

        scheme = app_parsed.scheme or parsed.scheme
        host = app_parsed.hostname or parsed.hostname or "localhost"
        port = app_parsed.port or parsed.port
        tenant_user = _validate_sql_identifier(f"cz_org_{int(org.id)}", "tenant username")
        tenant_pass = secrets.token_urlsafe(24)
        enc_user = quote_plus(tenant_user)
        enc_pass = quote_plus(tenant_pass)

        if "mysql" in scheme:
            admin_eng = create_engine(prov_url, pool_pre_ping=True)
            try:
                with admin_eng.begin() as conn:
                    conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
                    conn.execute(text(f"CREATE USER IF NOT EXISTS '{tenant_user}'@'%' IDENTIFIED BY :pwd"), {"pwd": tenant_pass})
                    # Re-sync password safely if user already existed from a partial run or credential mismatch
                    conn.execute(text(f"ALTER USER '{tenant_user}'@'%' IDENTIFIED BY :pwd"), {"pwd": tenant_pass})
                    conn.execute(
                        text(
                            f"GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX, REFERENCES "
                            f"ON `{db_name}`.* TO '{tenant_user}'@'%'"
                        )
                    )
                    conn.execute(text("FLUSH PRIVILEGES"))
            except Exception as exc:
                raise TenantDatabaseError(
                    f"MySQL tenant provisioning failed for org {org.id}: {_sanitize_db_error(exc)}"
                ) from exc
            finally:
                admin_eng.dispose()
            port_part = f":{port}" if port else ""
            tenant_url = f"{scheme}://{enc_user}:{enc_pass}@{host}{port_part}/{db_name}"
            return {
                "db_driver": "mysql",
                "db_name": db_name,
                "db_host": host,
                "db_port": port or 3306,
                "db_username": tenant_user,
                "db_password": tenant_pass,
                "db_url": tenant_url,
            }

        # PostgreSQL: create dedicated least-privilege role and database via restricted provisioning connection
        admin_eng = create_engine(prov_url, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
        try:
            with admin_eng.connect() as conn:
                role_exists = conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": tenant_user}).first()
                if not role_exists:
                    conn.execute(text(f'CREATE ROLE "{tenant_user}" WITH LOGIN PASSWORD :pwd'), {"pwd": tenant_pass})
                else:
                    conn.execute(text(f'ALTER ROLE "{tenant_user}" WITH LOGIN PASSWORD :pwd'), {"pwd": tenant_pass})

                db_exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": db_name}).first()
                if not db_exists:
                    conn.execute(text(f'CREATE DATABASE "{db_name}" OWNER "{tenant_user}"'))
                else:
                    conn.execute(text(f'ALTER DATABASE "{db_name}" OWNER TO "{tenant_user}"'))
                conn.execute(text(f'GRANT ALL PRIVILEGES ON DATABASE "{db_name}" TO "{tenant_user}"'))
        except Exception as exc:
            raise TenantDatabaseError(
                f"PostgreSQL tenant provisioning failed for org {org.id}: {_sanitize_db_error(exc)}"
            ) from exc
        finally:
            admin_eng.dispose()

        port_part = f":{port}" if port else ""
        tenant_url = f"{scheme}://{enc_user}:{enc_pass}@{host}{port_part}/{db_name}"
        return {
            "db_driver": scheme.split("+")[0],
            "db_name": db_name,
            "db_host": host,
            "db_port": port or 5432,
            "db_username": tenant_user,
            "db_password": tenant_pass,
            "db_url": tenant_url,
        }

    def provision_tenant_database(
        self,
        org: Organization,
        central_db: Session,
        admin_user=None,
        defer_activation: bool = False,
    ) -> TenantDatabase:
        """
        Idempotently provision an isolated database for `org` with explicit
        provisioning -> active / failed state transitions and connectivity verification.
        Handles partial DB creation, existing DB users, credential mismatches, and retries safely.
        """
        existing = central_db.query(TenantDatabase).filter(
            TenantDatabase.organization_id == org.id
        ).first()
        if existing and existing.status == "active" and not defer_activation:
            # Verify connectivity before returning existing active record
            try:
                self.get_tenant_session_factory(org.id, central_db=central_db)
                return existing
            except TenantDatabaseError:
                self.clear_cache(org.id)

        spec = None
        if existing and existing.db_url_encrypted:
            candidate_url = decrypt_secret(existing.db_url_encrypted) or existing.db_url_encrypted
            if candidate_url:
                try:
                    probe_eng = _build_engine_for_url(candidate_url)
                    try:
                        if candidate_url.startswith("sqlite:///"):
                            if not Path(candidate_url.replace("sqlite:///", "", 1)).exists():
                                raise TenantDatabaseError("SQLite tenant file missing")
                        with probe_eng.connect() as conn:
                            conn.execute(text("SELECT 1"))
                    finally:
                        probe_eng.dispose()
                    spec = {
                        "db_driver": existing.db_driver,
                        "db_name": existing.db_name,
                        "db_host": existing.db_host,
                        "db_port": existing.db_port,
                        "db_username": existing.db_username,
                        "db_password": decrypt_secret(existing.db_password_encrypted) or "",
                        "db_url": candidate_url,
                    }
                except Exception:
                    self.clear_cache(org.id)
                    spec = None

        if spec is None:
            spec = self._build_tenant_connection_spec(
                org,
                existing_db_name=existing.db_name if existing else None,
            )

        enc_url = encrypt_secret(spec["db_url"]) or spec["db_url"]
        enc_pass = encrypt_secret(spec["db_password"]) or ""

        if existing:
            existing.db_driver = spec["db_driver"]
            existing.db_name = spec["db_name"]
            existing.db_host = spec["db_host"]
            existing.db_port = spec["db_port"]
            existing.db_username = spec["db_username"]
            existing.db_password_encrypted = enc_pass
            existing.db_url_encrypted = enc_url
            existing.status = "provisioning"
            record = existing
        else:
            record = TenantDatabase(
                organization_id=org.id,
                db_driver=spec["db_driver"],
                db_name=spec["db_name"],
                db_host=spec["db_host"],
                db_port=spec["db_port"],
                db_username=spec["db_username"],
                db_password_encrypted=enc_pass,
                db_url_encrypted=enc_url,
                status="provisioning",
            )
            central_db.add(record)
        central_db.commit()
        central_db.refresh(record)

        tenant_engine = _build_engine_for_url(spec["db_url"])
        try:
            _sync_schema(tenant_engine)
            with tenant_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            TenantSession = sessionmaker(autocommit=False, autoflush=False, bind=tenant_engine)
            tdb = TenantSession()
            try:
                if not tdb.query(Organization).filter(Organization.id == org.id).first():
                    tdb.add(Organization(
                        id=org.id,
                        name=org.name,
                        organization_type=org.organization_type,
                        status=org.status,
                        is_protected=bool(org.is_protected),
                        official_email=org.official_email,
                        contact_person=org.contact_person,
                        kyc_status=org.kyc_status,
                    ))
                    tdb.commit()
                if admin_user is not None:
                    self.sync_user_to_tenant_db(admin_user, tdb)
            finally:
                tdb.close()
        except Exception as exc:
            self.clear_cache(org.id)
            try:
                tenant_engine.dispose()
            except Exception:
                pass
            try:
                record.status = "failed"
                central_db.commit()
            except Exception:
                central_db.rollback()
            raise TenantDatabaseError(
                f"Failed to provision tenant database for org {org.id}: {_sanitize_db_error(exc)}"
            ) from exc

        if defer_activation:
            record.status = "provisioning"
        else:
            record.status = "active"
            record.last_migrated_at = datetime.now(timezone.utc)
        central_db.commit()
        central_db.refresh(record)

        if not defer_activation:
            with self._lock:
                self._engines[int(org.id)] = tenant_engine
                self._session_factories[int(org.id)] = sessionmaker(
                    autocommit=False, autoflush=False, bind=tenant_engine
                )

        logger.info(f"[TENANT_DB] Provisioned isolated DB '{spec['db_name']}' for org_id={org.id} status={record.status}")
        return record

    @staticmethod
    def sync_user_to_tenant_db(user, tenant_db: Session) -> None:
        from src.models.user import User
        existing = tenant_db.query(User).filter(User.id == user.id).first()
        is_active_val = getattr(user, "is_active", 1)
        if is_active_val is None:
            is_active_val = 1
        pwd_hash = getattr(user, "password_hash", None) or "!central-auth-mirrored"
        if existing:
            existing.name = user.name
            existing.email = user.email
            existing.role = user.role
            existing.is_active = is_active_val
            existing.organization_id = user.organization_id
        else:
            tenant_db.add(User(
                id=user.id,
                name=user.name,
                email=user.email,
                password_hash=pwd_hash,
                role=user.role,
                organization_id=user.organization_id,
                is_active=is_active_val,
            ))
        tenant_db.commit()

    def get_tenant_session_factory(
        self,
        org_id: int,
        central_db: Optional[Session] = None,
        allow_inactive: bool = False,
    ) -> sessionmaker:
        if org_id is None or int(org_id) <= 0:
            raise TenantDatabaseError("Valid organization_id is required for tenant database resolution.")
        oid = int(org_id)

        own_central = central_db is None
        cdb = central_db or SessionLocal()
        try:
            reg = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == oid).first()
            if not reg or (not allow_inactive and reg.status != "active"):
                self.clear_cache(oid)
                raise TenantDatabaseError(f"Tenant database for organization {oid} is not active.")

            org_row = cdb.query(Organization).filter(Organization.id == oid).first()
            if org_row and org_row.status == "suspended":
                self.clear_cache(oid)
                raise TenantDatabaseError(f"Organization {oid} is suspended.")

            with self._lock:
                if oid in self._session_factories:
                    return self._session_factories[oid]

            db_url = decrypt_secret(reg.db_url_encrypted) or reg.db_url_encrypted
            if not db_url:
                raise TenantDatabaseError(f"Tenant database URL missing for organization {oid}.")

            if db_url.startswith("sqlite:///"):
                sqlite_path = Path(db_url.replace("sqlite:///", "", 1))
                if not sqlite_path.exists():
                    raise TenantDatabaseError(f"Tenant database file missing for organization {oid}.")

            eng = _build_engine_for_url(db_url)
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))

            factory = sessionmaker(autocommit=False, autoflush=False, bind=eng)
            with self._lock:
                self._engines[oid] = eng
                self._session_factories[oid] = factory
            return factory
        except TenantDatabaseError:
            raise
        except Exception as exc:
            self.clear_cache(oid)
            raise TenantDatabaseError(f"Failed to connect to tenant database for organization {oid}: {exc}") from exc
        finally:
            if own_central:
                cdb.close()

    def get_tenant_session(
        self,
        org_id: int,
        central_db: Optional[Session] = None,
        allow_inactive: bool = False,
    ) -> Session:
        factory = self.get_tenant_session_factory(org_id, central_db=central_db, allow_inactive=allow_inactive)
        return factory()

    def has_tenant_database(self, org_id: Optional[int], central_db: Optional[Session] = None) -> bool:
        if org_id is None:
            return False
        oid = int(org_id)
        own_central = central_db is None
        cdb = central_db or SessionLocal()
        try:
            reg = cdb.query(TenantDatabase).filter(
                TenantDatabase.organization_id == oid,
                TenantDatabase.status == "active",
            ).first()
            if reg is None:
                self.clear_cache(oid)
                return False
            return True
        finally:
            if own_central:
                cdb.close()


tenant_db_manager = TenantDBManager()


def get_tenant_db_for_org(org_id: int, central_db: Optional[Session] = None) -> Session:
    """
    Resolve an isolated DB session for `org_id`.
    Raises HTTPException(503) if tenant DB resolution fails — never falls back to another org.
    """
    try:
        return tenant_db_manager.get_tenant_session(org_id, central_db=central_db)
    except TenantDatabaseError as exc:
        logger.error(f"[TENANT_DB_DENIED] org_id={org_id} error={exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Tenant database unavailable for this organization.",
        )


def open_org_db_session(org_id: Optional[int], central_db: Optional[Session] = None) -> Session:
    """
    Open the authoritative DB session for `org_id`:
    - If `org_id` has a registered TenantDatabase, strictly open its isolated DB session
      (raising TenantDatabaseError if inactive/unavailable — never falls back).
    - If no TenantDatabase record exists yet (legacy unmigrated org or local test DB),
      return a central SessionLocal().
    """
    if org_id is not None and int(org_id) > 0:
        oid = int(org_id)
        own_central = central_db is None
        cdb = central_db or SessionLocal()
        try:
            reg = cdb.query(TenantDatabase).filter(TenantDatabase.organization_id == oid).first()
            if reg is not None:
                return tenant_db_manager.get_tenant_session(oid, central_db=cdb)
        finally:
            if own_central:
                cdb.close()
    return SessionLocal()
