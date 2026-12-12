"""
Version-controlled database migration runner for CallZenza.
Production migrations are executed explicitly via CLI (`python -m src.config.migrations --apply`),
never automatically during FastAPI application startup.
"""
import argparse
from datetime import datetime, timezone
from typing import Callable, List, Tuple

from sqlalchemy import Column, DateTime, String, inspect, text
from sqlalchemy.engine import Engine

from src.config.database import Base, engine


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"

    version = Column(String(64), primary_key=True)
    description = Column(String(255), nullable=False)
    applied_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def _ensure_additive_columns(target_engine: Engine) -> None:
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


def _m_0001_initial_tables(target_engine: Engine) -> None:
    from src.models import appointment, call_log, knowledge_doc, staff, user  # noqa: F401
    from src.models import organization, permission, subscription, department  # noqa: F401
    from src.models import settings as settings_model, twilio_config, sip_config  # noqa: F401
    from src.models import email_config, whatsapp_config, calendar_config, gemini_account  # noqa: F401
    from src.models import workflow, lead, webhook, audit_log, block_time, tenant_database  # noqa: F401
    from src.models import crm, conversation_message  # noqa: F401
    from src.services.reminder_service import Reminder  # noqa: F401
    Base.metadata.create_all(bind=target_engine)


def _m_0002_additive_columns(target_engine: Engine) -> None:
    _ensure_additive_columns(target_engine)


def _m_0003_mysql_longtext(target_engine: Engine) -> None:
    if target_engine.dialect.name != "mysql":
        return
    with target_engine.begin() as conn:
        for stmt in (
            "ALTER TABLE knowledge_documents MODIFY COLUMN content LONGTEXT",
            "ALTER TABLE call_logs MODIFY COLUMN outbound_script LONGTEXT",
            "ALTER TABLE call_logs MODIFY COLUMN messages LONGTEXT",
            "ALTER TABLE call_logs MODIFY COLUMN caller_said LONGTEXT",
            "ALTER TABLE call_logs MODIFY COLUMN ai_response LONGTEXT",
        ):
            conn.execute(text(stmt))


MIGRATIONS: List[Tuple[str, str, Callable[[Engine], None]]] = [
    ("0001_initial_tables", "Create base central and tenant tables", _m_0001_initial_tables),
    ("0002_additive_columns", "Apply non-destructive additive columns", _m_0002_additive_columns),
    ("0003_mysql_longtext", "Ensure MySQL LONGTEXT columns for documents and call logs", _m_0003_mysql_longtext),
]


def run_migrations(target_engine: Engine = engine, dry_run: bool = False) -> List[str]:
    SchemaMigration.__table__.create(bind=target_engine, checkfirst=True)
    with target_engine.connect() as conn:
        rows = conn.execute(text("SELECT version FROM schema_migrations")).fetchall()
        applied = {r[0] for r in rows}

    executed: List[str] = []
    for version, description, fn in MIGRATIONS:
        if version in applied:
            continue
        if dry_run:
            executed.append(f"PENDING: {version} - {description}")
            continue
        fn(target_engine)
        with target_engine.begin() as conn:
            conn.execute(
                text("INSERT INTO schema_migrations (version, description, applied_at) VALUES (:v, :d, :t)"),
                {"v": version, "d": description, "t": datetime.now(timezone.utc)},
            )
        executed.append(f"APPLIED: {version} - {description}")
    return executed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CallZenza Versioned Migration Runner")
    parser.add_argument("--apply", action="store_true", help="Apply pending migrations (backup DB first!)")
    args = parser.parse_args()
    results = run_migrations(dry_run=not args.apply)
    for line in results:
        print(line)
    if not results:
        print("Database schema is up to date.")
