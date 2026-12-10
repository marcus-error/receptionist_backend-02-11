"""
Existing Customer Data Migration Service (Phase 3).

Non-destructively copies organization-owned records from the central shared DB into
each organization's dedicated tenant database, preserving primary keys, foreign keys,
and timestamps, and verifying source vs destination record counts.
Unassigned / super-admin knowledge documents are never assigned to normal tenants.
"""
import logging
from typing import Any, Dict, List

from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from src.models.organization import Organization
from src.services.tenant_db_service import tenant_db_manager

logger = logging.getLogger(__name__)

# Ordered to satisfy foreign-key dependencies when inserting with preserved PKs
TENANT_SCOPED_TABLES: List[str] = [
    "users",
    "departments",
    "staff",
    "leads",
    "lead_activities",
    "appointments",
    "call_logs",
    "sip_configs",
    "twilio_configs",
    "whatsapp_configs",
    "email_configs",
    "calendar_configs",
    "app_settings",
    "workflows",
    "webhooks",
    "block_times",
    "notification_logs",
    "knowledge_documents",
]


def inventory_organization_data(central_db: Session, org_id: int) -> Dict[str, Any]:
    """Count all records belonging to `org_id` plus unassigned knowledge docs."""
    bind = central_db.get_bind()
    insp = inspect(bind)
    existing_tables = set(insp.get_table_names())

    counts: Dict[str, int] = {}
    for table in TENANT_SCOPED_TABLES:
        if table not in existing_tables:
            continue
        cols = {c["name"] for c in insp.get_columns(table)}
        if "organization_id" not in cols:
            continue
        if table == "knowledge_documents" and "scope" in cols:
            res = central_db.execute(
                text(
                    "SELECT COUNT(*) FROM knowledge_documents "
                    "WHERE organization_id = :oid AND (scope IS NULL OR scope != 'superadmin_assistant')"
                ),
                {"oid": org_id},
            ).scalar()
        else:
            res = central_db.execute(
                text(f"SELECT COUNT(*) FROM {table} WHERE organization_id = :oid"),
                {"oid": org_id},
            ).scalar()
        counts[table] = int(res or 0)

    unassigned_docs = 0
    if "knowledge_documents" in existing_tables:
        unassigned_docs = int(
            central_db.execute(
                text("SELECT COUNT(*) FROM knowledge_documents WHERE organization_id IS NULL")
            ).scalar()
            or 0
        )

    return {
        "organization_id": org_id,
        "table_counts": counts,
        "unassigned_knowledge_documents": unassigned_docs,
    }


def migrate_organization_to_tenant_db(central_db: Session, org_id: int) -> Dict[str, Any]:
    """
    Idempotently copy all records for `org_id` from `central_db` to its provisioned tenant DB,
    preserving primary keys and timestamps, and verify row counts.
    """
    org = central_db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise ValueError(f"Organization {org_id} not found in central registry.")

    tenant_db_manager.provision_tenant_database(org, central_db)
    tenant_db = tenant_db_manager.get_tenant_session(org_id, central_db=central_db)

    src_bind = central_db.get_bind()
    dst_bind = tenant_db.get_bind()
    src_insp = inspect(src_bind)
    dst_insp = inspect(dst_bind)
    src_tables = set(src_insp.get_table_names())
    dst_tables = set(dst_insp.get_table_names())

    migrated_counts: Dict[str, Dict[str, int]] = {}
    try:
        for table in TENANT_SCOPED_TABLES:
            if table not in src_tables or table not in dst_tables:
                continue
            src_cols = [c["name"] for c in src_insp.get_columns(table)]
            dst_cols = {c["name"] for c in dst_insp.get_columns(table)}
            if "organization_id" not in src_cols:
                continue
            common_cols = [c for c in src_cols if c in dst_cols]
            if not common_cols or "id" not in common_cols:
                continue

            if table == "knowledge_documents" and "scope" in src_cols:
                where_sql = "organization_id = :oid AND (scope IS NULL OR scope != 'superadmin_assistant')"
            else:
                where_sql = "organization_id = :oid"

            col_list = ", ".join(common_cols)
            rows = central_db.execute(
                text(f"SELECT {col_list} FROM {table} WHERE {where_sql}"),
                {"oid": org_id},
            ).mappings().all()

            existing_ids = {
                r[0]
                for r in tenant_db.execute(text(f"SELECT id FROM {table}")).fetchall()
            }

            inserted = 0
            placeholders = ", ".join(f":{c}" for c in common_cols)
            insert_sql = text(f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})")
            for row in rows:
                if row["id"] in existing_ids:
                    continue
                tenant_db.execute(insert_sql, dict(row))
                inserted += 1

            tenant_db.commit()

            dst_count = int(
                tenant_db.execute(
                    text(f"SELECT COUNT(*) FROM {table} WHERE {where_sql}"),
                    {"oid": org_id},
                ).scalar()
                or 0
            )
            migrated_counts[table] = {
                "source_count": len(rows),
                "inserted": inserted,
                "destination_count": dst_count,
                "verified": len(rows) == dst_count,
            }
    finally:
        tenant_db.close()

    all_verified = all(v["verified"] for v in migrated_counts.values())
    return {
        "organization_id": org_id,
        "all_verified": all_verified,
        "tables": migrated_counts,
    }
