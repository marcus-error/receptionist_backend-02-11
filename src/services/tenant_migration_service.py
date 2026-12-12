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

# Ordered to satisfy foreign-key dependencies when inserting with preserved PKs:
# appointments before leads, leads before lead_activities, call_logs after leads
# (with circular leads.call_log_id linked via transactional deferred update).
TENANT_SCOPED_TABLES: List[str] = [
    "users",
    "departments",
    "staff",
    "appointments",
    "leads",
    "lead_activities",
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

    # Provision schema while keeping tenant unavailable (status='migrating') until data migration & verification succeed
    reg = tenant_db_manager.provision_tenant_database(org, central_db, defer_activation=True)
    reg.status = "migrating"
    central_db.commit()

    tenant_db = tenant_db_manager.get_tenant_session(org_id, central_db=central_db, allow_inactive=True)

    src_bind = central_db.get_bind()
    dst_bind = tenant_db.get_bind()
    src_insp = inspect(src_bind)
    dst_insp = inspect(dst_bind)
    src_tables = set(src_insp.get_table_names())
    dst_tables = set(dst_insp.get_table_names())

    migrated_counts: Dict[str, Dict[str, Any]] = {}
    deferred_lead_call_links: List[tuple] = []
    source_rows_by_table: Dict[str, List[Dict[str, Any]]] = {}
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
                text(f"SELECT {col_list} FROM {table} WHERE {where_sql} ORDER BY id ASC"),
                {"oid": org_id},
            ).mappings().all()
            source_rows_by_table[table] = [dict(r) for r in rows]

            existing_ids = {
                r[0]
                for r in tenant_db.execute(text(f"SELECT id FROM {table}")).fetchall()
            }

            inserted = 0
            placeholders = ", ".join(f":{c}" for c in common_cols)
            insert_sql = text(f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})")
            for row in rows:
                row_dict = dict(row)
                if table == "leads" and "call_log_id" in row_dict and row_dict["call_log_id"] is not None:
                    deferred_lead_call_links.append((row_dict["id"], row_dict["call_log_id"]))
                if row_dict["id"] in existing_ids:
                    continue
                if table == "leads" and "call_log_id" in row_dict and row_dict["call_log_id"] is not None:
                    row_dict["call_log_id"] = None
                tenant_db.execute(insert_sql, row_dict)
                inserted += 1

        # Deferred circular FK linking inside the same transaction (without disabling FK checks)
        for lead_id, call_log_id in deferred_lead_call_links:
            tenant_db.execute(
                text("UPDATE leads SET call_log_id = :cid WHERE id = :lid AND organization_id = :oid"),
                {"cid": call_log_id, "lid": lead_id, "oid": org_id},
            )

        tenant_db.commit()

        # Verify row counts, IDs, tenant ownership, and key relationships
        for table, src_rows in source_rows_by_table.items():
            if table == "knowledge_documents" and any("scope" in r for r in src_rows):
                where_sql = "organization_id = :oid AND (scope IS NULL OR scope != 'superadmin_assistant')"
            else:
                where_sql = "organization_id = :oid"
            dst_rows = tenant_db.execute(
                text(f"SELECT * FROM {table} WHERE {where_sql} ORDER BY id ASC"),
                {"oid": org_id},
            ).mappings().all()
            dst_by_id = {r["id"]: dict(r) for r in dst_rows}
            ids_match = all(r["id"] in dst_by_id for r in src_rows) and len(dst_rows) == len(src_rows)
            ownership_ok = all(int(r.get("organization_id")) == int(org_id) for r in dst_rows)
            rels_ok = True
            if table == "leads":
                for r in src_rows:
                    dr = dst_by_id.get(r["id"], {})
                    if dr.get("appointment_id") != r.get("appointment_id") or dr.get("call_log_id") != r.get("call_log_id"):
                        rels_ok = False
                        break
            elif table == "lead_activities":
                for r in src_rows:
                    dr = dst_by_id.get(r["id"], {})
                    if dr.get("lead_id") != r.get("lead_id"):
                        rels_ok = False
                        break

            migrated_counts[table] = {
                "source_count": len(src_rows),
                "inserted": len([r for r in src_rows]),
                "destination_count": len(dst_rows),
                "verified": bool(ids_match and ownership_ok and rels_ok),
            }

        all_verified = all(v["verified"] for v in migrated_counts.values())
        if not all_verified:
            raise RuntimeError("Tenant migration verification failed (count, ownership, or relationship mismatch).")

        from datetime import datetime, timezone
        reg.status = "active"
        reg.last_migrated_at = datetime.now(timezone.utc)
        central_db.commit()
    except Exception:
        tenant_db.rollback()
        tenant_db_manager.clear_cache(org_id)
        try:
            reg.status = "failed"
            central_db.commit()
        except Exception:
            central_db.rollback()
        raise
    finally:
        tenant_db.close()

    return {
        "organization_id": org_id,
        "all_verified": all_verified,
        "tables": migrated_counts,
    }
