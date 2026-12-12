"""
Existing Customer Data Migration Service (Phase 3).

Non-destructively copies organization-owned records from the central shared DB into
each organization's dedicated tenant database, preserving primary keys, foreign keys,
complete row values, and timestamps, and verifying source vs destination records
before tenant activation.

Special ownership rules:
- Central authentication (`users`, `user_permissions`), organization registry
  (`organizations`, `tenant_databases`), `subscriptions`, and `platform_audit_logs`
  remain in authoritative central storage (with `organizations` and `users`
  mirrored non-destructively into tenant DBs only to satisfy local FKs).
- `reminders` (no `organization_id` column) resolves ownership from parent
  `appointments.organization_id`.
- `conversation_messages` (no `organization_id` column) resolves ownership from
  parent `appointments`, `call_logs` (`call_sid` / `sip_session_<call_sid>`),
  `staff`, and unambiguous transitive `session_id` links.
- Unassigned / super-admin knowledge documents are never assigned to normal tenants.
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from src.config.database import SessionLocal
from src.models.organization import Organization
from src.services.tenant_db_service import tenant_db_manager

logger = logging.getLogger(__name__)

# Ordered to satisfy foreign-key dependencies when inserting with preserved PKs:
# users/departments/staff before department_staff & block_times;
# appointments before leads & reminders; leads before lead_activities;
# call_logs after leads (circular leads.call_log_id deferred within the same tx);
# webhooks before webhook_deliveries; workflows before workflow_logs.
TENANT_SCOPED_TABLES: List[str] = [
    "users",
    "departments",
    "staff",
    "department_staff",
    "block_times",
    "appointments",
    "leads",
    "lead_activities",
    "call_logs",
    "reminders",
    "conversation_messages",
    "sip_configs",
    "twilio_configs",
    "whatsapp_configs",
    "email_configs",
    "calendar_configs",
    "app_settings",
    "workflows",
    "workflow_logs",
    "webhooks",
    "webhook_deliveries",
    "notification_logs",
    "knowledge_documents",
    "crm_connections",
    "crm_sync_settings",
    "crm_automation_rules",
    "crm_field_mappings",
    "crm_sync_logs",
]

# Foreign-key relationships checked inside destination tenant DB before activation:
# table -> list of (fk_column, referenced_parent_table, referenced_parent_column)
TENANT_FK_CHECKS: Dict[str, List[Tuple[str, str, str]]] = {
    "department_staff": [("department_id", "departments", "id"), ("staff_id", "staff", "id")],
    "block_times": [("staff_id", "staff", "id")],
    "leads": [("appointment_id", "appointments", "id"), ("call_log_id", "call_logs", "id")],
    "lead_activities": [("lead_id", "leads", "id")],
    "call_logs": [("lead_id", "leads", "id")],
    "reminders": [("appointment_id", "appointments", "id")],
    "conversation_messages": [("appointment_id", "appointments", "id"), ("doctor_id", "staff", "id")],
    "calendar_configs": [("user_id", "users", "id")],
    "knowledge_documents": [("uploaded_by", "users", "id")],
    "workflow_logs": [("workflow_id", "workflows", "id")],
    "webhook_deliveries": [("webhook_id", "webhooks", "id")],
}

CENTRAL_AUTHORITATIVE_TABLES: Tuple[str, ...] = (
    "organizations",
    "tenant_databases",
    "subscriptions",
    "platform_audit_logs",
    "users",
    "user_permissions",
    "roles",
    "permissions",
    "role_permissions",
)


def _normalize_comparable_value(val: Any) -> Any:
    """Normalize DB row field values across SQLAlchemy/driver representations."""
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is not None:
            val = val.astimezone(timezone.utc).replace(tzinfo=None)
        # Normalize microseconds because MySQL DATETIME defaults to second precision
        return val.replace(microsecond=0)
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True)
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.dumps(json.loads(s), sort_keys=True)
            except Exception:
                pass
        # Normalize ISO datetime string returned raw by SQLite drivers
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt.replace(microsecond=0)
        except Exception:
            pass
    return val


def _values_equal(src_val: Any, dst_val: Any) -> bool:
    ns = _normalize_comparable_value(src_val)
    nd = _normalize_comparable_value(dst_val)
    if ns == nd:
        return True
    # Handle bool/int parity (e.g. SQLite/MySQL TINYINT returning 0/1 vs False/True)
    if isinstance(ns, int) and isinstance(nd, int):
        return ns == nd
    return str(ns) == str(nd)


def _resolve_parent_ownership(central_db: Session) -> Dict[str, Any]:
    """
    Audit `reminders` and `conversation_messages` using their parent relationships
    to determine unambiguous organization_id ownership without modifying central data.
    """
    insp = inspect(central_db.get_bind())
    existing_tables = set(insp.get_table_names())

    appt_org_by_id: Dict[int, int] = {}
    cust_orgs_by_id: Dict[str, Set[int]] = {}
    if "appointments" in existing_tables:
        for row in central_db.execute(
            text("SELECT id, organization_id, customer_id FROM appointments WHERE organization_id IS NOT NULL")
        ).fetchall():
            oid = int(row[1])
            appt_org_by_id[int(row[0])] = oid
            if row[2]:
                cust_orgs_by_id.setdefault(str(row[2]).strip(), set()).add(oid)

    call_orgs_by_sid: Dict[str, Set[int]] = {}
    if "call_logs" in existing_tables:
        for row in central_db.execute(
            text("SELECT call_sid, organization_id FROM call_logs WHERE organization_id IS NOT NULL AND call_sid IS NOT NULL")
        ).fetchall():
            sid = str(row[0]).strip()
            oid = int(row[1])
            if sid:
                call_orgs_by_sid.setdefault(sid, set()).add(oid)
                call_orgs_by_sid.setdefault(f"sip_session_{sid}", set()).add(oid)

    staff_org_by_id: Dict[int, int] = {}
    if "staff" in existing_tables:
        for row in central_db.execute(
            text("SELECT id, organization_id FROM staff WHERE organization_id IS NOT NULL")
        ).fetchall():
            staff_org_by_id[int(row[0])] = int(row[1])

    # 1. Reminders ownership via appointments.id -> organization_id
    reminder_ids_by_org: Dict[int, List[int]] = {}
    unattributed_reminder_ids: List[int] = []
    if "reminders" in existing_tables:
        for row in central_db.execute(text("SELECT id, appointment_id FROM reminders ORDER BY id ASC")).fetchall():
            rid = int(row[0])
            aid = int(row[1]) if row[1] is not None else None
            oid = appt_org_by_id.get(aid) if aid is not None else None
            if oid is not None:
                reminder_ids_by_org.setdefault(oid, []).append(rid)
            else:
                unattributed_reminder_ids.append(rid)

    # 2. ConversationMessages ownership via parent relationships + transitive session inheritance
    conv_ids_by_org: Dict[int, List[int]] = {}
    unattributed_conv_ids: List[int] = []
    ambiguous_conv_ids: List[int] = []
    if "conversation_messages" in existing_tables:
        msg_rows = central_db.execute(
            text(
                "SELECT id, session_id, customer_id, doctor_id, appointment_id "
                "FROM conversation_messages ORDER BY id ASC"
            )
        ).fetchall()

        direct_org: Dict[int, int] = {}
        session_candidates: Dict[str, Set[int]] = {}
        conflict_ids: Set[int] = set()

        for row in msg_rows:
            mid = int(row[0])
            sess_id = str(row[1]).strip() if row[1] else ""
            cust_id = str(row[2]).strip() if row[2] else ""
            doc_id = int(row[3]) if row[3] is not None else None
            appt_id = int(row[4]) if row[4] is not None else None

            cands: Set[int] = set()
            if appt_id is not None and appt_id in appt_org_by_id:
                cands.add(appt_org_by_id[appt_id])
            if sess_id and sess_id in call_orgs_by_sid:
                sid_orgs = call_orgs_by_sid[sess_id]
                if len(sid_orgs) == 1:
                    cands.update(sid_orgs)
                elif len(sid_orgs) > 1:
                    conflict_ids.add(mid)
            if cust_id and cust_id in cust_orgs_by_id:
                cust_orgs = cust_orgs_by_id[cust_id]
                if len(cust_orgs) == 1:
                    cands.update(cust_orgs)
                elif len(cust_orgs) > 1:
                    conflict_ids.add(mid)
            if doc_id is not None and doc_id in staff_org_by_id:
                cands.add(staff_org_by_id[doc_id])

            if mid in conflict_ids or len(cands) > 1:
                conflict_ids.add(mid)
            elif len(cands) == 1:
                oid = next(iter(cands))
                direct_org[mid] = oid
                if sess_id:
                    session_candidates.setdefault(sess_id, set()).add(oid)

        for row in msg_rows:
            mid = int(row[0])
            sess_id = str(row[1]).strip() if row[1] else ""
            if mid in conflict_ids:
                ambiguous_conv_ids.append(mid)
                continue
            if mid in direct_org:
                conv_ids_by_org.setdefault(direct_org[mid], []).append(mid)
                continue
            sess_orgs = session_candidates.get(sess_id, set()) if sess_id else set()
            if len(sess_orgs) == 1:
                oid = next(iter(sess_orgs))
                conv_ids_by_org.setdefault(oid, []).append(mid)
            elif len(sess_orgs) > 1:
                ambiguous_conv_ids.append(mid)
            else:
                unattributed_conv_ids.append(mid)

    return {
        "reminder_ids_by_org": reminder_ids_by_org,
        "unattributed_reminder_ids": unattributed_reminder_ids,
        "conv_ids_by_org": conv_ids_by_org,
        "unattributed_conv_ids": unattributed_conv_ids,
        "ambiguous_conv_ids": ambiguous_conv_ids,
    }


def audit_central_storage(central_db: Session) -> Dict[str, Any]:
    """
    Read-only production ownership audit of central DB tables, including
    parent-resolved `conversation_messages` and `reminders`, CRM mappings,
    and central-authoritative auth/registry tables.
    """
    insp = inspect(central_db.get_bind())
    existing_tables = set(insp.get_table_names())
    ownership = _resolve_parent_ownership(central_db)

    orgs = central_db.execute(text("SELECT id, name FROM organizations ORDER BY id ASC")).fetchall()
    org_reports: Dict[int, Any] = {}
    for oid, name in orgs:
        org_reports[int(oid)] = {
            "name": name,
            "attributed_reminders": len(ownership["reminder_ids_by_org"].get(int(oid), [])),
            "attributed_conversation_messages": len(ownership["conv_ids_by_org"].get(int(oid), [])),
        }

    central_totals: Dict[str, int] = {}
    for tbl in (
        "organizations",
        "users",
        "user_permissions",
        "subscriptions",
        "platform_audit_logs",
        "conversation_messages",
        "reminders",
        "crm_field_mappings",
        "crm_connections",
        "crm_automation_rules",
        "crm_sync_settings",
        "crm_sync_logs",
        "workflows",
        "workflow_logs",
    ):
        if tbl in existing_tables:
            central_totals[tbl] = int(central_db.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar() or 0)

    return {
        "central_totals": central_totals,
        "per_organization": org_reports,
        "unattributed_reminders": len(ownership["unattributed_reminder_ids"]),
        "unattributed_conversation_messages": len(ownership["unattributed_conv_ids"]),
        "ambiguous_conversation_messages": len(ownership["ambiguous_conv_ids"]),
    }


def _select_org_source_rows(
    central_db: Session,
    table: str,
    common_cols: List[str],
    src_cols: List[str],
    org_id: int,
    ownership: Dict[str, Any],
) -> List[Dict[str, Any]]:
    col_list = ", ".join(common_cols)

    if table == "reminders":
        ids = ownership["reminder_ids_by_org"].get(int(org_id), [])
        if not ids:
            return []
        rows: List[Dict[str, Any]] = []
        chunk_size = 400
        for i in range(0, len(ids), chunk_size):
            batch = ids[i : i + chunk_size]
            params = {f"id_{j}": val for j, val in enumerate(batch)}
            placeholders = ", ".join(f":id_{j}" for j in range(len(batch)))
            res = central_db.execute(
                text(f"SELECT {col_list} FROM reminders WHERE id IN ({placeholders}) ORDER BY id ASC"),
                params,
            ).mappings().all()
            rows.extend(dict(r) for r in res)
        return rows

    if table == "conversation_messages":
        ids = ownership["conv_ids_by_org"].get(int(org_id), [])
        if not ids:
            return []
        rows = []
        chunk_size = 400
        for i in range(0, len(ids), chunk_size):
            batch = ids[i : i + chunk_size]
            params = {f"id_{j}": val for j, val in enumerate(batch)}
            placeholders = ", ".join(f":id_{j}" for j in range(len(batch)))
            res = central_db.execute(
                text(f"SELECT {col_list} FROM conversation_messages WHERE id IN ({placeholders}) ORDER BY id ASC"),
                params,
            ).mappings().all()
            rows.extend(dict(r) for r in res)
        return rows

    if "organization_id" not in src_cols:
        return []

    if table == "knowledge_documents" and "scope" in src_cols:
        where_sql = "organization_id = :oid AND (scope IS NULL OR scope != 'superadmin_assistant')"
    elif table == "workflow_logs":
        where_sql = (
            "organization_id = :oid OR (organization_id IS NULL AND workflow_id IN "
            "(SELECT id FROM workflows WHERE organization_id = :oid))"
        )
    else:
        where_sql = "organization_id = :oid"

    res = central_db.execute(
        text(f"SELECT {col_list} FROM {table} WHERE {where_sql} ORDER BY id ASC"),
        {"oid": org_id},
    ).mappings().all()
    return [dict(r) for r in res]


def inventory_organization_data(central_db: Session, org_id: int) -> Dict[str, Any]:
    """Count all records belonging to `org_id` plus parent-ownership audit and unassigned docs."""
    bind = central_db.get_bind()
    insp = inspect(bind)
    existing_tables = set(insp.get_table_names())
    ownership = _resolve_parent_ownership(central_db)

    counts: Dict[str, int] = {}
    for table in TENANT_SCOPED_TABLES:
        if table not in existing_tables:
            continue
        cols = [c["name"] for c in insp.get_columns(table)]
        if table in ("reminders", "conversation_messages"):
            rows = _select_org_source_rows(central_db, table, ["id"], cols, org_id, ownership)
            counts[table] = len(rows)
            continue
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
        elif table == "workflow_logs":
            res = central_db.execute(
                text(
                    "SELECT COUNT(*) FROM workflow_logs "
                    "WHERE organization_id = :oid OR (organization_id IS NULL AND workflow_id IN "
                    "(SELECT id FROM workflows WHERE organization_id = :oid))"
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
        "unattributed_reminders": len(ownership["unattributed_reminder_ids"]),
        "unattributed_conversation_messages": len(ownership["unattributed_conv_ids"]),
        "ambiguous_conversation_messages": len(ownership["ambiguous_conv_ids"]),
    }


def _verify_table_migration(
    tenant_db: Session,
    table: str,
    src_rows: List[Dict[str, Any]],
    common_cols: List[str],
    newly_inserted_ids: Set[Any],
    dst_tables: Set[str],
    org_id: int,
) -> Tuple[bool, int, str]:
    """
    Verify PKs, complete row values (for newly inserted rows), FK targets,
    tenant ownership, and destination counts before commit/activation.
    """
    col_list = ", ".join(common_cols)
    dst_rows = tenant_db.execute(
        text(f"SELECT {col_list} FROM {table} ORDER BY id ASC")
    ).mappings().all()
    dst_by_id: Dict[Any, Dict[str, Any]] = {r["id"]: dict(r) for r in dst_rows}

    if len(dst_by_id) < len(src_rows):
        return False, len(dst_by_id), f"{table}: destination count {len(dst_by_id)} < source count {len(src_rows)}"

    for src_row in src_rows:
        pk = src_row["id"]
        if pk not in dst_by_id:
            return False, len(dst_by_id), f"{table}: missing primary key id={pk}"
        dst_row = dst_by_id[pk]

        # Tenant ownership check when column exists (allowing workflow_logs legacy NULL organization_id linked via workflow)
        if "organization_id" in dst_row and dst_row.get("organization_id") is not None:
            if int(dst_row["organization_id"]) != int(org_id):
                return False, len(dst_by_id), f"{table}: ownership mismatch id={pk} org={dst_row.get('organization_id')}"

        # Complete row value equality on all newly migrated records
        if pk in newly_inserted_ids:
            for col in common_cols:
                if table == "leads" and col == "call_log_id":
                    pass  # deferred update applied before flush; still checked below
                if not _values_equal(src_row.get(col), dst_row.get(col)):
                    return (
                        False,
                        len(dst_by_id),
                        f"{table}: value mismatch id={pk} col={col} src={src_row.get(col)!r} dst={dst_row.get(col)!r}",
                    )

    # Foreign-key referential verification inside tenant DB
    for fk_col, parent_table, parent_col in TENANT_FK_CHECKS.get(table, []):
        if parent_table not in dst_tables or fk_col not in common_cols:
            continue
        fk_vals = {
            dst_by_id[r["id"]].get(fk_col)
            for r in src_rows
            if r["id"] in dst_by_id and dst_by_id[r["id"]].get(fk_col) is not None
        }
        if not fk_vals:
            continue
        parent_ids = {
            p[0]
            for p in tenant_db.execute(text(f"SELECT {parent_col} FROM {parent_table}")).fetchall()
        }
        missing_parents = fk_vals - parent_ids
        if missing_parents:
            return (
                False,
                len(dst_by_id),
                f"{table}: dangling FK {fk_col} -> {parent_table}.{parent_col}: {sorted(missing_parents)[:5]}",
            )

    return True, len(dst_by_id), "ok"


def _sync_postgres_sequences(tenant_db: Session, dst_bind, tables: List[str]) -> None:
    if dst_bind.dialect.name != "postgresql":
        return
    dst_insp = inspect(dst_bind)
    for table in tables:
        cols = {c["name"]: c for c in dst_insp.get_columns(table)}
        if "id" not in cols:
            continue
        col_type_str = str(cols["id"]["type"]).lower()
        if "int" not in col_type_str:
            continue
        try:
            tenant_db.execute(
                text(
                    "SELECT setval(pg_get_serial_sequence(:tbl, 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {table}), 1), "
                    f"EXISTS(SELECT 1 FROM {table}))"
                ),
                {"tbl": table},
            )
        except Exception:
            pass


def migrate_organization_to_tenant_db(central_db: Session, org_id: int) -> Dict[str, Any]:
    """
    Idempotently and non-destructively copy all records for `org_id` from `central_db`
    to its provisioned tenant DB, preserving PKs, FKs, complete row values, and timestamps.
    Existing tenant rows are never overwritten on retry, and verification completes
    inside the transaction before commit and tenant activation.
    """
    org = central_db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise ValueError(f"Organization {org_id} not found in central registry.")

    ownership = _resolve_parent_ownership(central_db)

    # Provision schema while keeping tenant unavailable (status='migrating') until verification succeeds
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
    verification_queue: List[Tuple[str, List[Dict[str, Any]], List[str], Set[Any], int]] = []

    try:
        for table in TENANT_SCOPED_TABLES:
            if table not in src_tables or table not in dst_tables:
                continue
            src_cols = [c["name"] for c in src_insp.get_columns(table)]
            dst_cols = {c["name"] for c in dst_insp.get_columns(table)}
            common_cols = [c for c in src_cols if c in dst_cols]
            if not common_cols or "id" not in common_cols:
                continue

            rows = _select_org_source_rows(central_db, table, common_cols, src_cols, org_id, ownership)
            existing_ids = {
                r[0]
                for r in tenant_db.execute(text(f"SELECT id FROM {table}")).fetchall()
            }

            inserted = 0
            newly_inserted_ids: Set[Any] = set()
            col_list = ", ".join(common_cols)
            placeholders = ", ".join(f":{c}" for c in common_cols)
            insert_sql = text(f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})")

            for row in rows:
                row_dict = dict(row)
                pk = row_dict["id"]
                if pk in existing_ids:
                    # Retry protection: never overwrite newer/existing tenant records
                    continue
                if table == "leads" and "call_log_id" in row_dict and row_dict["call_log_id"] is not None:
                    deferred_lead_call_links.append((pk, row_dict["call_log_id"]))
                    row_dict["call_log_id"] = None
                tenant_db.execute(insert_sql, row_dict)
                inserted += 1
                newly_inserted_ids.add(pk)

            verification_queue.append((table, rows, common_cols, newly_inserted_ids, inserted))

        # Deferred circular FK linking inside the same uncommitted transaction
        for lead_id, call_log_id in deferred_lead_call_links:
            tenant_db.execute(
                text("UPDATE leads SET call_log_id = :cid WHERE id = :lid AND organization_id = :oid"),
                {"cid": call_log_id, "lid": lead_id, "oid": org_id},
            )

        tenant_db.flush()

        # Verify complete row values, PKs, FKs, ownership, and counts before committing
        failures: List[str] = []
        for table, src_rows, common_cols, newly_inserted_ids, inserted in verification_queue:
            ok, dst_count, reason = _verify_table_migration(
                tenant_db=tenant_db,
                table=table,
                src_rows=src_rows,
                common_cols=common_cols,
                newly_inserted_ids=newly_inserted_ids,
                dst_tables=dst_tables,
                org_id=org_id,
            )
            migrated_counts[table] = {
                "source_count": len(src_rows),
                "inserted": inserted,
                "destination_count": dst_count,
                "verified": ok,
            }
            if not ok:
                failures.append(reason)

        all_verified = bool(migrated_counts) and all(v["verified"] for v in migrated_counts.values())
        if not all_verified:
            raise RuntimeError("Tenant migration verification failed: " + "; ".join(failures))

        _sync_postgres_sequences(tenant_db, dst_bind, [t for t, *_ in verification_queue])
        tenant_db.commit()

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
        "ownership_audit": {
            "unattributed_reminders": len(ownership["unattributed_reminder_ids"]),
            "unattributed_conversation_messages": len(ownership["unattributed_conv_ids"]),
            "ambiguous_conversation_messages": len(ownership["ambiguous_conv_ids"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CallZenza Multi-Tenant Audit & Data Migration CLI")
    parser.add_argument("--audit", action="store_true", help="Run read-only central storage ownership audit")
    parser.add_argument("--org-id", type=int, default=None, help="Target organization_id to inventory/migrate")
    parser.add_argument("--all", action="store_true", help="Target all organizations in central registry")
    parser.add_argument("--apply", action="store_true", help="Execute non-destructive migration (default is dry-run inventory)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.audit:
            print(json.dumps(audit_central_storage(db), indent=2, default=str))
            return

        if args.org_id is not None:
            org_ids = [int(args.org_id)]
        elif args.all:
            org_ids = [int(r[0]) for r in db.query(Organization.id).order_by(Organization.id.asc()).all()]
        else:
            parser.print_help()
            return

        results = []
        for oid in org_ids:
            if args.apply:
                results.append(migrate_organization_to_tenant_db(db, oid))
            else:
                results.append(inventory_organization_data(db, oid))
        print(json.dumps(results, indent=2, default=str))
    finally:
        db.close()


if __name__ == "__main__":
    main()
