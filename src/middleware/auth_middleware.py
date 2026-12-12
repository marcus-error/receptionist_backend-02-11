from typing import List, Optional
from fastapi import Depends, HTTPException, Query, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.config.database import get_central_db, get_db
from src.config.jwt import decode_access_token
from src.models.user import User
from src.models.permission import UserPermission
from src.models.subscription import Subscription
from src.models.organization import Organization
from src.models.tenant_database import TenantDatabase
from src.services.tenant_db_service import get_tenant_db_for_org, tenant_db_manager

security_scheme = HTTPBearer(auto_error=False)


def _resolve_org_display_name(db: Session, user: User) -> str:
    if user.organization_id:
        org = db.query(Organization).filter(Organization.id == user.organization_id).first()
        if org:
            return org.name
    if user.role == "super_admin":
        return "Platform Administration"
    return "Unassigned Organization"


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    db: Session = Depends(get_central_db)
) -> User:
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token required"
        )

    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token"
        )

    user = None
    user_id = payload.get("sub")
    try:
        user = db.query(User).filter(User.id == int(user_id), User.is_active == 1).first()
    except Exception:
        user = None

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token required or user account inactive"
        )

    # Validate JWT organization_id claim against DB user membership
    token_org_id = payload.get("organization_id")
    if user.role != "super_admin":
        if token_org_id is not None and user.organization_id is not None and int(token_org_id) != int(user.organization_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: token organization mismatch"
            )
        if user.organization_id:
            org = db.query(Organization).filter(Organization.id == user.organization_id).first()
            if not org:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Organization no longer exists or session invalidated"
                )
            if org.status == "suspended":
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Organization is suspended")

    # Attach permissions without altering user.role or overwriting organization_name with role labels
    if user.role == "super_admin":
        user.permissions = [
            "dashboard", "calls", "recordings", "live_calls", "reports",
            "appointments", "calendar", "staff", "knowledge_base",
            "ai_config", "telephony", "whatsapp", "email", "crm",
            "integrations", "settings", "user_management", "organization_management"
        ]
    else:
        perms = db.query(UserPermission.permission_name).filter(
            UserPermission.user_id == user.id,
            UserPermission.enabled == 1
        ).all()
        user.permissions = [p[0] for p in perms]

    user.organization_name = _resolve_org_display_name(db, user)
    return user


def resolve_tenant_org_id(current_user: User, requested_org_id: Optional[int] = None) -> int:
    """
    Strictly resolve the authenticated tenant organization_id.
    Non-super-admin users receive 403 Forbidden if they attempt to target another organization_id.
    """
    if current_user.role == "super_admin":
        if requested_org_id is not None:
            return int(requested_org_id)
        if current_user.organization_id is not None:
            return int(current_user.organization_id)
        return 1

    if not current_user.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: user does not belong to an organization."
        )

    if requested_org_id is not None and int(requested_org_id) != int(current_user.organization_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: cross-tenant organization access denied."
        )

    return int(current_user.organization_id)


def get_tenant_db(
    organization_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    central_db: Session = Depends(get_central_db),
):
    """
    FastAPI dependency yielding an isolated database session for the authenticated tenant.
    If tenant DB resolution fails, denies the request safely (503) without falling back to another tenant.
    """
    org_id = resolve_tenant_org_id(current_user, organization_id)
    reg = central_db.query(TenantDatabase).filter(TenantDatabase.organization_id == org_id).first()

    # Legacy org #1 compatibility only when org 1 has not been provisioned into its own DB record yet
    if reg is None and org_id == 1:
        yield central_db
        return

    tenant_db = get_tenant_db_for_org(org_id, central_db=central_db)
    try:
        yield tenant_db
    finally:
        tenant_db.close()


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    db: Session = Depends(get_db)
) -> Optional[User]:
    if not credentials or not credentials.credentials:
        return None
    try:
        token = credentials.credentials
        payload = decode_access_token(token)
        if not payload or "sub" not in payload:
            return None
        user_id = payload.get("sub")
        user = db.query(User).filter(User.id == int(user_id)).first()
        if not user or not user.is_active:
            return None
        return user
    except Exception:
        return None


def require_role(allowed_roles: List[str]):
    def role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Requires one of roles: {', '.join(allowed_roles)}"
            )
        return current_user
    return role_checker


def require_permission(permission_name: str):
    def permission_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role == "super_admin":
            return current_user
        if permission_name not in current_user.permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied. You lack '{permission_name}' permission."
            )
        return current_user
    return permission_checker


def require_subscription(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
) -> User:
    if current_user.role == "super_admin":
        return current_user
    
    if not current_user.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User is not associated with an organization"
        )

    sub = db.query(Subscription).filter(
        Subscription.organization_id == current_user.organization_id
    ).first()

    if not sub or sub.status not in {"active", "trial"}:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Organization subscription is expired, suspended, or inactive."
        )
    return current_user
