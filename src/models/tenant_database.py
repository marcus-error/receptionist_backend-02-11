from sqlalchemy import Column, DateTime, Integer, String
from sqlalchemy.sql import func

from src.config.database import Base


class TenantDatabase(Base):
    """
    Central Organisation Database Registry.
    Stores encrypted per-organisation database connection metadata for strict tenant isolation.
    Credentials and raw connection URLs must never be exposed in API responses.
    """
    __tablename__ = "tenant_databases"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, unique=True, nullable=False, index=True)
    db_driver = Column(String(32), nullable=False, default="sqlite")
    db_name = Column(String(128), nullable=False)
    db_host = Column(String(255), nullable=True)
    db_port = Column(Integer, nullable=True)
    db_username = Column(String(128), nullable=True)
    db_password_encrypted = Column(String(512), nullable=True)
    db_url_encrypted = Column(String(1024), nullable=False)
    status = Column(String(32), nullable=False, default="active")  # active, provisioning, failed
    schema_version = Column(String(32), nullable=False, default="1.0")
    last_migrated_at = Column(DateTime(timezone=True), server_default=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
