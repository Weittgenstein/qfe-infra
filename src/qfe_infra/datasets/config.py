"""Explicit environment configuration. No implicit .env loading or secret logging."""

from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class DatabaseConfig:
    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = "quant_data"
    user: str = "quant_user"
    password: str | None = field(default=None, repr=False)
    connect_timeout: int = 5

    def __post_init__(self):
        if not self.host or not self.dbname or not self.user:
            raise ValueError("Database host, name, and user must not be empty")
        if not 1 <= self.port <= 65535 or self.connect_timeout <= 0:
            raise ValueError("Invalid database port or connection timeout")

    @classmethod
    def from_env(cls):
        return cls(
            host=os.getenv("QUANT_DB_HOST", "127.0.0.1"),
            port=int(os.getenv("QUANT_DB_PORT", "5432")),
            dbname=os.getenv("QUANT_DB_NAME", "quant_data"),
            user=os.getenv("QUANT_DB_USER", "quant_user"),
            password=os.getenv("QUANT_DB_PASSWORD") or None,
        )

    def connect(self):
        try:
            import psycopg
        except ImportError:
            raise RuntimeError('Install the database extra: pip install -e ".[database]"') from None
        return psycopg.connect(
            host=self.host, port=self.port, dbname=self.dbname, user=self.user,
            password=self.password, connect_timeout=self.connect_timeout,
            options="-c timezone=UTC", autocommit=True,
        )
