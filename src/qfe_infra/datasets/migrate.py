"""Ordered SQL migrations, checksummed and applied atomically under a lock."""

from hashlib import sha256
from importlib.resources import files

LOCK_ID = 170913001


def migrate(config):
    resources = sorted(
        (p for p in files("qfe_infra.datasets").joinpath("migrations").iterdir()
         if p.name.endswith(".sql")), key=lambda p: p.name
    )
    # Git may check SQL out with CRLF on Windows and LF on Linux.
    # Hash and execute normalized text so moving between systems is not a schema change.
    texts = {p.name: p.read_text(encoding="utf-8").replace("\r\n", "\n") for p in resources}
    expected = {name: sha256(text.encode("utf-8")).hexdigest() for name, text in texts.items()}
    with config.connect() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
        conn.execute("CREATE SCHEMA IF NOT EXISTS market_data")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS market_data.schema_migrations (
                version text PRIMARY KEY,
                checksum text NOT NULL,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        applied = dict(conn.execute(
            "SELECT version, checksum FROM market_data.schema_migrations ORDER BY version"
        ).fetchall())
        if list(applied) != list(expected)[:len(applied)]:
            raise ValueError("Unknown or out-of-order database migration history")
        if any(expected[name] != checksum for name, checksum in applied.items()):
            raise ValueError("Applied migration checksum mismatch; do not edit old migrations")
        added = []
        for resource in resources:
            if resource.name not in applied:
                conn.execute(texts[resource.name])
                conn.execute(
                    "INSERT INTO market_data.schema_migrations(version, checksum) VALUES (%s, %s)",
                    (resource.name, expected[resource.name]),
                )
                added.append(resource.name)
        return added
