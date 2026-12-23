"""Create and seed the local ResearchMate SQLite database."""

import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "database" / "researchmate.db"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SEED_PATH = Path(__file__).with_name("seed.sql")


def initialize_database() -> None:
    """Create the schema and insert seed data without duplicating rows."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        seed = SEED_PATH.read_text(encoding="utf-8")

        connection.executescript(
            f"BEGIN;\n{schema}\n{seed}\nCOMMIT;"
        )

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if integrity != "ok":
            raise RuntimeError(
                f"SQLite integrity check failed: {integrity}"
            )

        foreign_key_violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_key_violations:
            raise RuntimeError(
                "SQLite foreign-key check failed: "
                f"{foreign_key_violations}"
            )

        paper_count = connection.execute(
            "SELECT COUNT(*) FROM papers"
        ).fetchone()[0]

        author_count = connection.execute(
            "SELECT COUNT(*) FROM authors"
        ).fetchone()[0]

        relation_count = connection.execute(
            "SELECT COUNT(*) FROM paper_authors"
        ).fetchone()[0]

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    print(f"Database initialized: {DATABASE_PATH}")
    print(
        f"Papers: {paper_count}; authors: {author_count}; "
        f"paper-author links: {relation_count}"
    )


if __name__ == "__main__":
    initialize_database()
