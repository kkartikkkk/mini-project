"""
One-time database migration script.
Run this ONCE to add new columns to the existing complaints table.
Usage: python migrate_db.py
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "complaints.db")

MIGRATIONS = [
    ("internal_note",       "ALTER TABLE complaints ADD COLUMN internal_note TEXT"),
    ("sla_breached",        "ALTER TABLE complaints ADD COLUMN sla_breached BOOLEAN DEFAULT 0"),
    ("satisfaction_rating", "ALTER TABLE complaints ADD COLUMN satisfaction_rating INTEGER"),
    ("resolved_at",         "ALTER TABLE complaints ADD COLUMN resolved_at DATETIME"),
]

def get_existing_columns(cursor):
    cursor.execute("PRAGMA table_info(complaints)")
    return {row[1] for row in cursor.fetchall()}

def run():
    if not os.path.exists(DB_PATH):
        print(f"No database found at {DB_PATH} — nothing to migrate.")
        return

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    existing = get_existing_columns(cur)
    print(f"Existing columns: {existing}\n")

    applied = 0
    for col_name, sql in MIGRATIONS:
        if col_name not in existing:
            print(f"  Adding column: {col_name} ...")
            cur.execute(sql)
            applied += 1
        else:
            print(f"  Skipping (already exists): {col_name}")

    conn.commit()
    conn.close()

    if applied:
        print(f"\n✅ Migration complete — {applied} column(s) added.")
    else:
        print("\n✅ Database already up to date — no changes needed.")

if __name__ == "__main__":
    run()
