
"""
GeneInsight AI
Stage 13 - Persistent Analysis History

Local SQLite storage.
Research and demonstration data only.
"""

import json
import hashlib
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    ROOT / "artifacts"
    / "stage13"
    / "history.sqlite3"
)

VALID_TYPES = ("Single", "Batch", "XAI")


def canonical_json(data):

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False
    )


def prediction_identity(source):

    sequences = source["sequences"]
    prediction = source["prediction"]

    identity = {
        "variant": sequences["variant"],
        "reference": sequences["reference_sequence"],
        "alternate": sequences["alternate_sequence"],
        "model_hash": prediction["model_sha256"],
        "protocol_hash": prediction["protocol_sha256"],
        "raw_score": prediction["raw_score"],
        "operating_point": prediction["operating_point"]
    }

    # Matches the identity generated in Step 136.

    return hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True
        ).encode()
    ).hexdigest()


def matching_explanation(source, stored_xai):

    if not source or not stored_xai:
        return False

    return (
        stored_xai.get("input_key")
        == prediction_identity(source)
    )


class HistoryDatabase:

    def __init__(self, path=DATABASE_PATH):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize()

    @contextmanager
    def connection(self):

        connection = sqlite3.connect(
            self.path,
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        try:

            connection.execute(
                "PRAGMA secure_delete = ON"
            )

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()

    def initialize(self):

        with self.connection() as db:

            db.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL
                        CHECK(kind IN ('Single', 'Batch', 'XAI')),
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE
                )
                """
            )

            db.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_analyses_created
                ON analyses(created_at)
                """
            )

    def save(self, kind, title, summary, payload):

        if kind not in VALID_TYPES:
            raise ValueError("Unsupported analysis type.")

        serialized = canonical_json(payload)

        content_hash = hashlib.sha256(
            canonical_json({
                "kind": kind,
                "payload": payload
            }).encode("utf-8")
        ).hexdigest()

        record_id = "GI-" + content_hash[:24]

        created_at = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        with self.connection() as db:

            cursor = db.execute(
                """
                INSERT INTO analyses (
                    id,
                    created_at,
                    kind,
                    title,
                    summary,
                    payload,
                    content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_hash) DO NOTHING
                """,
                (
                    record_id,
                    created_at,
                    kind,
                    title,
                    summary,
                    serialized,
                    content_hash
                )
            )

            inserted = cursor.rowcount == 1

            existing = db.execute(
                """
                SELECT id FROM analyses
                WHERE content_hash = ?
                """,
                (content_hash,)
            ).fetchone()

        return existing["id"], inserted

    def list_records(
        self,
        search="",
        kind="All",
        limit=500
    ):

        if kind not in ("All", *VALID_TYPES):
            raise ValueError("Invalid history filter.")

        query = """
            SELECT id, created_at, kind,
                   title, summary
            FROM analyses
            WHERE 1=1
        """

        parameters = []

        if kind != "All":

            query += " AND kind = ?"

            parameters.append(kind)

        if search.strip():

            query += """
                AND instr(
                    lower(
                        id || ' ' ||
                        title || ' ' ||
                        summary
                    ),
                    lower(?)
                ) > 0
            """

            parameters.append(
                search.strip()
            )

        query += """
            ORDER BY created_at DESC, id DESC
            LIMIT ?
        """

        parameters.append(
            max(1, min(int(limit), 500))
        )

        with self.connection() as db:

            rows = db.execute(
                query,
                parameters
            ).fetchall()

        return [
            dict(row) for row in rows
        ]

    def get_record(self, record_id):

        with self.connection() as db:

            row = db.execute(
                """
                SELECT * FROM analyses
                WHERE id = ?
                """,
                (record_id,)
            ).fetchone()

        if row is None:
            return None

        result = dict(row)

        result["payload"] = json.loads(
            result["payload"]
        )

        return result

    def statistics(self):

        counts = {
            "Single": 0,
            "Batch": 0,
            "XAI": 0
        }

        with self.connection() as db:

            rows = db.execute(
                """
                SELECT kind, COUNT(*) AS count
                FROM analyses
                GROUP BY kind
                """
            ).fetchall()

        for row in rows:

            counts[row["kind"]] = row["count"]

        counts["total"] = sum(
            counts.values()
        )

        return counts

    def delete(self, record_id):

        with self.connection() as db:

            cursor = db.execute(
                """
                DELETE FROM analyses
                WHERE id = ?
                """,
                (record_id,)
            )

            return cursor.rowcount == 1

    def clear(self):

        with self.connection() as db:

            cursor = db.execute(
                "DELETE FROM analyses"
            )

            return cursor.rowcount


if __name__ == "__main__":

    database = HistoryDatabase()

    print("GENEINSIGHT AI")
    print("SQLite database:", database.path)
    print("History statistics:", database.statistics())
    print("FINAL STATUS: PASS")

