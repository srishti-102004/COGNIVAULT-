"""SQLite persistence: workspaces, documents, chunks, vectors, chat history, settings.

All writes that must stay consistent (a document + its chunks + its vectors) happen in a
single transaction, so a crash can never leave a half-indexed document behind.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from .errors import NotFound
from .models import ChunkDraft, ChunkRecord, Citation, DocumentRecord, Workspace

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  filename TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  stored_path TEXT NOT NULL,
  n_chunks INTEGER NOT NULL DEFAULT 0,
  n_pages INTEGER,
  added_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(workspace_id, sha256)
);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  workspace_id INTEGER NOT NULL,
  ordinal INTEGER NOT NULL,
  text TEXT NOT NULL,
  page INTEGER,
  section TEXT,
  char_start INTEGER NOT NULL,
  char_end INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_ws ON chunks(workspace_id);
CREATE TABLE IF NOT EXISTS chunk_vectors(
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  embedder_id TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,
  PRIMARY KEY(chunk_id, embedder_id)
);
CREATE TABLE IF NOT EXISTS conversations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  title TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  citations_json TEXT NOT NULL DEFAULT '[]',
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings(
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _q(self, sql: str, args: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def _x(self, sql: str, args: Sequence = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, args)

    # ------------------------------------------------------------------ settings
    def load_settings_dict(self) -> dict:
        rows = self._q("SELECT value_json FROM settings WHERE key='app'")
        return json.loads(rows[0]["value_json"]) if rows else {}

    def save_settings_dict(self, data: dict) -> None:
        self._x(
            "INSERT INTO settings(key,value_json) VALUES('app',?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (json.dumps(data),),
        )

    # ---------------------------------------------------------------- workspaces
    def create_workspace(self, name: str) -> Workspace:
        name = " ".join(name.split())
        if not 1 <= len(name) <= 80:
            raise ValueError("Workspace name must be 1-80 characters.")
        try:
            cur = self._x("INSERT INTO workspaces(name,created_at) VALUES(?,?)", (name, now_iso()))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"A workspace named {name!r} already exists.") from exc
        return self.get_workspace(int(cur.lastrowid))

    def get_workspace(self, ws_id: int) -> Workspace:
        rows = self._q("SELECT * FROM workspaces WHERE id=?", (ws_id,))
        if not rows:
            raise NotFound(f"Workspace {ws_id} does not exist.")
        return Workspace(**dict(rows[0]))

    def list_workspaces(self) -> list[Workspace]:
        return [Workspace(**dict(r)) for r in self._q("SELECT * FROM workspaces ORDER BY name COLLATE NOCASE")]

    def delete_workspace(self, ws_id: int) -> list[str]:
        """Delete a workspace and everything in it. Returns stored file paths to remove."""
        self.get_workspace(ws_id)
        paths = [r["stored_path"] for r in self._q("SELECT stored_path FROM documents WHERE workspace_id=?", (ws_id,))]
        with self.tx() as c:
            c.execute("DELETE FROM chunks WHERE workspace_id=?", (ws_id,))
            c.execute("DELETE FROM workspaces WHERE id=?", (ws_id,))  # cascades docs, convos, messages
        return paths

    # ----------------------------------------------------------------- documents
    @staticmethod
    def _doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(**dict(row))

    def find_doc_by_hash(self, ws_id: int, sha: str) -> Optional[DocumentRecord]:
        rows = self._q("SELECT * FROM documents WHERE workspace_id=? AND sha256=?", (ws_id, sha))
        return self._doc(rows[0]) if rows else None

    def find_doc_by_name(self, ws_id: int, filename: str) -> Optional[DocumentRecord]:
        rows = self._q(
            "SELECT * FROM documents WHERE workspace_id=? AND filename=? COLLATE NOCASE ORDER BY id DESC",
            (ws_id, filename),
        )
        return self._doc(rows[0]) if rows else None

    def get_document(self, doc_id: int) -> DocumentRecord:
        rows = self._q("SELECT * FROM documents WHERE id=?", (doc_id,))
        if not rows:
            raise NotFound(f"Document {doc_id} does not exist.")
        return self._doc(rows[0])

    def list_documents(self, ws_id: int) -> list[DocumentRecord]:
        return [self._doc(r) for r in self._q("SELECT * FROM documents WHERE workspace_id=? ORDER BY filename COLLATE NOCASE", (ws_id,))]

    def stored_path_refcount(self, stored_path: str) -> int:
        return int(self._q("SELECT COUNT(*) AS n FROM documents WHERE stored_path=?", (stored_path,))[0]["n"])

    def insert_document(
        self,
        *,
        ws_id: int,
        filename: str,
        sha: str,
        size: int,
        stored_path: str,
        n_pages: Optional[int],
        drafts: list[ChunkDraft],
        embedder_id: Optional[str],
        vectors: Optional[np.ndarray],
        replace_doc_id: Optional[int] = None,
    ) -> tuple[DocumentRecord, list[int], list[int]]:
        """Atomically add a document (+chunks+vectors), optionally replacing an older version.

        Returns (document, new_chunk_ids, removed_chunk_ids).
        """
        removed: list[int] = []
        ts = now_iso()
        with self.tx() as c:
            if replace_doc_id is not None:
                removed = [r["id"] for r in c.execute("SELECT id FROM chunks WHERE document_id=?", (replace_doc_id,))]
                c.execute("DELETE FROM documents WHERE id=?", (replace_doc_id,))  # cascades chunks+vectors
            cur = c.execute(
                "INSERT INTO documents(workspace_id,filename,sha256,size_bytes,stored_path,n_chunks,n_pages,added_at,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (ws_id, filename, sha, size, stored_path, len(drafts), n_pages, ts, ts),
            )
            doc_id = int(cur.lastrowid)
            ids: list[int] = []
            for d in drafts:
                cc = c.execute(
                    "INSERT INTO chunks(document_id,workspace_id,ordinal,text,page,section,char_start,char_end)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (doc_id, ws_id, d.ordinal, d.text, d.page, d.section, d.char_start, d.char_end),
                )
                ids.append(int(cc.lastrowid))
            if vectors is not None and embedder_id is not None:
                c.executemany(
                    "INSERT INTO chunk_vectors(chunk_id,embedder_id,dim,vec) VALUES(?,?,?,?)",
                    [(cid, embedder_id, int(vectors.shape[1]), vectors[i].astype("float32").tobytes()) for i, cid in enumerate(ids)],
                )
        return self.get_document(doc_id), ids, removed

    def delete_document(self, doc_id: int) -> tuple[DocumentRecord, list[int]]:
        doc = self.get_document(doc_id)
        removed = [r["id"] for r in self._q("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
        with self.tx() as c:
            c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        return doc, removed

    # -------------------------------------------------------------------- chunks
    def get_chunks(self, ids: Sequence[int]) -> dict[int, ChunkRecord]:
        out: dict[int, ChunkRecord] = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            marks = ",".join("?" * len(part))
            for r in self._q(f"SELECT * FROM chunks WHERE id IN ({marks})", part):
                out[r["id"]] = ChunkRecord(**dict(r))
        return out

    def iter_workspace_chunks(self, ws_id: int, doc_ids: Optional[Sequence[int]] = None) -> list[ChunkRecord]:
        if doc_ids:
            marks = ",".join("?" * len(doc_ids))
            rows = self._q(f"SELECT * FROM chunks WHERE workspace_id=? AND document_id IN ({marks}) ORDER BY document_id, ordinal", (ws_id, *doc_ids))
        else:
            rows = self._q("SELECT * FROM chunks WHERE workspace_id=? ORDER BY document_id, ordinal", (ws_id,))
        return [ChunkRecord(**dict(r)) for r in rows]

    def chunk_ids_for_docs(self, doc_ids: Sequence[int]) -> set[int]:
        if not doc_ids:
            return set()
        marks = ",".join("?" * len(doc_ids))
        return {r["id"] for r in self._q(f"SELECT id FROM chunks WHERE document_id IN ({marks})", list(doc_ids))}

    def chunk_count_by_doc(self, ws_id: int) -> dict[int, int]:
        return {r["document_id"]: r["n"] for r in self._q("SELECT document_id, COUNT(*) AS n FROM chunks WHERE workspace_id=? GROUP BY document_id", (ws_id,))}

    # ------------------------------------------------------------------- vectors
    def load_vectors(self, ws_id: int, embedder_id: str) -> tuple[list[int], np.ndarray]:
        rows = self._q(
            "SELECT v.chunk_id, v.dim, v.vec FROM chunk_vectors v JOIN chunks c ON c.id=v.chunk_id "
            "WHERE c.workspace_id=? AND v.embedder_id=? ORDER BY v.chunk_id",
            (ws_id, embedder_id),
        )
        if not rows:
            return [], np.zeros((0, 0), dtype="float32")
        ids = [r["chunk_id"] for r in rows]
        mat = np.vstack([np.frombuffer(r["vec"], dtype="float32") for r in rows])
        return ids, mat

    def chunks_missing_vectors(self, ws_id: int, embedder_id: str) -> list[ChunkRecord]:
        rows = self._q(
            "SELECT c.* FROM chunks c WHERE c.workspace_id=? AND NOT EXISTS "
            "(SELECT 1 FROM chunk_vectors v WHERE v.chunk_id=c.id AND v.embedder_id=?) ORDER BY c.id",
            (ws_id, embedder_id),
        )
        return [ChunkRecord(**dict(r)) for r in rows]

    def add_vectors(self, embedder_id: str, ids: Sequence[int], mat: np.ndarray) -> None:
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO chunk_vectors(chunk_id,embedder_id,dim,vec) VALUES(?,?,?,?)",
                [(cid, embedder_id, int(mat.shape[1]), mat[i].astype("float32").tobytes()) for i, cid in enumerate(ids)],
            )

    def drop_vectors(self, ws_id: int, keep_embedder_id: Optional[str] = None) -> int:
        """Delete cached vectors for a workspace (optionally keeping one embedder's)."""
        sql = "DELETE FROM chunk_vectors WHERE chunk_id IN (SELECT id FROM chunks WHERE workspace_id=?)"
        args: list = [ws_id]
        if keep_embedder_id:
            sql += " AND embedder_id<>?"
            args.append(keep_embedder_id)
        return self._x(sql, args).rowcount

    def vector_counts(self, ws_id: int) -> dict[str, int]:
        rows = self._q(
            "SELECT v.embedder_id, COUNT(*) AS n FROM chunk_vectors v JOIN chunks c ON c.id=v.chunk_id "
            "WHERE c.workspace_id=? GROUP BY v.embedder_id",
            (ws_id,),
        )
        return {r["embedder_id"]: r["n"] for r in rows}

    # ------------------------------------------------------------- conversations
    def create_conversation(self, ws_id: int, title: str) -> int:
        cur = self._x("INSERT INTO conversations(workspace_id,title,created_at) VALUES(?,?,?)", (ws_id, title.strip()[:80] or "New chat", now_iso()))
        return int(cur.lastrowid)

    def list_conversations(self, ws_id: int) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM conversations WHERE workspace_id=? ORDER BY id DESC", (ws_id,))]

    def delete_conversation(self, conv_id: int) -> None:
        self._x("DELETE FROM conversations WHERE id=?", (conv_id,))

    def add_message(self, conv_id: int, role: str, content: str, citations: Sequence[Citation] = (), meta: Optional[dict] = None) -> int:
        cur = self._x(
            "INSERT INTO messages(conversation_id,role,content,citations_json,meta_json,created_at) VALUES(?,?,?,?,?,?)",
            (conv_id, role, content, json.dumps([c.model_dump() for c in citations]), json.dumps(meta or {}), now_iso()),
        )
        return int(cur.lastrowid)

    def get_messages(self, conv_id: int) -> list[dict]:
        out = []
        for r in self._q("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conv_id,)):
            d = dict(r)
            d["citations"] = [Citation(**c) for c in json.loads(d.pop("citations_json"))]
            d["meta"] = json.loads(d.pop("meta_json"))
            out.append(d)
        return out

    def conversations_citing(self, doc_id: int) -> set[int]:
        out: set[int] = set()
        for r in self._q("SELECT conversation_id, citations_json FROM messages WHERE citations_json<>'[]'"):
            if any(c.get("document_id") == doc_id for c in json.loads(r["citations_json"])):
                out.add(r["conversation_id"])
        return out

    def scrub_document_from_history(self, doc_id: int) -> int:
        """Remove quoted source text of a deleted document from stored citations."""
        n = 0
        for r in self._q("SELECT id, citations_json FROM messages WHERE citations_json<>'[]'"):
            cites = json.loads(r["citations_json"])
            changed = False
            for c in cites:
                if c.get("document_id") == doc_id and not c.get("deleted"):
                    c["excerpt"] = ""
                    c["deleted"] = True
                    changed = True
            if changed:
                self._x("UPDATE messages SET citations_json=? WHERE id=?", (json.dumps(cites), r["id"]))
                n += 1
        return n

    # --------------------------------------------------------------------- stats
    def stats(self) -> dict[str, int]:
        def n(t: str) -> int:
            return int(self._q(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"])

        return {t: n(t) for t in ("workspaces", "documents", "chunks", "chunk_vectors", "conversations", "messages")}
