"""The Vault service: the single entry point the UI (and tests) use.

Responsibilities: workspaces, safe import (duplicate / changed-file detection, incremental
indexing), deletion with index + cache + history cleanup, consistency checks, retrieval,
grounded question answering and persistent chat history.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from . import ingest
from .answering import generate_answer
from .chunking import chunk_sections
from .config import AppPaths, Settings
from .db import Database
from .embeddings import Embedder, build_embedder
from .errors import CognivaultError, IngestError, ModelUnavailable, NotFound
from .index import VectorIndex, WorkspaceIndex
from .llm import LLM, OllamaClient
from .models import Answer, ConsistencyReport, DocumentRecord, ImportResult, RetrievalTrace, Workspace
from .retrieval import CrossEncoderReranker, Mode, Reranker, retrieve

ProgressFn = Callable[[float, str], None]  # (fraction 0..1, message)


class Vault:
    def __init__(
        self,
        paths: Optional[AppPaths] = None,
        settings: Optional[Settings] = None,
        embedder: Optional[Embedder] = None,
        llm: Optional[LLM] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.paths = (paths or AppPaths.default()).ensure()
        self.db = Database(self.paths.db_path)
        stored = self.db.load_settings_dict()
        self.settings = settings or Settings(**stored)
        if not stored:
            self.db.save_settings_dict(self.settings.model_dump())
        self._embedder_override = embedder
        self._llm_override = llm
        self._reranker_override = reranker
        self.embedder: Embedder = embedder or build_embedder(self.settings, self.paths.models_dir)
        self.llm: LLM = llm or OllamaClient(self.settings)
        self.reranker: Optional[Reranker] = reranker
        self._indexes: dict[int, WorkspaceIndex] = {}

    # ----------------------------------------------------------------- settings
    def update_settings(self, **changes) -> Settings:
        new = Settings(**{**self.settings.model_dump(), **changes})  # validates
        old = self.settings
        self.settings = new
        self.db.save_settings_dict(new.model_dump())
        if self._embedder_override is None and (
            new.embedding_backend != old.embedding_backend or new.embedding_model != old.embedding_model
        ):
            self.embedder = build_embedder(new, self.paths.models_dir)
            for idx in self._indexes.values():
                idx.vector, idx.embedder_id = None, ""
        if self._llm_override is None:
            self.llm = OllamaClient(new)
        if self._reranker_override is None:
            self.reranker = None
        return new

    # --------------------------------------------------------------- workspaces
    def create_workspace(self, name: str) -> Workspace:
        return self.db.create_workspace(name)

    def list_workspaces(self) -> list[Workspace]:
        return self.db.list_workspaces()

    def delete_workspace(self, ws_id: int) -> None:
        paths = self.db.delete_workspace(ws_id)
        self._indexes.pop(ws_id, None)
        for p in set(paths):
            self._remove_stored_file(p)

    def list_documents(self, ws_id: int) -> list[DocumentRecord]:
        return self.db.list_documents(ws_id)

    # ------------------------------------------------------------------ indexes
    def _lexical(self, ws_id: int) -> WorkspaceIndex:
        """Workspace index with the BM25 part built (needs no model)."""
        self.db.get_workspace(ws_id)
        idx = self._indexes.get(ws_id)
        if idx is None:
            idx = WorkspaceIndex(ws_id, "", None)
            for ch in self.db.iter_workspace_chunks(ws_id):
                idx.lexical.add(ch.id, ch.text)
            self._indexes[ws_id] = idx
        return idx

    def _ensure_vector(self, ws_id: int, embed_missing: bool = True, progress: Optional[ProgressFn] = None) -> WorkspaceIndex:
        idx = self._lexical(ws_id)
        emb_id = self.embedder.embedder_id  # may raise ModelUnavailable (clear message)
        if idx.vector is None or idx.embedder_id != emb_id:
            ids, mat = self.db.load_vectors(ws_id, emb_id)
            vec = VectorIndex(self.embedder.dim)
            if ids:
                vec.add(ids, mat)
            idx.vector, idx.embedder_id = vec, emb_id
        if embed_missing:
            missing = self.db.chunks_missing_vectors(ws_id, emb_id)
            if missing:
                self._embed_chunks(idx, missing, progress)
        return idx

    def _embed_chunks(self, idx: WorkspaceIndex, chunks, progress: Optional[ProgressFn]) -> None:
        cb = (lambda done, total: progress(done / max(total, 1), f"Embedding {done}/{total} passages")) if progress else None
        mat = self.embedder.embed([c.text for c in chunks], batch_size=self.settings.embedding_batch_size, progress=cb)
        ids = [c.id for c in chunks]
        self.db.add_vectors(idx.embedder_id, ids, mat)
        assert idx.vector is not None
        idx.vector.add(ids, mat)

    def reindex_workspace(self, ws_id: int, progress: Optional[ProgressFn] = None) -> ConsistencyReport:
        """Rebuild both indexes from SQLite and embed anything that is missing (incremental)."""
        self._indexes.pop(ws_id, None)
        self._ensure_vector(ws_id, embed_missing=True, progress=progress)
        return self.check_consistency(ws_id)

    # ------------------------------------------------------------------- import
    def import_file(self, ws_id: int, filename: str, data: bytes, progress: Optional[ProgressFn] = None) -> ImportResult:
        display = ingest.safe_display_name(filename)

        def fail(msg: str) -> ImportResult:
            return ImportResult(status="failed", filename=display, message=msg)

        def step(f: float, m: str) -> None:
            if progress:
                progress(f, m)

        try:
            self.db.get_workspace(ws_id)
            ingest.validate_upload(display, len(data), self.settings.max_file_mb)
            sha = ingest.sha256_bytes(data)
            existing = self.db.find_doc_by_hash(ws_id, sha)
            if existing:
                return ImportResult(status="duplicate", filename=display, document=existing, message=f"Identical content is already in this workspace as {existing.filename!r}; nothing to do.")
            previous = self.db.find_doc_by_name(ws_id, display)

            step(0.1, "Extracting text")
            extracted = ingest.extract(data, display)
            step(0.3, "Chunking")
            drafts = chunk_sections(extracted.sections, self.settings.chunk_size, self.settings.chunk_overlap)
            if not drafts:
                return fail("No usable text after chunking.")

            vectors, emb_id, note = None, None, ""
            try:
                emb_id = self.embedder.embedder_id
                cb = (lambda d, t: step(0.3 + 0.6 * d / max(t, 1), f"Embedding {d}/{t} passages")) if progress else None
                vectors = self.embedder.embed([d.text for d in drafts], batch_size=self.settings.embedding_batch_size, progress=cb)
            except ModelUnavailable as exc:
                vectors, emb_id = None, None
                note = f" Semantic indexing is pending because the embedding model is unavailable: {exc}"

            step(0.92, "Saving")
            stored = self._store_file(data, sha, ingest.extension_of(display))
            try:
                doc, new_ids, removed_ids = self.db.insert_document(
                    ws_id=ws_id, filename=display, sha=sha, size=len(data), stored_path=str(stored),
                    n_pages=extracted.n_pages, drafts=drafts, embedder_id=emb_id, vectors=vectors,
                    replace_doc_id=previous.id if previous else None,
                )
            except Exception:
                if self.db.stored_path_refcount(str(stored)) == 0:
                    self._remove_stored_file(str(stored))
                raise

            idx = self._lexical(ws_id)
            for cid in removed_ids:
                idx.lexical.remove(cid)
                if idx.vector is not None:
                    idx.vector.remove([cid])
            for cid, d in zip(new_ids, drafts):
                idx.lexical.add(cid, d.text)
            if vectors is not None and idx.vector is not None and idx.embedder_id == emb_id:
                idx.vector.add(new_ids, vectors)
            if previous:
                self.db.scrub_document_from_history(previous.id)
                if self.db.stored_path_refcount(previous.stored_path) == 0:
                    self._remove_stored_file(previous.stored_path)
            step(1.0, "Done")
            if previous:
                return ImportResult(status="updated", filename=display, document=doc, replaced_document_id=previous.id, message=f"Updated {display!r}: content changed, old version replaced and re-indexed ({len(drafts)} passages).{note}")
            return ImportResult(status="added", filename=display, document=doc, message=f"Imported {display!r}: {len(drafts)} passages indexed.{note}")
        except (IngestError, CognivaultError) as exc:
            return fail(str(exc))
        except MemoryError:
            return fail("Ran out of memory while processing this file. Try a smaller file or lower the chunk/batch sizes.")

    def _store_file(self, data: bytes, sha: str, ext: str) -> Path:
        dest = self.paths.uploads_dir / f"{sha}{ext}"
        if not dest.exists():
            fd, tmp = tempfile.mkstemp(dir=self.paths.uploads_dir)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        return dest

    def _remove_stored_file(self, stored_path: str) -> None:
        p = Path(stored_path)
        try:
            if p.resolve().parent == self.paths.uploads_dir.resolve() and p.exists():
                p.unlink()
        except OSError:
            pass

    # ------------------------------------------------------------------- delete
    def delete_document(self, doc_id: int, purge_conversations: bool = False) -> dict:
        """Delete a document and everything derived from it (chunks, vectors, index entries,
        stored copy, quoted excerpts in chat history). Optionally delete chats that cited it."""
        doc = self.db.get_document(doc_id)
        citing = self.db.conversations_citing(doc_id) if purge_conversations else set()
        _, removed = self.db.delete_document(doc_id)
        idx = self._indexes.get(doc.workspace_id)
        if idx is not None:
            for cid in removed:
                idx.lexical.remove(cid)
            if idx.vector is not None:
                idx.vector.remove(removed)
        file_removed = False
        if self.db.stored_path_refcount(doc.stored_path) == 0:
            self._remove_stored_file(doc.stored_path)
            file_removed = True
        scrubbed = self.db.scrub_document_from_history(doc_id)
        for cid in citing:
            self.db.delete_conversation(cid)
        return {"chunks_removed": len(removed), "file_removed": file_removed, "messages_scrubbed": scrubbed, "conversations_deleted": len(citing)}

    # -------------------------------------------------------------- consistency
    def check_consistency(self, ws_id: int) -> ConsistencyReport:
        idx = self._lexical(ws_id)
        chunks = self.db.iter_workspace_chunks(ws_id)
        chunk_ids = {c.id for c in chunks}
        note: Optional[str] = None
        try:
            idx = self._ensure_vector(ws_id, embed_missing=False)
            emb_id = idx.embedder_id
            vec_ids = idx.vector.ids() if idx.vector else set()
            db_vec_ids = set(self.db.load_vectors(ws_id, emb_id)[0])
        except ModelUnavailable as exc:
            emb_id, vec_ids, db_vec_ids = "unavailable", set(), set()
            note = f"Vector checks skipped: {exc}"
        lex_ids = idx.lexical.ids()
        docs = self.db.list_documents(ws_id)
        counts = self.db.chunk_count_by_doc(ws_id)
        return ConsistencyReport(
            workspace_id=ws_id,
            embedder_id=emb_id,
            n_chunks=len(chunk_ids),
            n_vectors_db=len(db_vec_ids),
            n_in_vector_index=len(vec_ids),
            n_in_lexical_index=len(lex_ids),
            missing_vectors=sorted(chunk_ids - db_vec_ids) if note is None else [],
            missing_in_vector_index=sorted(db_vec_ids - vec_ids) if note is None else [],
            orphan_in_vector_index=sorted(vec_ids - chunk_ids),
            missing_in_lexical_index=sorted(chunk_ids - lex_ids),
            orphan_in_lexical_index=sorted(lex_ids - chunk_ids),
            chunk_count_mismatch_docs=sorted(d.id for d in docs if counts.get(d.id, 0) != d.n_chunks),
            missing_upload_files=sorted(d.id for d in docs if not Path(d.stored_path).exists()),
            note=note,
        )

    # ---------------------------------------------------------------- retrieval
    def search(self, ws_id: int, query: str, mode: Mode = "hybrid", k: Optional[int] = None, doc_ids: Optional[list[int]] = None) -> RetrievalTrace:
        query = (query or "").strip()
        if not query:
            raise CognivaultError("Enter a question or search phrase.")
        if len(query) > 2000:
            raise CognivaultError("Query is too long (limit 2000 characters).")
        idx = self._ensure_vector(ws_id) if mode in ("semantic", "hybrid") else self._lexical(ws_id)
        reranker = self._get_reranker()
        return retrieve(
            db=self.db, index=idx, embedder=self.embedder if mode != "bm25" else None,
            settings=self.settings, query=query, mode=mode, k=k, doc_ids=doc_ids, reranker=reranker,
        )

    def _get_reranker(self) -> Optional[Reranker]:
        if not self.settings.use_reranker:
            return None
        if self.reranker is None:
            self.reranker = CrossEncoderReranker(self.settings.reranker_model)
        return self.reranker

    # ----------------------------------------------------------------------- QA
    def ask(self, ws_id: int, question: str, doc_ids: Optional[list[int]] = None, conversation_id: Optional[int] = None, mode: Mode = "hybrid", persist: bool = True, on_token: Optional[Callable[[str], None]] = None) -> tuple[Answer, Optional[int]]:
        """Answer a question. ``on_token`` receives the text-so-far while the model streams.

        Streamed text is a *draft*: citations are validated only after generation finishes,
        and the returned Answer is the validated result.
        """
        trace = self.search(ws_id, question, mode=mode, doc_ids=doc_ids)
        answer = generate_answer(question, trace, self.llm, self.settings, on_token=on_token)
        conv = conversation_id
        if persist:
            if conv is None:
                conv = self.db.create_conversation(ws_id, question)
            self.db.add_message(conv, "user", question)
            self.db.add_message(
                conv, "assistant", answer.text, answer.citations,
                meta={"status": answer.status, "warnings": answer.warnings, "reason": answer.reason, "model": answer.model, "timings_ms": answer.timings_ms},
            )
        return answer, conv

    # ------------------------------------------------------------------- status
    def warm_up(self) -> None:
        """Start loading local models in the background (never blocks, never uses the network)."""
        w = getattr(self.embedder, "warm", None)
        if callable(w):
            w()
        lw = getattr(self.llm, "warm", None)
        if callable(lw):
            lw()

    def embedding_status(self) -> dict:
        # Cheap path: do not load the model just to render a status badge.
        avail = getattr(self.embedder, "is_available", None)
        if callable(avail) and not getattr(self.embedder, "loaded", True):
            if avail():
                return {"ok": True, "id": None, "semantic": True, "message": "Installed locally (loading in background)."}
            return {"ok": False, "id": None, "semantic": True,
                    "message": f"Embedding model {self.embedder.model_name!r} is not installed locally. Run: python scripts/download_models.py --embedding {self.embedder.model_name}"}
        try:
            eid = self.embedder.embedder_id
            return {"ok": True, "id": eid, "semantic": getattr(self.embedder, "is_semantic", True), "message": "Ready."}
        except ModelUnavailable as exc:
            return {"ok": False, "id": None, "semantic": True, "message": str(exc)}

    def llm_status(self) -> dict:
        if isinstance(self.llm, OllamaClient):
            return self.llm.status()
        return {"reachable": True, "models": [self.llm.name], "model_installed": True, "message": "Custom LLM backend."}
