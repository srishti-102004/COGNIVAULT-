"""Cognivault - Intelligence That Stays Yours.   Run:  streamlit run app.py"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# Offline by construction: set before any ML library is imported, independent of connectivity.
for _k, _v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_HUB_DISABLE_TELEMETRY", "1"),
               ("TOKENIZERS_PARALLELISM", "false"), ("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")):
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from cognivault.core import compare, evaluation, export, knowledge_map, learning, netguard
from cognivault.core.errors import CognivaultError, ModelUnavailable
from cognivault.core.models import Answer, Citation
from cognivault.core.vault import Vault
from cognivault.ui import theme

netguard.enable()  # refuse any non-local connection while the app runs (see Privacy page)
st.set_page_config(page_title="Cognivault", page_icon=theme.favicon_path(), layout="wide")

PAGES = ["Dashboard", "Knowledge Library", "Document Chat", "Search Explorer", "Compare Documents", "Learning Studio", "Knowledge Map", "Evaluation Lab", "Privacy & Offline", "Settings"]
ICON = {"Dashboard": "◈", "Knowledge Library": "▤", "Document Chat": "✦", "Search Explorer": "⌕", "Compare Documents": "⇄", "Learning Studio": "✎", "Knowledge Map": "⌘", "Evaluation Lab": "◔", "Privacy & Offline": "⛨", "Settings": "⚙"}


@st.cache_resource(show_spinner=False)
def get_vault() -> Vault:
    v = Vault()
    v.warm_up()  # load the local embedding model in the background; the UI does not wait for it
    return v


vault = get_vault()
S = st.session_state
S.setdefault("page", "Dashboard")
S.setdefault("ws_id", None)
S.setdefault("conv_id", None)
S.setdefault("uploader_n", 0)
S.setdefault("last_answer", None)
st.markdown(theme.css(vault.settings.theme), unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def current_ws():
    wss = vault.list_workspaces()
    if not wss:
        return None
    ids = [w.id for w in wss]
    if S.ws_id not in ids:
        S.ws_id = ids[0]
    return next(w for w in wss if w.id == S.ws_id)


def need_workspace():
    ws = current_ws()
    if ws is None:
        st.info("Create your first workspace in the sidebar to begin.")
        st.stop()
    return ws


def setup_panel(need_llm: bool) -> None:
    """Clear setup guidance when a required local model is missing. Never downloads anything."""
    emb = vault.embedding_status()
    if not emb["ok"]:
        with st.container(border=True):
            st.markdown("#### Embedding model not installed")
            st.markdown(
                "Semantic search needs a local embedding model. Cognivault never downloads models on its own. "
                "While online **once**, run in a terminal:"
            )
            st.code(f"python scripts/download_models.py --embedding {vault.settings.embedding_model}", language="bash")
            st.caption(emb["message"].splitlines()[0])
            st.markdown("Keyword (BM25) search works without it. Alternatively choose the *hashing* backend in Settings (lexical only, not semantic).")
    if need_llm:
        llm = vault.llm_status()
        if not (llm["reachable"] and llm["model_installed"]):
            with st.container(border=True):
                st.markdown("#### Local language model not ready")
                st.markdown(llm["message"])
                st.code(f"ollama serve\nollama pull {vault.settings.llm_model}", language="bash")
                st.caption("Search and citations of retrieved passages still work; answer generation needs the model.")


def cite_html(text: str) -> str:
    return re.sub(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", r'<span class="cv-cite">[\1]</span>', text)


def show_citations(cites: list[Citation], key: str) -> None:
    if not cites:
        return
    st.markdown("**Evidence**")
    for c in cites:
        where = c.filename + (f" · page {c.page}" if c.page else "") + (f" · {c.section}" if c.section else "")
        with st.expander(f"[{c.label}]  {where}"):
            if c.deleted:
                st.caption("The source document was deleted; its text is no longer stored.")
            else:
                st.markdown(f'<div class="cv-passage">{theme.esc(c.excerpt)}</div>', unsafe_allow_html=True)


def show_message(role: str, text: str, cites: list[Citation], meta: dict, key: str) -> None:
    with st.chat_message(role):
        status = meta.get("status")
        if role == "assistant" and status == "abstained":
            st.markdown("🛈 **Not enough evidence**")
        elif role == "assistant" and status == "ungrounded":
            st.markdown("⚠ **Answer withheld (no verifiable citations)**")
        elif role == "assistant" and status == "error":
            st.error(text)
            return
        st.markdown(cite_html(theme.esc(text)) if role == "assistant" else theme.esc(text), unsafe_allow_html=True)
        for w in meta.get("warnings", []):
            st.caption("⚠ " + w)
        if meta.get("reason") and status in ("abstained", "ungrounded"):
            st.caption("Why: " + meta["reason"])
        show_citations(cites, key)


def doc_table(ws_id: int) -> pd.DataFrame:
    docs = vault.list_documents(ws_id)
    return pd.DataFrame(
        [{"File": d.filename, "Passages": d.n_chunks, "Pages/Sheets": d.n_pages or "", "Size (KB)": round(d.size_bytes / 1024, 1), "Added": d.added_at.replace("T", " ")[:16], "SHA-256": d.sha256[:10] + "…"} for d in docs]
    )


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f'<div class="cv-brand">{theme.mark(vault.settings.theme, 32)}<span>Cogni<b>vault</b></span></div><div class="cv-tag">Intelligence that stays yours</div>', unsafe_allow_html=True)
    for p in PAGES:
        if st.button(f"{ICON[p]}  {p}", key=f"nav_{p}", use_container_width=True, type="primary" if S.page == p else "secondary"):
            S.page = p
            st.rerun()
    st.divider()
    wss = vault.list_workspaces()
    if wss:
        names = {w.id: w.name for w in wss}
        current_ws()
        S.ws_id = st.selectbox("Workspace", list(names), index=list(names).index(S.ws_id), format_func=names.get, key="ws_select")
    with st.expander("New workspace", expanded=not wss):
        with st.form("new_ws", clear_on_submit=True):
            name = st.text_input("Name", placeholder="e.g. Semester 7 notes")
            if st.form_submit_button("Create", type="primary"):
                try:
                    S.ws_id = vault.create_workspace(name).id
                    S.conv_id = None
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    st.caption("🔒 Everything runs on this computer.")

page = S.page


# ---------------------------------------------------------------- Dashboard
def page_dashboard() -> None:
    st.markdown(f'<div class="cv-hero">{theme.mark(vault.settings.theme, 72)}<h1>Intelligence <span>That Stays Yours.</span></h1><div class="cv-sub">Your documents. Your knowledge. Your AI.</div></div>', unsafe_allow_html=True)
    ws = current_ws()
    if ws is None:
        st.info("**Start here:** create a workspace in the sidebar → import documents in *Knowledge Library* → ask questions in *Document Chat*.")
        return
    docs = vault.list_documents(ws.id)
    chunks = sum(d.n_chunks for d in docs)
    convs = vault.db.list_conversations(ws.id)
    a, b, c, d = st.columns(4)
    a.metric("Documents", len(docs)); b.metric("Indexed passages", chunks); c.metric("Conversations", len(convs)); d.metric("Workspace", ws.name)
    emb, llm = vault.embedding_status(), vault.llm_status()
    st.markdown("##### Status")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Embeddings:** " + (f'<span class="cv-ok">ready</span> · `{emb["id"]}`' if emb["ok"] else '<span class="cv-warn">not installed</span> (keyword search still works)'), unsafe_allow_html=True)
    c2.markdown("**Local LLM:** " + (f'<span class="cv-ok">ready</span> · `{vault.settings.llm_model}`' if llm["reachable"] and llm["model_installed"] else '<span class="cv-warn">not ready</span> — see Privacy & Offline'), unsafe_allow_html=True)
    if not docs:
        st.info("This workspace is empty. Open **Knowledge Library** to import PDF, DOCX, TXT, MD, CSV or XLSX files.")
    else:
        st.markdown("##### Recent documents")
        st.markdown(theme.html_table(doc_table(ws.id)), unsafe_allow_html=True)
    setup_panel(need_llm=True)


# ------------------------------------------------------------------ Library
def page_library() -> None:
    ws = need_workspace()
    st.header("Knowledge Library")
    st.caption(f"Workspace: **{ws.name}** · duplicates are detected by content hash · changed files are re-indexed on their own.")
    setup_panel(need_llm=False)
    for r in S.pop("import_results", []):
        {"added": st.success, "updated": st.success, "duplicate": st.info, "failed": st.error}[r.status](f"{r.filename}: {r.message}")
    files = st.file_uploader("Import documents", type=["pdf", "docx", "txt", "md", "csv", "xlsx"], accept_multiple_files=True, key=f"up_{S.uploader_n}")
    if files and st.button(f"Index {len(files)} file(s)", type="primary"):
        bar, msg = st.progress(0.0), st.empty()
        results = []
        for i, f in enumerate(files):
            def cb(frac, text, i=i, name=f.name):
                bar.progress(min((i + frac) / len(files), 1.0))
                msg.caption(f"{name}: {text}")
            results.append(vault.import_file(ws.id, f.name, f.getvalue(), progress=cb))
        S.import_results = results
        S.uploader_n += 1  # new widget key clears the file list
        st.rerun()
    st.markdown("##### Documents")
    docs = vault.list_documents(ws.id)
    if not docs:
        st.info("No documents yet. Upload files above to build your private index.")
        return
    st.markdown(theme.html_table(doc_table(ws.id)), unsafe_allow_html=True)
    with st.expander("Delete a document"):
        pick = st.selectbox("Document", docs, format_func=lambda d: d.filename, key="del_pick")
        purge = st.checkbox("Also delete chats that cited it", value=False)
        sure = st.checkbox("I understand this permanently removes its text, vectors and stored copy")
        if st.button("Delete document", disabled=not sure):
            out = vault.delete_document(pick.id, purge_conversations=purge)
            st.success(f"Deleted {pick.filename}: {out['chunks_removed']} passages removed, stored file removed: {out['file_removed']}.")
            st.rerun()
    with st.expander("Index health"):
        if st.button("Check consistency"):
            try:
                rep = vault.check_consistency(ws.id)
                if rep.ok:
                    st.success("Indexes and database agree.")
                else:
                    st.error("Inconsistencies found — click Repair.")
                st.json(rep.model_dump())
            except CognivaultError as e:
                st.error(str(e))
        if st.button("Repair / rebuild indexes"):
            bar = st.progress(0.0)
            try:
                rep = vault.reindex_workspace(ws.id, progress=lambda f, m: bar.progress(min(f, 1.0)))
                st.success("Rebuilt." if rep.ok else "Rebuilt, but issues remain."); st.json(rep.model_dump())
            except ModelUnavailable as e:
                st.error(str(e))


# --------------------------------------------------------------------- Chat
def page_chat() -> None:
    ws = need_workspace()
    docs = vault.list_documents(ws.id)
    st.header("Document Chat")
    setup_panel(need_llm=True)
    if not docs:
        st.info("Import documents first (Knowledge Library), then ask questions here.")
        return
    left, right = st.columns([3, 1])
    with right:
        st.markdown("**Scope**")
        sel = st.multiselect("Documents", docs, format_func=lambda d: d.filename, placeholder="All documents")
        mode = st.radio("Retrieval", ["hybrid", "semantic", "bm25"], horizontal=False)
        st.markdown("**History**")
        if st.button("＋ New chat", use_container_width=True):
            S.conv_id = None; S.last_answer = None; st.rerun()
        for cv in vault.db.list_conversations(ws.id)[:15]:
            if st.button(cv["title"][:34], key=f"cv_{cv['id']}", use_container_width=True, type="primary" if S.conv_id == cv["id"] else "secondary"):
                S.conv_id = cv["id"]; S.last_answer = None; st.rerun()
        if S.conv_id and st.button("Delete this chat", use_container_width=True):
            vault.db.delete_conversation(S.conv_id); S.conv_id = None; st.rerun()
        if S.conv_id:
            st.markdown("**Export this chat**")
            try:
                md = export.conversation_to_markdown(vault.db, S.conv_id, ws.name)
                st.download_button("Markdown (.md)", md, file_name=f"cognivault-chat-{S.conv_id}.md", mime="text/markdown", use_container_width=True)
                st.download_button("PDF (.pdf)", export.markdown_to_pdf(md), file_name=f"cognivault-chat-{S.conv_id}.pdf", mime="application/pdf", use_container_width=True)
            except Exception as e:  # export must never break the chat page
                st.caption(f"Export unavailable: {e}")
            st.caption("Exports include the cited passages (document text).")
    with left:
        if S.conv_id:
            for m in vault.db.get_messages(S.conv_id):
                show_message(m["role"], m["content"], m["citations"], m["meta"], f"m{m['id']}")
        else:
            st.caption("Ask a question about your documents. Answers cite the exact passages they came from.")
        la: Answer | None = S.last_answer
        if la and la.status in ("abstained", "ungrounded") and la.trace and la.trace.final:
            with st.expander("Passages that were retrieved (not used as an answer)"):
                for h in la.trace.final:
                    st.markdown(f"**{h.filename}**" + (f" · page {h.chunk.page}" if h.chunk.page else ""))
                    st.markdown(f'<div class="cv-passage">{theme.esc(h.chunk.text[:600])}</div>', unsafe_allow_html=True)
        q = st.chat_input("Ask your vault…")
        if q:
            with st.chat_message("user"):
                st.markdown(theme.esc(q))
            with st.chat_message("assistant"):
                box = st.empty()
                box.caption("Retrieving evidence…")

                def on_token(text: str) -> None:
                    box.markdown(theme.esc(text) + " ▌", unsafe_allow_html=True)

                try:
                    ans, conv = vault.ask(ws.id, q, doc_ids=[d.id for d in sel] or None, conversation_id=S.conv_id, mode=mode, on_token=on_token)
                    S.conv_id, S.last_answer = conv, ans
                except (CognivaultError, ValueError) as e:
                    box.empty(); st.error(str(e)); return
                box.caption("Streamed text is a draft. Verifying citations…")
            st.rerun()
        if la and la.timings_ms:
            t = la.timings_ms
            st.caption(f"Model: {la.model} · retrieval {t.get('total', 0):.0f} ms" + (f" · generation {t['generation'] / 1000:.1f} s" if 'generation' in t else ""))


# ----------------------------------------------------------- Search Explorer
def hits_df(hits) -> pd.DataFrame:
    return pd.DataFrame([{"#": i, "File": h.filename, "Page/Section": h.chunk.page or h.chunk.section or "", "Score": round(h.score, 4),
                          "Semantic": None if h.semantic_score is None else round(h.semantic_score, 3), "Sem rank": h.semantic_rank,
                          "BM25": None if h.bm25_score is None else round(h.bm25_score, 3), "BM25 rank": h.bm25_rank,
                          "Chunk": h.chunk.id, "Flags": ", ".join(h.flags)} for i, h in enumerate(hits, 1)])


def page_search() -> None:
    ws = need_workspace()
    docs = vault.list_documents(ws.id)
    st.header("Search Explorer")
    st.caption("Search without the LLM, and inspect exactly how retrieval ranked each passage (RAG Inspector).")
    if not docs:
        st.info("Import documents first."); return
    c1, c2, c3 = st.columns([4, 1.4, 1])
    q = c1.text_input("Query", placeholder="e.g. how does the TCP handshake work?")
    mode = c2.selectbox("Mode", ["hybrid", "semantic", "bm25"])
    k = c3.number_input("Top K", 1, 30, vault.settings.top_k)
    sel = st.multiselect("Limit to documents", docs, format_func=lambda d: d.filename, placeholder="All documents")
    if st.button("Search", type="primary") and q.strip():
        try:
            with st.spinner("Searching…"):
                S.trace = vault.search(ws.id, q, mode=mode, k=int(k), doc_ids=[d.id for d in sel] or None)
        except (CognivaultError, ValueError) as e:
            st.error(str(e)); S.pop("trace", None)
    tr = S.get("trace")
    if not tr:
        return
    if not tr.final:
        st.warning("No passages matched. Try different words, another mode, or check that documents are indexed."); return
    st.markdown("##### Top passages")
    for i, h in enumerate(tr.final, 1):
        where = h.filename + (f" · page {h.chunk.page}" if h.chunk.page else "") + (f" · {h.chunk.section}" if h.chunk.section else "")
        with st.expander(f"{i}. {where}  —  score {h.score:.4f}", expanded=(i == 1)):
            st.markdown(f'<div class="cv-passage">{theme.esc(h.chunk.text)}</div>', unsafe_allow_html=True)
            if h.flags:
                st.warning("Instruction-like text detected in this passage (" + ", ".join(h.flags) + "). It is treated as data only.")
    with st.expander("RAG Inspector", expanded=True):
        st.caption(f"mode={tr.mode} · k={tr.k} · reranked={tr.reranked} · params={tr.params}")
        st.markdown(theme.html_table(pd.DataFrame({"stage": list(tr.timings_ms), "ms": list(tr.timings_ms.values())})), unsafe_allow_html=True)
        t1, t2, t3, t4 = st.tabs(["Final", "Semantic", "BM25", "Fused"])
        for tab, hits in zip((t1, t2, t3, t4), (tr.final, tr.semantic, tr.bm25, tr.fused)):
            with tab:
                if hits:
                    st.markdown(theme.html_table(hits_df(hits)), unsafe_allow_html=True)
                else:
                    st.caption("No results in this stage.")


# ---------------------------------------------------------------- Compare
def _change_block(label: str, unit, name: str) -> None:
    if unit is None:
        return
    where = f" · {unit.loc}" if unit.loc else ""
    st.markdown(f"**{label}: {theme.esc(name)}**{where}")
    st.markdown(f'<div class="cv-passage">{theme.esc(unit.text)}</div>', unsafe_allow_html=True)


def page_compare() -> None:
    ws = need_workspace()
    docs = vault.list_documents(ws.id)
    st.header("Compare Documents")
    st.caption("Finds added, removed and reworded sentences, and flags *possible* contradictions (different numbers or negation). It is a heuristic: always check the sources.")
    if len(docs) < 2:
        st.info("Import at least two documents (for example two versions of a policy) in Knowledge Library.")
        return
    c1, c2 = st.columns(2)
    a = c1.selectbox("Document A (older)", docs, format_func=lambda d: d.filename, key="cmp_a")
    b = c2.selectbox("Document B (newer)", docs, index=1, format_func=lambda d: d.filename, key="cmp_b")
    if st.button("Compare", type="primary"):
        try:
            S.comparison = compare.compare_documents(a, b)
        except (CognivaultError, ValueError) as e:
            st.error(str(e)); S.pop("comparison", None)
    cmp_ = S.get("comparison")
    if not cmp_:
        return
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Similarity", f"{cmp_.similarity:.0%}")
    m2.metric("Contradictions?", len(cmp_.of_kind("contradiction")))
    m3.metric("Reworded", len(cmp_.of_kind("changed")))
    m4.metric("Only in A", len(cmp_.of_kind("removed")))
    m5.metric("Only in B", len(cmp_.of_kind("added")))
    if cmp_.truncated:
        st.warning("The documents are large; the comparison was truncated.")
    if not cmp_.changes:
        st.success("No differences found.")
    tabs = st.tabs(["Potential contradictions", "Reworded", f"Only in A", f"Only in B"])
    for tab, kind in zip(tabs, ("contradiction", "changed", "removed", "added")):
        with tab:
            items = cmp_.of_kind(kind)
            if not items:
                st.caption("Nothing here.")
            for i, ch in enumerate(items, 1):
                with st.container(border=True):
                    if ch.reason:
                        st.caption(ch.reason)
                    _change_block("A", ch.a, cmp_.doc_a)
                    _change_block("B", ch.b, cmp_.doc_b)
    st.download_button("Download comparison (Markdown)", compare.comparison_to_markdown(cmp_), file_name="cognivault-comparison.md", mime="text/markdown")


# ---------------------------------------------------------------- Learning
def page_learning() -> None:
    ws = need_workspace()
    docs = vault.list_documents(ws.id)
    st.header("Learning Studio")
    st.caption("Summaries, revision notes, flashcards, quizzes and glossaries made by your local model from your documents. Every item must cite a real passage; items that fail the checks are dropped and counted.")
    setup_panel(need_llm=True)
    if not docs:
        st.info("Import documents first.")
        return
    labels = {"summary": "Summary", "notes": "Revision notes", "flashcards": "Flashcards", "quiz": "Quiz", "glossary": "Glossary"}
    c1, c2 = st.columns([1, 2])
    kind = c1.selectbox("Create", list(labels), format_func=labels.get)
    sel = c2.multiselect("From documents", docs, format_func=lambda d: d.filename, placeholder="All documents")
    c3, c4 = st.columns([3, 1])
    topic = c3.text_input("Focus topic (optional)", placeholder="e.g. TCP handshake")
    n = c4.number_input("Items", 1, 20, 6, disabled=kind in ("summary", "notes"))
    if st.button("Generate", type="primary"):
        with st.spinner("Selecting passages and asking the local model…"):
            try:
                S.study = learning.generate_study(vault, ws.id, kind, doc_ids=[d.id for d in sel] or None, topic=topic, n=int(n))
                S.quiz_n = S.get("quiz_n", 0) + 1
            except (CognivaultError, ValueError) as e:
                st.error(str(e)); S.pop("study", None)
    m = S.get("study")
    if not m:
        return
    if m.status == "error":
        st.error(m.message); return
    if m.status == "empty":
        st.warning(m.message)
        for w in m.warnings:
            st.caption("⚠ " + w)
        return
    st.markdown(f"##### {labels[m.kind]}")
    if m.text:
        st.markdown(cite_html(theme.esc(m.text)), unsafe_allow_html=True)
    if m.kind == "flashcards":
        for i, it in enumerate(m.items, 1):
            with st.expander(f"{i}. {it['question']}"):
                st.markdown(theme.esc(it["answer"]))
                st.caption("Source: " + ", ".join(f"{c.filename}" + (f" p.{c.page}" if c.page else "") for c in it["citations"]))
    elif m.kind == "glossary":
        st.markdown(theme.html_table(pd.DataFrame([{"Term": it["term"], "Definition": it["definition"], "Source": ", ".join(it["sources"])} for it in m.items])), unsafe_allow_html=True)
    elif m.kind == "quiz":
        score = 0
        for i, it in enumerate(m.items):
            pick = st.radio(f"{i + 1}. {it['question']}", it["options"], index=None, key=f"quiz_{S.get('quiz_n', 0)}_{i}")
            if pick is not None:
                if it["options"].index(pick) == it["answer_index"]:
                    score += 1
                    st.success("Correct. " + it["explanation"])
                else:
                    st.error(f"Not quite. Correct answer: {it['options'][it['answer_index']]}. {it['explanation']}")
        st.caption(f"Score so far: {score} / {len(m.items)}")
    show_citations(m.citations, "study")
    if m.dropped:
        st.caption(f"{m.dropped} generated item(s) were dropped because they could not be verified against the sources.")
    for w in m.warnings:
        st.caption("⚠ " + w)
    st.caption(f"Model: {m.model} · {m.timings_ms.get('generation', 0) / 1000:.1f} s")
    d1, d2 = st.columns(2)
    d1.download_button("Download (Markdown)", learning.material_to_markdown(m), file_name=f"cognivault-{m.kind}.md", mime="text/markdown")
    if m.kind == "flashcards":
        d2.download_button("Download flashcards (CSV for Anki)", export.flashcards_to_csv(m.items), file_name="cognivault-flashcards.csv", mime="text/csv")


# --------------------------------------------------------------------- Map
def _plot_style(fig) -> None:
    dark = vault.settings.theme == "dark"
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F5F7FB" if dark else "#182338", margin=dict(l=10, r=10, t=30, b=10))


def page_map() -> None:
    import plotly.graph_objects as go

    ws = need_workspace()
    docs = vault.list_documents(ws.id)
    st.header("Knowledge Map")
    st.caption("Topics are distinctive words and phrases found in your passages; two topics are linked when they appear in the same passage. Pick a topic or link to read the evidence. No LLM involved.")
    if not docs:
        st.info("Import documents first.")
        return
    c1, c2, c3 = st.columns([3, 1, 1])
    sel = c1.multiselect("Documents", docs, format_func=lambda d: d.filename, placeholder="All documents", key="map_docs")
    max_topics = c2.number_input("Max topics", 5, 60, 25)
    min_pass = c3.number_input("Min passages", 1, 10, 2)
    km = knowledge_map.build_map(vault.db, ws.id, [d.id for d in sel] or None, int(max_topics), int(min_pass))
    if not km.topics:
        st.warning("No topics found. Try lowering 'Min passages' or importing more text.")
        return
    pos = knowledge_map.layout(km)
    dark = vault.settings.theme == "dark"
    ex, ey = [], []
    for e in km.edges:
        (x0, y0), (x1, y1) = pos[e.a], pos[e.b]
        ex += [x0, x1, None]; ey += [y0, y1, None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="rgba(139,175,255,.35)" if dark else "rgba(61,99,209,.35)"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=[pos[t.id][0] for t in km.topics], y=[pos[t.id][1] for t in km.topics], mode="markers+text",
        text=[t.label for t in km.topics], textposition="top center",
        marker=dict(size=[10 + 4 * min(t.n_passages, 8) for t in km.topics], color=["#72D6C2" if t.n_documents > 1 else "#8BAFFF" for t in km.topics], line=dict(width=1, color="#101827")),
        hovertext=[f"{t.label}: {t.n_passages} passage(s), {t.n_documents} document(s)" for t in km.topics], hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(height=520)
    _plot_style(fig)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Teal = topic found in more than one document · bigger = more supporting passages.")
    names = {t.id: t.label for t in km.topics}
    t1, t2 = st.tabs(["Topic evidence", "Relationship evidence"])
    with t1:
        tid = st.selectbox("Topic", [t.id for t in km.topics], format_func=lambda i: f"{names[i]}  ({next(t.n_passages for t in km.topics if t.id == i)} passages)")
        topic = next(t for t in km.topics if t.id == tid)
        for ch, fname in knowledge_map.passages(vault.db, topic.chunk_ids)[:12]:
            st.markdown(f"**{theme.esc(fname)}**" + (f" · page {ch.page}" if ch.page else "") + (f" · {theme.esc(ch.section)}" if ch.section else ""), unsafe_allow_html=True)
            st.markdown(f'<div class="cv-passage">{theme.esc(ch.text[:700])}</div>', unsafe_allow_html=True)
    with t2:
        if not km.edges:
            st.caption("No relationships found at these settings.")
        else:
            idx = st.selectbox("Relationship", range(len(km.edges)), format_func=lambda i: f"{names[km.edges[i].a]}  ↔  {names[km.edges[i].b]}  (together in {km.edges[i].weight} passage(s))")
            for ch, fname in knowledge_map.passages(vault.db, km.edges[idx].chunk_ids)[:8]:
                st.markdown(f"**{theme.esc(fname)}**" + (f" · page {ch.page}" if ch.page else ""), unsafe_allow_html=True)
                st.markdown(f'<div class="cv-passage">{theme.esc(ch.text[:700])}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- Evaluation
def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def page_eval() -> None:
    import plotly.graph_objects as go

    st.header("Evaluation Lab")
    try:
        ds = evaluation.load_dataset()
    except CognivaultError as e:
        st.error(str(e)); return
    st.caption(ds.description)
    st.caption("Runs on a built-in synthetic dataset in a temporary vault; your own documents are never touched. Every number below comes from an actual run on this computer.")
    emb = vault.embedding_status()
    if not emb["ok"]:
        st.warning("The embedding model is not installed, so semantic and hybrid retrieval will be reported as unavailable. BM25 still runs.")
    elif not emb.get("semantic", True):
        st.warning("The 'hashing' backend is lexical only, so 'semantic' results do not measure real semantic search.")
    c1, c2 = st.columns([1, 3])
    k = c1.number_input("K (passages kept)", 1, 10, 3)
    modes = c2.multiselect("Retrieval modes", list(evaluation.MODES), default=list(evaluation.MODES))
    cite = st.checkbox("Also run the end-to-end citation & abstention check with the local LLM (slow: one answer per question)")
    if st.button("Run evaluation", type="primary", disabled=not modes):
        bar = st.progress(0.0, text="Starting…")
        try:
            S.eval_report = evaluation.run_evaluation(vault.settings, vault.embedder, llm=vault.llm if cite else None, k=int(k), modes=tuple(modes),
                                                       progress=lambda f, m: bar.progress(min(max(float(f), 0.0), 1.0), text=str(m)))
        except (CognivaultError, ValueError) as e:
            st.error(str(e)); S.pop("eval_report", None)
        finally:
            bar.empty()
    rep = S.get("eval_report")
    if not rep:
        return
    st.caption(f"{rep.created_at} · embedder {rep.embedder_id} · {rep.n_documents} documents, {rep.n_chunks} passages, {rep.n_questions} questions · chunk {rep.chunk_size}/{rep.chunk_overlap} · fusion {rep.fusion} · K={rep.k}")
    rows = [{"Mode": m.mode, f"Hit@{rep.k}": _pct(m.hit_at_k), f"Recall@{rep.k}": _pct(m.recall_at_k), "MRR": "n/a" if m.mrr is None else f"{m.mrr:.3f}",
             "Abstention acc.": _pct(m.abstention_accuracy), "Mean ms": "n/a" if m.mean_latency_ms is None else f"{m.mean_latency_ms:.1f}",
             "p95 ms": "n/a" if m.p95_latency_ms is None else f"{m.p95_latency_ms:.1f}", "Note": m.note if (not m.available or m.note) else ""} for m in rep.modes]
    st.markdown(theme.html_table(pd.DataFrame(rows)), unsafe_allow_html=True)
    avail = [m for m in rep.modes if m.available]
    if avail:
        fig = go.Figure()
        for name, attr, color in (("Hit@K", "hit_at_k", "#8BAFFF"), ("Recall@K", "recall_at_k", "#72D6C2"), ("MRR", "mrr", "#E6C86E"), ("Abstention", "abstention_accuracy", "#C58BFF")):
            fig.add_trace(go.Bar(name=name, x=[m.mode for m in avail], y=[getattr(m, attr) or 0 for m in avail], marker_color=color))
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1], tickformat=".0%"), height=360, legend=dict(orientation="h"))
        _plot_style(fig)
        st.plotly_chart(fig, use_container_width=True)
    if rep.citation:
        c = rep.citation
        st.markdown("##### End-to-end (local LLM)")
        a, b, d = st.columns(3)
        a.metric("Citation correctness", _pct(c.citation_correctness), f"{c.citation_correct}/{c.answered} answered")
        b.metric("Abstention (end-to-end)", _pct(c.end_to_end_abstention), f"{c.correctly_abstained}/{c.n_unanswerable}")
        d.metric("Mean generation", f"{c.mean_generation_ms / 1000:.1f} s", c.model)
    elif rep.citation_note:
        st.caption(rep.citation_note)
    with st.expander("Per-question results"):
        st.markdown(theme.html_table(pd.DataFrame([r.model_dump() for r in rep.per_question])), unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    d1.download_button("Download report (Markdown)", evaluation.report_to_markdown(rep), file_name="cognivault-evaluation.md", mime="text/markdown")
    d2.download_button("Download raw results (JSON)", rep.model_dump_json(indent=2), file_name="cognivault-evaluation.json", mime="application/json")


# ------------------------------------------------------------------ Privacy
def page_privacy() -> None:
    st.header("Privacy & Offline Status")
    emb, llm = vault.embedding_status(), vault.llm_status()
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Embedding model**")
        st.markdown(f'<span class="cv-ok">ready</span> · `{emb["id"]}`' if emb["ok"] else '<span class="cv-warn">not installed</span>', unsafe_allow_html=True)
        if not emb["ok"]:
            st.caption(emb["message"].splitlines()[0])
        if emb["ok"] and not emb.get("semantic", True):
            st.warning("Hashing backend: lexical similarity only, not semantic.")
    with c2, st.container(border=True):
        st.markdown("**Local LLM (Ollama)**")
        st.markdown(f'<span class="cv-ok">ready</span> · `{vault.settings.llm_model}`' if llm["reachable"] and llm["model_installed"] else '<span class="cv-warn">not ready</span>', unsafe_allow_html=True)
        st.caption(llm["message"]); st.caption(f"Host: {vault.settings.ollama_host} (loopback only)")
    st.markdown("##### Network guard")
    if netguard.is_enabled():
        blocked = netguard.blocked_attempts()
        st.markdown('<span class="cv-ok">active</span> · this app refuses every connection except to this computer (localhost).', unsafe_allow_html=True)
        if blocked:
            st.warning(f"{len(blocked)} outside connection attempt(s) were blocked since the app started.")
            st.markdown(theme.html_table(pd.DataFrame(blocked)), unsafe_allow_html=True)
        else:
            st.caption("No outside connection attempts so far.")
        st.caption("This protects the Cognivault process only; it is not a firewall for your whole computer.")
    else:
        st.markdown('<span class="cv-warn">off</span> · COGNIVAULT_ALLOW_NETWORK=1 is set.', unsafe_allow_html=True)
    st.markdown("##### Where your data lives")
    st.markdown(theme.html_table(pd.DataFrame([("Database (documents, passages, vectors, chats)", str(vault.paths.db_path)), ("Stored copies of imported files", str(vault.paths.uploads_dir)), ("Local models folder", str(vault.paths.models_dir))], columns=["What", "Location"])), unsafe_allow_html=True)
    st.markdown("##### Counts")
    st.json(vault.db.stats())
    st.markdown("##### What Cognivault does and does not do")
    st.markdown(
        "- No cloud LLM or embedding APIs, no telemetry, no external fonts or scripts. Streamlit usage stats are switched off in `.streamlit/config.toml`.\n"
        "- The LLM host must be a loopback address; the app refuses anything else, and a network guard blocks every other outside connection while the app runs.\n"
        "- Models are never downloaded by the app. Installing dependencies and models needs internet once.\n"
        "- Files are stored **unencrypted** on this computer. Anyone with access to the folder can read them; use full-disk encryption for stronger protection.\n"
        "- Offline operation reduces exposure but is not a guarantee of complete security."
    )
    st.markdown("##### Delete data")
    ws = current_ws()
    if ws:
        with st.expander("Delete this workspace permanently"):
            ok = st.checkbox(f"Delete '{ws.name}' with all documents, vectors, stored files and chats")
            if st.button("Delete workspace", disabled=not ok):
                vault.delete_workspace(ws.id); S.ws_id = None; S.conv_id = None; st.rerun()


# ----------------------------------------------------------------- Settings
def page_settings() -> None:
    st.header("Settings")
    if S.get("flash"):
        st.success(S.pop("flash"))
    s = vault.settings
    with st.form("settings"):
        st.markdown("##### Appearance")
        theme_v = st.radio("Theme", ["dark", "light"], index=["dark", "light"].index(s.theme), horizontal=True)
        st.markdown("##### Indexing (applies to files imported from now on)")
        a, b = st.columns(2)
        chunk = a.number_input("Chunk size (characters)", 100, 4000, s.chunk_size, step=50)
        overlap = b.number_input("Chunk overlap", 0, 2000, s.chunk_overlap, step=10)
        maxmb = a.number_input("Max file size (MB)", 1, 500, s.max_file_mb)
        st.markdown("##### Retrieval")
        a, b, c = st.columns(3)
        topk = a.number_input("Top K passages", 1, 30, s.top_k)
        fusion = b.selectbox("Fusion", ["rrf", "weighted"], index=["rrf", "weighted"].index(s.fusion))
        w = c.slider("Semantic weight (weighted fusion)", 0.0, 1.0, s.semantic_weight)
        rerank = st.checkbox("Use local cross-encoder reranker (needs the model installed locally)", value=s.use_reranker)
        st.markdown("##### Embeddings")
        backend = st.selectbox("Backend", ["sentence-transformers", "hashing"], index=["sentence-transformers", "hashing"].index(s.embedding_backend),
                               help="'hashing' needs no model but is lexical only. It is never chosen automatically.")
        emb_model = st.text_input("Embedding model (name or local folder)", s.embedding_model)
        st.markdown("##### Local LLM (Ollama)")
        a, b = st.columns(2)
        llm_model = a.text_input("Model", s.llm_model, help="Small laptops: llama3.2:3b or qwen2.5:3b. 8 GB+ RAM: 7-8B models.")
        host = b.text_input("Ollama host (loopback only)", s.ollama_host)
        a, b, c = st.columns(3)
        temp = a.slider("Temperature", 0.0, 1.0, s.temperature)
        npred = b.number_input("Max answer tokens", 32, 4096, s.num_predict, step=32)
        nctx = c.number_input("Context window (tokens)", 1024, 32768, s.num_ctx, step=512)
        a, b = st.columns(2)
        ctx_chars = a.number_input("Max context characters", 500, 40000, s.max_context_chars, step=500)
        timeout = b.number_input("Request timeout (s)", 10, 1800, s.request_timeout_s)
        strict = st.checkbox("Strict citations: withhold answers that have no verifiable citation", value=s.strict_citations)
        if st.form_submit_button("Save settings", type="primary"):
            try:
                vault.update_settings(theme=theme_v, chunk_size=int(chunk), chunk_overlap=int(overlap), max_file_mb=int(maxmb), top_k=int(topk), fusion=fusion,
                                      semantic_weight=float(w), use_reranker=rerank, embedding_backend=backend, embedding_model=emb_model.strip(),
                                      llm_model=llm_model.strip(), ollama_host=host.strip(), temperature=float(temp), num_predict=int(npred), num_ctx=int(nctx),
                                      max_context_chars=int(ctx_chars), request_timeout_s=int(timeout), strict_citations=strict)
                S.flash = "Settings saved."; st.rerun()
            except ValueError as e:
                st.error(f"Not saved: {e}")
    st.caption("Hardware guidance: 8 GB RAM / no GPU → llama3.2:3b + MiniLM embeddings (default). 16 GB+ → 7-8B models. Larger chunk sizes use more context per answer.")


PAGE_FUNCS = {
    "Dashboard": page_dashboard, "Knowledge Library": page_library, "Document Chat": page_chat, "Search Explorer": page_search,
    "Compare Documents": page_compare, "Learning Studio": page_learning, "Knowledge Map": page_map, "Evaluation Lab": page_eval,
    "Privacy & Offline": page_privacy, "Settings": page_settings,
}
PAGE_FUNCS[page]()
