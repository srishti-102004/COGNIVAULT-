import numpy as np
import pytest

from cognivault.core.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from cognivault.core.errors import ModelUnavailable


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed(["The quick brown fox", "The quick brown fox"])
    assert np.allclose(a, b)
    assert abs(np.linalg.norm(a) - 1.0) < 1e-5
    assert e.embed([]).shape == (0, 512)


def test_hashing_similarity_reflects_word_overlap():
    e = HashingEmbedder()
    q, close, far = e.embed(["tcp handshake packets", "the tcp handshake uses packets", "bananas grow in warm climates"])
    assert float(q @ close) > float(q @ far) + 0.2


def test_real_embedder_never_downloads_missing_models():
    """With a model that is not cached locally, loading must fail fast with install guidance."""
    pytest.importorskip("sentence_transformers")
    emb = SentenceTransformerEmbedder("cognivault-tests/definitely-not-installed")
    with pytest.raises(ModelUnavailable) as exc:
        emb.embed_query("hello")
    assert "never downloads" in str(exc.value).lower()
    with pytest.raises(ModelUnavailable):
        _ = emb.dim


def test_local_model_loads_and_embeds_with_network_blocked(tmp_path):
    """The real SentenceTransformerEmbedder path, using a tiny model built on disk.

    Proves that a model saved under <models_dir>/<name with / -> __> is found and used with
    every non-local connection (including DNS) blocked - i.e. genuine offline operation.
    """
    pytest.importorskip("sentence_transformers")
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from cognivault.core import netguard

    raw = tmp_path / "raw"
    raw.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + "offline check the tcp handshake uses syn and ack packets".split()
    (raw / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(raw / "vocab.txt"))
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    BertModel(cfg).save_pretrained(raw)
    tok.save_pretrained(raw)
    word = models.Transformer(str(raw), max_seq_length=32)
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    models_dir = tmp_path / "models"
    SentenceTransformer(modules=[word, pool], device="cpu").save(str(models_dir / "cognivault-test__tiny"))

    netguard._state["blocked"].clear()
    netguard.enable()
    try:
        emb = SentenceTransformerEmbedder("cognivault-test/tiny", models_dir)
        vecs = emb.embed(["offline check", "the tcp handshake uses syn and ack packets"])
        assert vecs.shape == (2, 16) and abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-4
        assert netguard.blocked_attempts() == [], netguard.blocked_attempts()
    finally:
        netguard.disable()


def test_status_is_cheap_and_does_not_load_model(tmp_path):
    from cognivault.core.embeddings import SentenceTransformerEmbedder
    from cognivault.core.vault import Vault
    from cognivault.core.config import Settings

    class Spy(SentenceTransformerEmbedder):
        def _load_locked(self):  # pragma: no cover - must not be called
            raise AssertionError("status check must not load the model")

    emb = Spy("sentence-transformers/all-MiniLM-L6-v2", models_dir=tmp_path)
    assert emb.is_available() is False
    d = tmp_path / "sentence-transformers__all-MiniLM-L6-v2"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"x")
    assert emb.is_available() is True
    emb.warm()  # failing load in background must be swallowed
    if emb._warm_thread:
        emb._warm_thread.join(5)


def test_hf_offline_env_set_at_import():
    import os
    import cognivault.core.embeddings  # noqa: F401
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_llm_status_cached_and_keep_alive(monkeypatch):
    from cognivault.core.config import Settings
    from cognivault.core.llm import OllamaClient

    c = OllamaClient(Settings())
    calls = {"n": 0}

    def fake():
        calls["n"] += 1
        return {"reachable": False, "models": [], "model_installed": False, "message": "x"}

    monkeypatch.setattr(c, "_status_uncached", fake)
    c.status(); c.status(); c.status()
    assert calls["n"] == 1
    assert c._payload("s", "u", True)["keep_alive"] == "30m"
