import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_models.py"


@pytest.fixture
def dm(tmp_path, monkeypatch):
    monkeypatch.setenv("COGNIVAULT_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("download_models_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_model(folder: Path) -> Path:
    folder.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (folder / name).write_text("x")
    return folder


def test_offline_gives_clear_guidance_and_exit_code_2(dm, monkeypatch, capsys):
    monkeypatch.setattr(dm, "is_online", lambda *a, **k: False)
    monkeypatch.setattr("sys.argv", ["download_models.py"])
    assert dm.main() == 2
    out = capsys.readouterr().out
    assert "No internet connection" in out and "--from-folder" in out and "all-MiniLM-L6-v2" in out


def test_install_from_folder_places_model_where_the_app_looks(dm, tmp_path, monkeypatch, capsys):
    src = _fake_model(tmp_path / "usb" / "all-MiniLM-L6-v2")
    monkeypatch.setattr("sys.argv", ["download_models.py", "--from-folder", str(src)])
    assert dm.main() == 0
    dest = dm.target_dir(dm.AppPaths.default(), dm.DEFAULT_EMBEDDING)
    assert (dest / "config.json").exists() and (dest / "model.safetensors").exists()
    # the embedder resolves exactly this folder (no network lookup needed)
    from cognivault.core.embeddings import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder(dm.DEFAULT_EMBEDDING, dm.AppPaths.default().models_dir)
    assert emb._resolve() == str(dest)


def test_incomplete_folder_is_rejected(dm, tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "config.json").write_text("x")
    monkeypatch.setattr("sys.argv", ["download_models.py", "--from-folder", str(bad)])
    assert dm.main() == 1
    assert "Missing" in capsys.readouterr().out


def test_check_reports_not_installed_offline(dm, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["download_models.py", "--check"])
    assert dm.main() == 1
    assert "NOT INSTALLED" in capsys.readouterr().out
