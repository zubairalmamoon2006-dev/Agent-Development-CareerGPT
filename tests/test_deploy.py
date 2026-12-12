"""Startup index download (careergpt/bootstrap.py). Offline: the HF call is faked."""
import shutil
import zipfile

import huggingface_hub
import pytest

from careergpt.bootstrap import ensure_index


def _fake_hub(monkeypatch, tmp_path, names):
    src = tmp_path / "src.zip"
    with zipfile.ZipFile(src, "w") as zf:
        for n in names:
            info = zipfile.ZipInfo("x")
            info.filename = n  # bypass ZipInfo's own separator clean-up
            zf.writestr(info, b"data")
    calls = []

    def download(repo_id, filename, repo_type, token, local_dir):
        calls.append((repo_id, filename, repo_type, token))
        return shutil.copy(src, f"{local_dir}/{filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return calls


@pytest.mark.parametrize("names", [
    ["chroma_db_bge/chroma.sqlite3", "chroma_db_bge/uuid/data.bin"],
    ["chroma.sqlite3", "uuid/data.bin"],
    ["chroma_db_bge\\chroma.sqlite3", "chroma_db_bge\\uuid\\data.bin"],
])
def test_downloads_and_unzips_any_layout(monkeypatch, tmp_path, names):
    monkeypatch.setenv("HF_TOKEN", "tok")
    calls = _fake_hub(monkeypatch, tmp_path, names)
    target = tmp_path / "app" / "chroma_db_bge"
    assert ensure_index(str(target), "me/index", "i.zip") is True
    assert calls == [("me/index", "i.zip", "dataset", "tok")]
    assert (target / "chroma.sqlite3").is_file() and (target / "uuid" / "data.bin").is_file()
    assert [p.name for p in target.parent.iterdir()] == ["chroma_db_bge"]  # temp cleaned up
    assert ensure_index(str(target), "me/index", "i.zip") is False  # second start: no download
    assert len(calls) == 1


def test_no_repo_configured_is_a_no_op(tmp_path):
    assert ensure_index(str(tmp_path / "db"), "", "i.zip") is False


@pytest.mark.parametrize("names", [["other.txt"], ["../evil/chroma.sqlite3"]])
def test_bad_archive_fails_loudly(monkeypatch, tmp_path, names):
    _fake_hub(monkeypatch, tmp_path, names)
    target = tmp_path / "app" / "db"
    with pytest.raises(RuntimeError):
        ensure_index(str(target), "me/index", "i.zip")
    assert not target.exists()
