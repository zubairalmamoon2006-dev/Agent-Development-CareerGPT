"""Fetch the Chroma index at startup when it is not on disk (deployments).

The index is gitignored, so a fresh container has none. If CHROMA_DIR has no
chroma.sqlite3 and HF_DATASET_REPO is set, ensure_index() downloads
HF_DATASET_FILE from that (private) Hugging Face dataset, using HF_TOKEN, and
unzips it into CHROMA_DIR. With an index on disk it does nothing, so local runs
are unaffected.
"""
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from .config import CHROMA_DIR, HF_DATASET_FILE, HF_DATASET_REPO

log = logging.getLogger("uvicorn.error")  # shows up in the server's own output
_DB_FILE = "chroma.sqlite3"


def _unzip(archive: Path, dest: Path) -> None:
    """extractall(), but tolerating the backslash entry names that Windows
    PowerShell's Compress-Archive writes (on Linux they would otherwise become
    single files literally named 'chroma_db_bge\\chroma.sqlite3')."""
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f"unsafe path in {archive.name}: {info.filename}")
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)


def ensure_index(chroma_dir: str = CHROMA_DIR, repo_id: str = HF_DATASET_REPO,
                 filename: str = HF_DATASET_FILE) -> bool:
    """Return True if the index was downloaded, False if nothing was done.

    Download or archive problems raise: Chroma would otherwise create an EMPTY
    database and the server would answer with no data behind it.
    """
    target = Path(chroma_dir)
    if (target / _DB_FILE).is_file():
        return False
    if not repo_id:
        log.warning("No Chroma index at %s and HF_DATASET_REPO is not set: "
                    "searches will find nothing.", target)
        return False
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"{target} has files but no {_DB_FILE}; move it away and restart")

    from huggingface_hub import hf_hub_download

    log.info("No Chroma index at %s, downloading %s from dataset %s", target, filename, repo_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Work next to the target: same filesystem, so the final move is a rename and
    # an interrupted start never leaves a half-written index in CHROMA_DIR.
    with tempfile.TemporaryDirectory(prefix=".chroma_download_", dir=target.parent) as tmp:
        archive = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset",
                                       token=os.getenv("HF_TOKEN") or None, local_dir=tmp))
        unpacked = Path(tmp) / "unpacked"
        _unzip(archive, unpacked)
        # The zip may hold the folder itself or just its contents.
        found = sorted(unpacked.rglob(_DB_FILE), key=lambda p: len(p.parts))
        if not found:
            raise RuntimeError(f"{filename} from {repo_id} contains no {_DB_FILE}")
        if target.exists():
            target.rmdir()  # empty, checked above
        shutil.move(str(found[0].parent), str(target))
    log.info("Chroma index ready at %s", target)
    return True
