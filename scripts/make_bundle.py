"""Build dist/uavsim-<version>.zip: source, tests, docs and the small result files, without outputs, assets, notebooks or checkpoints.
    python scripts/make_bundle.py
Refuses to write the zip if any text file matches the private patterns (generic token/email patterns plus $BUNDLE_PRIVATE), so private names cannot leak by accident."""
import os
import re
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uavsim import __version__

TOP = ["uavsim", "experiments", "tests", "docs", "scripts", "isaac", "blender", "models"]
FILES = ["LICENSE", "README.md", "CHANGELOG.md", "pyproject.toml", "requirements.txt", "requirements-lock.txt", ".gitignore", "assets/species.json", "notebooks/tutorial.ipynb"]
RESULTS = ["reports/search_sweep", "notebooks/kaggle"]                 # small tables, figure, raw eval.json / train_log.csv; other report folders hold GIFs and checkpoints
SKIP_DIRS = {"__pycache__", ".pytest_cache", "checkpoints", "gifs"}
SKIP_EXT = {".pyc"}                     # docs/media holds the demo GIFs and models/ the sample checkpoint; report GIFs and checkpoints live in folders that are skipped by name
_GENERIC = r"gmail\.com|gho_[A-Za-z0-9]|ghp_[A-Za-z0-9]|KGAT[_]|access_tok[e]n"        # email domain, token values, token file name
# Names to keep out (accounts, local user name) are NOT written here: set BUNDLE_PRIVATE="name1|name2" before running.
PRIVATE = re.compile(_GENERIC + ("|" + os.environ["BUNDLE_PRIVATE"] if os.environ.get("BUNDLE_PRIVATE") else ""), re.I)


def collect():
    out = []
    for top in TOP + RESULTS:
        for d, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            out += [os.path.join(d, f) for f in files if os.path.splitext(f)[1] not in SKIP_EXT]
    out += [os.path.join(ROOT, f) for f in FILES if os.path.exists(os.path.join(ROOT, f))]
    return out


def main():
    files = collect()
    bad = []
    for f in files:
        if os.path.splitext(f)[1] in {".png", ".usda", ".usd", ".glb"}:
            continue
        try:
            txt = open(f, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        if PRIVATE.search(txt):
            bad.append(os.path.relpath(f, ROOT))
    if bad:
        sys.exit("refusing to bundle: private names found in " + ", ".join(bad))
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    name = f"uavsim-{__version__}"
    path = os.path.join(ROOT, "dist", name + ".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, os.path.join(name, os.path.relpath(f, ROOT)))
    print(f"{path}: {len(files)} files, {os.path.getsize(path) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
