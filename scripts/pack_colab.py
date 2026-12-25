"""Pack the source for a Colab run of `team_survey_land`, at the repo root:

    python scripts/pack_colab.py
      team_survey_src.zip       clean source (no .git, outputs, caches, reports, media)
      team_survey_colab.ipynb   notebooks/colab_team_survey.ipynb with that zip embedded, so only this one file has to be uploaded

Both are generated files (git-ignored): run it again after changing the code.
"""
import base64
import hashlib
import io
import json
import os
import textwrap
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEEP = ("uavsim", "experiments", "tests", "scripts", "notebooks")
FILES = ("pyproject.toml", "README.md", "CHANGELOG.md", "CLAUDE.md", "LICENSE", "requirements.txt", "models/land_stage100.pt", "models/README.md")
TEXT = (".py", ".md", ".toml", ".txt", ".ipynb")


def source_files():
    out = [f for f in FILES if os.path.exists(os.path.join(ROOT, f))]
    for top in KEEP:
        for d, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.startswith("."))
            out += [os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, "/") for f in sorted(files) if f.endswith(TEXT)]
    return out


def make_zip(names):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in names:
            data = open(os.path.join(ROOT, f), "rb").read()
            if f.endswith(TEXT):
                data = data.replace(b"\r\n", b"\n")
            z.writestr(zipfile.ZipInfo(f, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return b.getvalue()


def main():
    names = source_files()
    with open(os.path.join(ROOT, "team_survey_src.zip"), "wb") as f:
        f.write(make_zip(names))
    lean = make_zip([f for f in names if not f.startswith(("models/", "notebooks/", "tests/"))])     # what training needs, for the notebook
    nb = json.load(open(os.path.join(ROOT, "notebooks", "colab_team_survey.ipynb"), encoding="utf-8"))
    cell = next(c for c in nb["cells"] if any("SRC_B64 = " in line for line in c["source"]))
    text = "\n".join(textwrap.wrap(base64.b64encode(lean).decode(), 4000))
    cell["source"] = [f'SRC_B64, SRC_SHA = """\n{text}\n""", "{hashlib.sha256(lean).hexdigest()}"\n' if line.startswith("SRC_B64 = ") else line
                      for line in cell["source"] if not line.startswith("SRC_SHA = ")]
    cell["source"] = "".join(cell["source"]).splitlines(True)
    with open(os.path.join(ROOT, "team_survey_colab.ipynb"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, ensure_ascii=False)
    for n in ("team_survey_src.zip", "team_survey_colab.ipynb"):
        print(f"{n}: {os.path.getsize(os.path.join(ROOT, n)) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
