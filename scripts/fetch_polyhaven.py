"""Tải model CC0 từ Poly Haven về assets/raw/polyhaven/<id>/.

    python scripts/fetch_polyhaven.py                      # chỉ liệt kê dung lượng, KHÔNG tải
    python scripts/fetch_polyhaven.py --download           # tải thật (gltf, 1k)
    python scripts/fetch_polyhaven.py --fmt usd --res 2k --download tree_stump_01 fern_02

Mặc định chỉ in kích thước. Cây to (pine_tree_01, fir_tree_01) có hàng chục triệu polygon: xem số liệu trước.
Kiểm md5 từng file; file đã có và đúng md5 thì bỏ qua.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.polyhaven.com/files/"
UA = {"User-Agent": "asset-fetch"}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "raw", "polyhaven")

DEFAULT = ["tree_stump_01", "tree_stump_02", "dead_tree_trunk_02", "jacaranda_tree", "pine_sapling_small",
           "fir_sapling", "tree_small_02", "fir_tree_01", "pine_tree_01", "fern_02", "grass_medium_01", "shrub_01"]


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)


TEX_MAPS = ("Diffuse", "nor_gl", "Rough")


def plan(asset, fmt, res):
    """-> list of (relative_path, url, size, md5) for the main file and everything it includes.
    fmt == "tex": a PBR texture set (jpg maps TEX_MAPS), written to assets/raw/polyhaven_tex/<id>/."""
    with get(API + asset) as r:
        d = json.load(r)
    if fmt == "tex":
        return [(f"{m}_{res}.jpg", d[m][res]["jpg"]["url"], d[m][res]["jpg"]["size"], d[m][res]["jpg"]["md5"]) for m in TEX_MAPS]
    main = d[fmt][res][fmt]
    files = [(os.path.basename(main["url"]), main["url"], main["size"], main["md5"])]
    files += [(p, v["url"], v["size"], v["md5"]) for p, v in main.get("include", {}).items()]
    return files


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(asset, files, out=OUT):
    for rel, url, size, want in files:
        dst = os.path.join(out, asset, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and md5(dst) == want:
            continue
        with get(url) as r, open(dst, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        if md5(dst) != want:
            os.remove(dst)
            raise IOError(f"md5 sai: {rel}")
        print(f"  {asset}/{rel}  {size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("assets", nargs="*", default=DEFAULT)
    ap.add_argument("--fmt", default="gltf", choices=["gltf", "usd", "fbx", "blend", "tex"])
    ap.add_argument("--res", default="1k", choices=["1k", "2k", "4k", "8k"])
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    total = 0
    for asset in a.assets:
        try:
            files = plan(asset, a.fmt, a.res)
        except (urllib.error.HTTPError, KeyError) as e:
            print(f"{asset}: bỏ qua ({e!r}); sai id hoặc không có {a.fmt}/{a.res}", file=sys.stderr)
            continue
        mb = sum(f[2] for f in files) / 1e6
        total += mb
        print(f"{asset:24s} {len(files):3d} file {mb:9.1f} MB")
        if a.download:
            fetch(asset, files, os.path.join(os.path.dirname(OUT), "polyhaven_tex") if a.fmt == "tex" else OUT)
    print(f"tổng {total:.1f} MB" + ("" if a.download else "  (chưa tải; thêm --download)"))


if __name__ == "__main__":
    main()
