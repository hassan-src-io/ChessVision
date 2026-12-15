"""Fetch only the ChessReD photos we need, without downloading the 24.6 GB zip.

Run on Colab (a CPU runtime is enough). It reads ``annotations.json`` from
``--root`` and pulls single photos out of the remote ``images.zip`` with HTTP
range requests (``pip install remotezip``):

* every ChessReD2K photo (train / val / test: these have piece boxes), and
* ``--extra`` more held-out test photos (seed 0) for end-to-end evaluation.

Each photo is shrunk to at most ``--max-side`` pixels (3072 -> 1600 by
default), which keeps the 2,478 photos at about 1.45 GB. The YOLO labels are
normalised, so resizing does not change them; only ``evaluate_photos.py
--gt-corners`` (original-pixel corners) would no longer match.

Four threads with retry and back-off avoid the HTTP 429 errors that 16 threads
caused. Re-running skips photos that are already done.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import time

from PIL import Image
from remotezip import RemoteZip

URL = ("https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/"
       "6329e969-616e-48e3-b893-a0379d1c15ba")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/content/chessred", help="folder with annotations.json")
    ap.add_argument("--extra", type=int, default=400, help="extra held-out test photos")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    A = json.load(open(os.path.join(args.root, "annotations.json"), encoding="utf8"))
    S = A["splits"]
    byid = {im["id"]: im["path"] for im in A["images"]}
    k2 = set().union(*(set(S["chessred2k"][s]["image_ids"]) for s in ("train", "val", "test")))
    rest = sorted(set(S["test"]["image_ids"]) - k2)
    random.seed(0)
    extra = random.sample(rest, args.extra)
    want = [byid[i] for i in sorted(k2 | set(extra))]
    done = [0]
    t0 = time.time()

    def ready(dst):
        try:
            return max(Image.open(dst).size) <= args.max_side
        except Exception:
            return False

    def fetch(chunk):
        z = None
        for p in chunk:
            dst = os.path.join(args.root, p)
            for attempt in range(10):
                if ready(dst):
                    break
                try:
                    if z is None:
                        z = RemoteZip(URL)
                    z.extract(p, args.root)
                    im = Image.open(dst).convert("RGB")
                    im.thumbnail((args.max_side, args.max_side))
                    im.save(dst, quality=92)
                except Exception:
                    z = None
                    time.sleep(15 * (attempt + 1))
            else:
                print("FAILED", p)
            done[0] += 1
            if done[0] % 200 == 0:
                print(done[0], "of", len(want), "after", round(time.time() - t0), "s", flush=True)

    n = args.threads
    list(cf.ThreadPoolExecutor(n).map(fetch, [want[i::n] for i in range(n)]))
    ok = sum(ready(os.path.join(args.root, p)) for p in want)
    print(f"all fetched in {round(time.time() - t0)} s; {ok} of {len(want)} ready")


if __name__ == "__main__":
    main()
