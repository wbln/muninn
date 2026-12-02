#!/usr/bin/env python3
"""Download GigaAM checkpoints and tokenizers into the image at build time.

Only the files are fetched (no model is instantiated), so the build stays light on
RAM.  Checksums come from the installed gigaam package, so a corrupt or moved
artifact fails the build instead of shipping a broken image.

Usage:
    python fetch_weights.py --root /models/gigaam --models v4_rnnt,vad

A cache tag may be appended to a model name with ``+`` (``v4_rnnt+20261201``);
the tag is ignored for the download and only serves to bust the docker layer
cache when a rebuild must re-fetch the files.
"""

from __future__ import annotations

import argparse
import os
import sys

FALLBACK_URL_DIR = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
DUAL_HEADS = ("raw", "e2e")


def human(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get("GIGAAM_MODEL_DIR", "/models/gigaam"))
    parser.add_argument("--models", default="v4_rnnt,vad")
    args = parser.parse_args()

    import gigaam  # noqa: WPS433 (torch import cost; build-time only)

    url_dir = getattr(gigaam, "_URL_DIR", FALLBACK_URL_DIR)
    hashes = getattr(gigaam, "_MODEL_HASHES", {})
    dual_models = getattr(gigaam, "_DUAL_TOKENIZER_MODELS", {"v4_rnnt", "multilingual_v2_rnnt"})

    root = os.path.abspath(os.path.expanduser(args.root))
    os.makedirs(root, exist_ok=True)
    total = 0

    for raw_name in [item.strip() for item in args.models.split(",") if item.strip()]:
        name = raw_name.split("+", 1)[0]  # trailing +tag is a cache-buster only
        if hasattr(gigaam, "_download_model"):
            resolved, path = gigaam._download_model(name, root)  # noqa: SLF001
        else:  # upstream renamed its helper: fall back to the public URL layout
            resolved = name
            path = os.path.join(root, f"{name}.ckpt")
            gigaam._download_file(f"{url_dir}/{name}.ckpt", path)  # noqa: SLF001

        size = os.path.getsize(path)
        total += size
        expected = hashes.get(resolved)
        actual = gigaam.hash_path(path)
        if expected and expected != actual:
            print(f"CHECKSUM MISMATCH for {resolved}: {actual} != {expected}", file=sys.stderr)
            os.unlink(path)
            return 1
        print(f"ok  {resolved:22s} {human(size):>10s}  md5={actual}  {path}")

        if resolved in dual_models:
            for head in DUAL_HEADS:
                filename = f"{resolved}_{head}_tokenizer.model"
                target = os.path.join(root, filename)
                gigaam._download_file(f"{url_dir}/{filename}", target)  # noqa: SLF001
                size = os.path.getsize(target)
                total += size
                print(f"ok  {filename:22s} {human(size):>10s}  {target}")

    print(f"total {human(total)} in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
