#!/usr/bin/env python
"""Screenshots of the two pages bindview writes for a reader, for the manual: ``docs/images/screens``.

    python scripts/build_docs_screens.py
    python scripts/build_docs_screens.py --chrome /path/to/chrome

``arrange.*.png`` is the page that ``dia.arrange("arrange.html")`` writes for imatinib in c-Kit; ``report.*.png`` the
page of ``bindview report testdata/kit_imatinib``. Each is taken by Chrome without a window, at twice the resolution,
in a profile of its own that is thrown away afterwards, once light and once dark. The pages have no dark style of
their own: the dark pictures are the pages as Chrome darkens them by itself (``WebContentsForceDark``), with the
figure of the arrange page drawn in the dark theme (``theme="dark"``). They are pictures of pages, not figures of the
library, and not compared by ``build_docs_images.py --check``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "screens"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
sys.path.insert(0, str(ROOT / "src"))


def pages(folder: Path, theme: str) -> "dict[str, Path]":
    """The two pages, written into ``folder``, the figure of the arrange page in ``theme``."""
    from bindview import Diagram

    meta = json.loads((ROOT / "testdata" / "kit_imatinib" / "meta.json").read_text(encoding="utf-8"))["ligand"]
    dia = Diagram.from_structure(ROOT / "testdata" / "kit_imatinib" / "model.cif.gz", "STI", meta["smiles"],
                                 str(ROOT / "testdata" / "kit_imatinib" / "interactions.tsv"), name="imatinib")
    dia.arrange(str(folder / "arrange.html"), theme=theme)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, "-m", "bindview", "report", "testdata/kit_imatinib", "-o", str(folder / "report.html")],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    return {"arrange": folder / "arrange.html", "report": folder / "report.html"}


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chrome", default=CHROME, help="the program of Chrome or Chromium")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    dark = ["--force-dark-mode", "--enable-features=WebContentsForceDark"]
    for theme in ("light", "dark"):
        with tempfile.TemporaryDirectory() as tmp:
            for name, page in pages(Path(tmp), theme).items():
                shot = OUT / f"{name}.{theme}.png"
                shot.unlink(missing_ok=True)
                # Chrome can end with a status other than 0 after it has written the picture: the picture is the test.
                subprocess.run([args.chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                                f"--user-data-dir={Path(tmp) / 'profile'}", "--hide-scrollbars", "--force-device-scale-factor=2",
                                "--window-size=1100,820", *(dark if theme == "dark" else []), f"--screenshot={shot}", page.as_uri()],
                               capture_output=True, timeout=120)
                if not shot.exists() or shot.stat().st_size == 0:
                    print(f"{shot.relative_to(ROOT)} was not written")
                    return 1
                print(f"wrote {shot.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
