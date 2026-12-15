"""Build a self-contained viewer with no HTTP server, network or model dependencies."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from check_traces import verify

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "execution_traces.html")
    cli.add_argument("--lang", choices=["en", "zh"], default="en")
    args = cli.parse_args()
    if (
        args.output.suffix.lower() != ".html"
        or args.output.resolve() == Path(__file__).with_name("viewer.html").resolve()
    ):
        cli.error("Choose a new HTML destination outside the viewer template")
    records = ROOT / "records"
    report = verify(records)
    blobs = []
    for entry in report:
        path = records / "traces" / entry["file"]
        # Encode the data so tool outputs can never break out of the script block.
        blob = base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=6, mtime=0)).decode(
            "ascii"
        )
        blobs.append({"file": path.stem, "data": blob})
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    page = template.replace("__INITIAL_LANGUAGE__", args.lang).replace(
        "/*RECORDS*/[]", json.dumps(blobs)
    )
    args.output.write_text(page, encoding="utf-8")
    print(f"Open {args.output.resolve()} in a recent browser.")


if __name__ == "__main__":
    main()
