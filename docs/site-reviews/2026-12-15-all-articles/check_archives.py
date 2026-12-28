"""Audit a local Hugo build's article ZIPs, without extracting or running them."""

import argparse
import ast
import json
import re
import stat
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile

LINK = re.compile(r"https://chase6305\.github\.io/[^\s)<>）]+")


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        self.ids.update(value for key, value in attrs if key == "id")


def check_link(root, url, totals):
    parts = urlsplit(url)
    page = (root / unquote(parts.path[1:])).resolve()
    if page.is_dir():
        page = (page / "index.html").resolve()
    if root not in page.parents or not page.is_file():
        raise ValueError(f"missing local page for {url}")
    totals["links"] += 1
    if parts.fragment:
        anchors = Anchors()
        anchors.feed(page.read_text(encoding="utf-8"))
        anchors.close()
        if unquote(parts.fragment) not in anchors.ids:
            raise ValueError(f"missing chapter for {url}")
        totals["anchors"] += 1


def check_zip(path, root, totals):
    with ZipFile(path) as bundle:
        names = set()
        readmes = 0
        for member in bundle.infolist():
            name = member.filename
            relative = PurePosixPath(name)
            if (PureWindowsPath(name).anchor or "\\" in name or ".." in relative.parts
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"nonportable archive member {name!r}")
            key = relative.as_posix().casefold()
            if key in names:
                raise ValueError(f"ambiguous archive member {name!r}")
            names.add(key)
            # A full read verifies the member CRC, including non-source assets.
            data = bundle.read(member)
            totals["members"] += 1
            if name.endswith(".py"):
                ast.parse(data, filename=name)
                totals["python"] += 1
            elif name.endswith(".json"):
                try:
                    json.loads(data)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
                totals["json"] += 1
            if "readme" in relative.name.casefold() and not member.is_dir():
                readmes += 1
                for url in LINK.findall(data.decode("utf-8")):
                    check_link(root, url, totals)
        if not readmes:
            raise ValueError("missing README")
    totals["archives"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, help="fresh local Hugo output directory")
    root = parser.parse_args().public.resolve()
    totals = Counter()
    errors = []
    for path in sorted((root / "posts").rglob("*.zip")):
        try:
            check_zip(path, root, totals)
        except (BadZipFile, OSError, SyntaxError, ValueError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))
    if not totals["archives"]:
        raise SystemExit(f"No article ZIPs in {root / 'posts'}")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
