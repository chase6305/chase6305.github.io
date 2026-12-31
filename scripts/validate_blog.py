#!/usr/bin/env python3
"""Read-only checks for reviewed posts and Hugo's generated local links."""
import argparse
import ast
import json
import os
import posixpath
import re
import subprocess
import textwrap
import xml.etree.ElementTree as ET
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ARTICLE_FILE_TYPES = {".zip", ".txt", ".py", ".cpp", ".ui", ".urdf", ".yaml", ".json", ".csv"}


def image_dimension_matches(value, attribute):
    """Compare JSON numbers with HTML dimensions, including minified 2e3."""
    try:
        return type(value) in (int, float) and value == int(attribute)
    except (TypeError, ValueError):
        return False


def code_blocks(text):
    """Yield language, content, and opening line for fenced code (including lists)."""
    fence = None
    lines = []
    for number, line in enumerate(text.splitlines(), 1):
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None:
            if re.match(r"^\s*(?:\\`){3,}", line):
                raise ValueError(f"Escaped code fence at line {number}; this renders as prose")
            if match:
                fence, info = match.groups()
                language = info.strip().split()[0] if info.strip() else ""
                opening = number
                lines = []
        elif match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
            yield language, textwrap.dedent("\n".join(lines)) + "\n", opening
            fence = None
        else:
            lines.append(line)
    if fence:
        raise ValueError(f"Unclosed fence at line {opening}")


def parse_jsonc(code):
    """Accept comments/trailing commas without corrupting quoted URLs or text."""
    tokens = r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/'
    code = re.sub(tokens, lambda m: m[0] if m[0].startswith('"') else
                  re.sub(r"[^\n]", " ", m[0]), code)
    code = re.sub(r'("(?:\\.|[^"\\])*")|,\s*(?=[}\]])',
                  lambda m: m[1] or "", code)
    return json.loads(code)


def check_structured_snippet(language, code):
    """Syntax checks only: never execute article shell commands."""
    if language in ("bash", "sh"):
        env = dict(os.environ, BASH_ENV="", ENV="")
        command = ["bash", "--noprofile", "--norc", "-n"] if language == "bash" else ["sh", "-n"]
        result = subprocess.run(command, input=code, text=True, capture_output=True,
                                timeout=10, env=env)
        if result.returncode:
            raise ValueError(result.stderr.strip())
    elif language == "json":
        json.loads(code)
    elif language == "jsonc":
        parse_jsonc(code)
    elif language == "xml":
        ET.fromstring(code)
    else:
        return False
    return True


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.duplicate_ids = set()
        self.figure_labels = set()
        self.duplicate_figure_labels = set()
        self._figure_label_depth = 0
        self._figure_label_text = ""
        self._figure_ids = []
        self.figure_numbers = {}
        self.figure_references = []
        self._fragment_href = ""
        self._fragment_text = ""
        self.links = []
        self.images = []
        self.schemas = []
        self.meta = {}
        self.latest_links = []
        self.unrendered_math = []
        self._math_literal_depth = 0
        self.filter_data = None
        self.experiment_links = []
        self.experiment_targets = []
        self.experiment_shortcodes = {}
        self._pending_experiment = None
        self._in_experiments = False
        self.file_references = {}
        self.downloads = []
        self._in_guide = False
        self._download = None
        self._current_chapter = ""
        self.case_title = ""
        self._in_case = False
        self.exercises = []
        self.practical_goals = []
        self._heading = None
        self._chapter_ids = set()
        self._exercise = None
        self._exercise_part = None
        self._paragraph = None
        self.has_draft_notice = False
        self.topic_links = []
        self.recommendations = []
        self._card_description = False
        self.taxonomy_cards = []
        self.has_ungrouped_tags = False
        self._in_topic_nav = False
        self._schema_text = None
        self._filter_text = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "figure":
            self._figure_ids.append(attrs.get("id"))
        if tag == "aside" and "blog-reading-guide" in classes:
            self._in_guide = True
        if tag == "div" and self._in_guide and attrs.get("id") == "article-experiments":
            self._in_experiments = True
        if tag == "div" and "blog-experiment" in classes:
            self._pending_experiment = attrs.get("id", "")
            self.experiment_targets.append(self._pending_experiment)
        if tag == "section" and self._pending_experiment:
            # Shortcodes expose the component name as a class, a data
            # attribute, or both. Match it to the precise enclosing fragment.
            self.experiment_shortcodes[self._pending_experiment] = set(classes) | {
                key[5:] for key in attrs if key.startswith("data-")}
            self._pending_experiment = None
        if tag == "a" and (self._in_experiments or "experiment-index__open" in classes):
            self.experiment_links.append(attrs.get("href"))
        if tag == "div" and self._in_guide and "blog-file" in classes:
            self._download = dict(href="", name="", chapter="")
            self.downloads.append(self._download)
        if tag == "meta":
            key = attrs.get("property", attrs.get("name"))
            self.meta.setdefault(key, []).append(attrs.get("content", ""))
        if tag == "span":
            if self._figure_label_depth:
                self._figure_label_depth += 1
            elif "article-figure__number" in classes and not self._math_literal_depth:
                self._figure_label_depth = 1
                self._figure_label_text = ""
        if "tag-group--ungrouped" in classes:
            self.has_ungrouped_tags = True
        if tag == "a" and "taxonomy-card" in classes:
            self.taxonomy_cards.append(attrs.get("href", ""))
        if tag == "a" and "latest-card__link" in classes:
            self.latest_links.append(attrs.get("href", ""))
        if tag in ("pre", "code", "script", "style", "math"):
            self._math_literal_depth += 1
        if tag == "nav":
            self._in_topic_nav = "blog-topic-nav" in attrs.get("class", "").split()
        if tag == "a" and self._in_topic_nav:
            self.topic_links.append(attrs)
        if tag == "a" and "blog-related__card" in classes:
            self.recommendations.append(dict(href=attrs.get("href", ""), case=""))
        if tag == "span" and "blog-related__description" in classes and self.recommendations:
            self._card_description = True
        if tag == "script" and attrs.get("type") == "application/ld+json":
            self._schema_text = ""
        if tag == "script" and attrs.get("id") == "blog-filter-data":
            self._filter_text = ""
        if tag == "h2" and attrs.get("id") == "worked-case":
            self._in_case = True
        # Allow a review link to use either the original heading fragment
        # or a short, printable alias inside that same heading.
        if tag in ("h2", "h3", "h4", "h5", "h6"):
            self._heading = tag
            if attrs.get("data-hextra-search-id"):
                self._current_chapter = attrs.get("id", "")
        if self._heading and attrs.get("id") and self._exercise is None:
            self._chapter_ids.add(attrs["id"])
        if tag == "p":
            self._paragraph = ""
        if tag == "details" and "blog-question" in classes:
            self._exercise = dict(summary="", answer="", review="", linked=True, collapsed="open" not in attrs)
            self._exercise_part = "answer"
        if self._exercise is not None:
            if tag == "summary":
                self._exercise_part = "summary"
            elif tag == "a" and attrs.get("href", "").startswith("#"):
                self._exercise_part = "review"
                if unquote(attrs["href"][1:]) not in self._chapter_ids:
                    self._exercise["linked"] = False
        if "blog-draft-notice" in attrs.get("class", "").split():
            self.has_draft_notice = True
        if attrs.get("id"):
            if attrs["id"] in self.ids:
                self.duplicate_ids.add(attrs["id"])
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
            href = attrs["href"]
            if href.startswith("#"):
                self._fragment_href = href
                self._fragment_text = ""
            if self._download is not None:
                if "download" in attrs:
                    self._download.update(href=href, name=attrs["download"], anchor=attrs.get("id"))
                elif href.startswith("#"):
                    self._download["chapter"] = unquote(href[1:])
            elif not self._in_guide:
                url = urlsplit(href)
                if not (url.scheme or url.netloc or url.path.startswith("/")) and (
                        posixpath.splitext(url.path)[1].lower() in ARTICLE_FILE_TYPES):
                    self.file_references.setdefault(posixpath.normpath(unquote(url.path)), self._current_chapter)
        if tag in ("img", "script", "source") and attrs.get("src"):
            self.links.append(attrs["src"])
        if tag == "img":
            self.images.append(attrs)
        if tag in ("img", "source"):
            for candidate in attrs.get("srcset", "").split(","):
                if candidate.strip():
                    self.links.append(candidate.strip().split()[0])

    def handle_data(self, data):
        if self._card_description:
            self.recommendations[-1]["case"] += data
        if self._paragraph is not None:
            self._paragraph += data
        if self._exercise is not None:
            self._exercise[self._exercise_part] += data
        if self._in_case:
            self.case_title += data
        if self._figure_label_depth:
            self._figure_label_text += data
        if self._fragment_href:
            self._fragment_text += data
        # Goldmark attributes may consume a TeX line beginning with {} while
        # leaving the display delimiters as prose, without any KaTeX error.
        if not self._math_literal_depth and re.search(r"(?m)^\s*\$\$\s*$", data):
            self.unrendered_math.append(data.strip()[:160])
        if self._schema_text is not None:
            self._schema_text += data
        if self._filter_text is not None:
            self._filter_text += data

    def handle_endtag(self, tag):
        if tag == "figure" and self._figure_ids:
            self._figure_ids.pop()
        if tag == "a" and self._fragment_href:
            label = re.sub(r"\s+", "", self._fragment_text)
            if re.fullmatch(r"图[0-9]+", label):
                self.figure_references.append((self._fragment_href, label))
            self._fragment_href = ""
        if tag in ("span", "a"):
            self._card_description = False
        if tag == "aside":
            self._in_guide = False
        if tag in ("aside", "div"):
            self._download = None
            self._in_experiments = False
            self._pending_experiment = None
        if tag == self._heading:
            self._heading = None
        if tag == "p" and self._paragraph is not None:
            label = "动手验收"
            if self._paragraph.strip().startswith(label):
                self.practical_goals.append(self._paragraph.strip()[len(label):].strip())
            self._paragraph = None
        if self._exercise is not None:
            if tag == "details":
                self.exercises.append(self._exercise)
                self._exercise = None
            elif tag in ("a", "summary"):
                self._exercise_part = "answer"
        if tag == "h2" and self._in_case:
            self._in_case = False
            self.case_title = self.case_title.strip()
        if tag == "span" and self._figure_label_depth:
            self._figure_label_depth -= 1
            if not self._figure_label_depth:
                label = re.sub(r"\s+", "", self._figure_label_text)
                if label in self.figure_labels:
                    self.duplicate_figure_labels.add(label)
                if label:
                    self.figure_labels.add(label)
                    if self._figure_ids and self._figure_ids[-1]:
                        self.figure_numbers[self._figure_ids[-1]] = label
        if tag in ("pre", "code", "script", "style", "math"):
            self._math_literal_depth = max(0, self._math_literal_depth - 1)
        if tag == "nav":
            self._in_topic_nav = False
        if tag == "script" and self._schema_text is not None:
            try:
                self.schemas.append(json.loads(self._schema_text))
            except json.JSONDecodeError:
                self.schemas.append({"invalid_json": True})
            self._schema_text = None
        if tag == "script" and self._filter_text is not None:
            try:
                self.filter_data = unpack_filter_data(json.loads(self._filter_text))
            except ValueError:
                self.filter_data = "invalid filter index"
            self._filter_text = None


def unpack_filter_data(data):
    """Resolve Hugo tag indices while keeping each article's original order."""
    if not isinstance(data, dict) or not isinstance(data.get("articles"), list):
        raise ValueError("Missing article list")
    tags = data.get("tags")
    if not isinstance(tags, list) or any(
        not isinstance(tag, dict) or not isinstance(tag.get("name"), str) or not tag["name"]
        or not isinstance(tag.get("url"), str) or not tag["url"].startswith("/")
        or tag["url"].startswith("//") for tag in tags
    ) or len({tag["url"] for tag in tags}) != len(tags):
        raise ValueError("Invalid tag catalog")
    articles = []
    for row in data["articles"]:
        if not isinstance(row, dict) or not isinstance(row.get("tags"), list) or any(
            type(i) is not int or not 0 <= i < len(tags) for i in row["tags"]
        ):
            raise ValueError("Invalid tag reference")
        articles.append({**row, "tags": [tags[i] for i in row["tags"]]})
    return articles


def same_content(left, right):
    """Compare fresh bytes, including same-size updates within a filesystem tick."""
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            chunk = a.read(128 * 1024)
            if chunk != b.read(128 * 1024):
                return False
            if not chunk:
                return True


def article_file_errors(page, source_root, output_root, route):
    """Verify the guide against independent body links and the bytes served by Hugo."""
    errors = []
    refs = page.file_references
    if ("article-files" in page.ids) != bool(refs):
        errors.append("Incorrect article-files fragment")
    if Counter(d["href"] for d in page.downloads) != Counter(refs.keys()):
        errors.append("Download list differs from article links")
    for item in page.downloads:
        url = item["href"]
        if url not in refs:
            continue
        if (item["name"] != posixpath.basename(url) or item["chapter"] != refs[url]
                or item.get("anchor") != "article-file-" + item["name"]):
            errors.append(f"Incorrect download filename or chapter for {url}")
        src = (source_root / route / url).resolve()
        # Hugo lowercases the page URL, while the source bundle may retain
        # capitals (e.g. ExternalProject_Add). Preserve the filename itself.
        dest = (output_root / route.lower() / url).resolve()
        if not src.is_relative_to(source_root / "posts") or not dest.is_relative_to(output_root / "posts"):
            errors.append(f"Download outside article tree: {url}")
        elif not src.is_file() or not dest.is_file() or not same_content(src, dest):
            errors.append(f"Missing or changed download: {url}")
    return errors


def recommendation_errors(page, current, neighbors, related, published_cases):
    """Keep each distinct next read in topic order, then editorial order."""
    errors = []
    expected = list(dict.fromkeys(neighbors + related))
    actual = [row["href"] for row in page.recommendations]
    if current in actual or actual != expected:
        errors.append(f"Incorrect or duplicate recommendations: {actual}, expected {expected}")
    for card in page.recommendations:
        if not card["case"].strip() or card["case"].strip() != published_cases.get(card["href"]):
            errors.append(f"Missing or stale case for {card['href']}")
    return errors


def shared_search_errors(discovery):
    """Shared landing pages have the same title and chapters in both menus."""
    errors = []
    for route in ("/posts/", "/learning-paths/", "/experiments/", "/experiments/two-second-cart/",
                  "/experiments/two-second-cart/practice/"):
        first = None
        for language, pages in discovery.items():
            item = pages.get(route)
            if not isinstance(item, dict) or not item.get("title") or not item.get("data"):
                errors.append(f"Missing shared search page for {language}: {route}")
            elif first is None:
                first = item
            elif first != item:
                errors.append(f"Shared search page differs for {language}: {route}")
    return errors


def experiment_errors(groups, pages, hub, visible):
    """Match every guide to its source, exercise target, public index and filter."""
    errors = []
    listed = []
    per_post = {}
    ids = set()
    for group in groups:
        for item in group["items"]:
            key = item["id"]
            source = item["post"]
            if key in ids or not re.fullmatch("[a-z0-9-]+", key):
                errors.append(f"Duplicate or invalid experiment id: {key}")
            ids.add(key)
            if source not in pages:
                errors.append(f"Unknown experiment article: {source}")
                continue
            if source not in visible:
                continue
            route, page = pages[source]
            if not page:
                errors.append(f"Missing experiment article: {source}")
                continue
            standalone = item.get("standalone")
            if standalone:
                if not re.fullmatch(r"/labs/[a-z0-9-]+/", standalone) or standalone not in page.links:
                    errors.append(f"Invalid standalone experiment: {key}")
            elif item.get("shortcode") not in page.experiment_shortcodes.get("try-" + key, set()):
                errors.append(f"Missing experiment markup: {key}")
            href = standalone or "#try-" + key
            listed.append(standalone or route + href)
            per_post.setdefault(source, []).append(href)
    if hub is None or hub.experiment_links != listed:
        errors.append("Incorrect experiment index order, destination or draft visibility")
    targets = {}
    for source in visible:
        route, page = pages[source]
        if not page:
            continue
        expected = per_post.get(source, [])
        fragments = [href[1:] for href in expected if href.startswith("#")]
        if (page.experiment_links != expected or ("article-experiments" in page.ids) != bool(expected)
                or sorted(page.experiment_targets) != sorted(fragments)):
            errors.append(f"Incorrect experiment guide or targets: {route}")
        if len(expected) > 1:
            targets[route] = route + "#article-experiments"
        elif expected:
            targets[route] = route + expected[0] if fragments else expected[0]
    return errors, targets


def exercise_errors(page, checks):
    """Match rendered questions and the final practical task to the article inventory."""
    def compact(text):
        return re.sub(r"[\s`]+", "", text)

    if not page.exercises or len(page.exercises) + 1 != len(checks):
        return ["Exercise count differs from the inventory"]
    errors = []
    for index, item in enumerate(page.exercises, start=1):
        if compact(item["summary"]) != compact(f"{index}. {checks[index - 1]}"):
            errors.append(f"Unexpected question {index}")
        if not item["collapsed"] or not item["answer"].strip():
            errors.append(f"Missing or initially exposed answer {index}")
        if not item["linked"] or not item["review"].strip():
            errors.append(f"Missing chapter review link {index}")
    if list(map(compact, page.practical_goals)) != [compact(checks[-1])]:
        errors.append("Missing, duplicated or altered practical task")
    return errors


def topic_stage_ids(topic):
    """Map each source path to its group before dropping unpublished entries."""
    starts = {}
    anchors = set()
    for stage in topic.get("stages", []):
        key, first = stage.get("id", ""), stage.get("first")
        anchor = f"{topic['id']}-{key}"
        if (not re.fullmatch("[a-z0-9-]+", key) or anchor in anchors or
                not stage.get("title", "").strip() or not stage.get("goal", "").strip()):
            raise ValueError(f"Invalid or duplicated stage: {anchor}")
        if first not in topic["posts"] or first in starts:
            raise ValueError(f"Invalid stage start: {anchor} -> {first}")
        starts[first] = anchor
        anchors.add(anchor)
    if not starts or list(starts) != [path for path in topic["posts"] if path in starts] or (
            topic["posts"][0] not in starts):
        raise ValueError(f"Stages must follow the article order from the start of {topic['id']}")
    result = {}
    for path in topic["posts"]:
        if path in starts:
            current = starts[path]
        result[path] = current
    return result


def check_html_pages(public, html, *, strict_math=None):
    """Check shared HTML invariants on every page, including homes and labs."""
    errors = []
    math_warnings = []
    checked = 0
    for path, page in html.items():
        relative = path.relative_to(public).as_posix()
        if page.duplicate_ids:
            errors.append(f"Duplicate HTML ids: {relative}: {sorted(page.duplicate_ids)}")
        if page.duplicate_figure_labels:
            errors.append(f"Duplicate figure labels: {relative}: {sorted(page.duplicate_figure_labels)}")
        # A stable fragment may be named "figure-1" even after an earlier
        # illustration has been inserted. Compare the visible caption instead.
        for href, stated in page.figure_references:
            actual = page.figure_numbers.get(unquote(href[1:]))
            if actual and stated != actual:
                errors.append(f"Figure number mismatch: {relative}: {stated} -> {href} ({actual})")
        if page.unrendered_math:
            warning = f"Unrendered display math: {relative}: {page.unrendered_math}"
            math_warnings.append(warning)
            if strict_math is not None and (not strict_math or relative in strict_math):
                errors.append(warning)
        base = "https://chase6305.github.io/" + relative
        for destination in page.links:
            url = urlsplit(urljoin(base, destination))
            if url.scheme not in ("http", "https") or url.netloc != "chase6305.github.io":
                continue
            target = public / unquote(url.path).lstrip("/")
            if target.is_dir():
                target = target / "index.html"
            checked += 1
            if not target.exists():
                errors.append(f"Missing local target: {relative} -> {destination}")
            elif url.fragment and target in html and unquote(url.fragment) not in html[target].ids:
                errors.append(f"Missing anchor: {relative} -> {destination}")
        for image in page.images:
            if "alt" not in image:
                errors.append(f"Missing image alt: {relative} -> {image.get('src')}")
    return {"html_pages_checked": len(html), "local_references_checked": checked,
            "errors": errors, "unrendered_math_warnings": math_warnings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=ROOT / "public")
    parser.add_argument("--strict-math", nargs="*", metavar="PAGE",
                        help="Fail on unrendered display math in selected output paths "
                             "(all pages if no paths follow); otherwise report warnings")
    parser.add_argument("--python-snippets", action="store_true")
    parser.add_argument("--structured-snippets", action="store_true",
                        help="Parse Bash/sh, JSON/JSONC and XML; do not execute commands")
    parser.add_argument("--include-drafts", action="store_true")
    args = parser.parse_args()
    review = json.loads((ROOT / "docs/blog-editorial-review.json").read_text())
    errors = []
    math_warnings = []
    snippets = []
    for artifact in (ROOT / "content/posts").rglob("*.pyc"):
        errors.append(f"Python bytecode must not be published as a blog resource: {artifact}")
    actual = set((ROOT / "content/posts").rglob("*.md"))
    actual = {path for path in actual if path.name != "_index.md"}
    expected = {ROOT / post["path"] for post in review["posts"]}
    records = {ROOT / post["path"]: post for post in review["posts"]}
    second = json.loads((ROOT / "docs/blog-second-pass.json").read_text())
    self_checks = {ROOT / p["path"]: p["acceptance_checks"] for p in second["posts"]}
    # Preserve historical round-two records; newly added posts carry their own checks.
    for path, record in records.items():
        if "acceptance_checks" in record:
            if path in self_checks:
                errors.append(f"Duplicate acceptance source: {path}")
            self_checks[path] = record["acceptance_checks"]
    if set(self_checks) != expected:
        errors.append("Acceptance-check coverage differs from the article inventory")
    if any(not checks or not all(isinstance(check, str) and check.strip() for check in checks)
           for checks in self_checks.values()):
        errors.append("Every article must have nonempty acceptance checks")
    if actual != expected:
        errors.append(f"Review coverage differs: {actual ^ expected}")
    topics = json.loads((ROOT / "data/blog_topics.json").read_text())
    topic_posts = [ROOT / "content" / path for topic in topics for path in topic["posts"]]
    if set(topic_posts) != actual or len(topic_posts) != len(actual):
        errors.append("Learning paths must cover every article exactly once")
    topic_ids = [topic["id"] for topic in topics]
    if len(set(topic_ids)) != len(topic_ids) or any(not re.fullmatch(r"[a-z0-9-]+", value) for value in topic_ids):
        errors.append("Invalid or duplicated learning-path anchor")
    block_count = 0
    syntax_counts = Counter()
    for path in sorted(actual):
        text = path.read_text(encoding="utf-8")
        if text.count("## 阅读自测与验收") != 1 or any(
            check not in text for check in self_checks.get(path, [])
        ):
            errors.append(f"Missing or duplicated acceptance section: {path}")
        if not re.match(r"^---\n[\s\S]*?\n---\n", text):
            errors.append(f"Missing YAML front matter: {path}")
        else:
            front = text.split("---", 2)[1]
            record = records.get(path)
            if record:
                for key, expected_value in [
                    ("summary", record["summary"]),
                    ("description", record["summary"]),
                    ("reading_prerequisites", record["prerequisites"]),
                    ("reading_focus", record["focus"]),
                    ("contentLanguage", "zh-CN"),
                ]:
                    field = re.search(rf"^{key}: (.+)$", front, re.MULTILINE)
                    try:
                        actual_value = json.loads(field[1]) if field else None
                    except json.JSONDecodeError:
                        actual_value = None
                    if actual_value != expected_value:
                        errors.append(f"Editorial metadata mismatch: {path}: {key}")
                draft = bool(re.search(r"^draft: true$", front, re.MULTILINE))
                if draft != record["draft"]:
                    errors.append(f"Draft state changed: {path}")
                route = path.relative_to(ROOT / "content").as_posix()
                route = re.sub(r"/index\.md$|\.md$", "", route).lower()
                built = (args.public / route / "index.html").exists()
                if draft and not args.include_drafts and any(p.is_file() for p in (args.public / route).rglob("*")):
                    errors.append(f"Unexpected files for unpublished article: {route}")
                if built != (not draft or args.include_drafts):
                    errors.append(f"Unexpected published/draft output: {route}")
        try:
            for language, code, line in code_blocks(text):
                block_count += 1
                if not language:
                    errors.append(f"Unlabelled code fence: {path.relative_to(ROOT)}:{line}")
                if args.python_snippets and language in ("python", "py"):
                    try:
                        ast.parse(code)
                        syntax_counts["python"] += 1
                    except SyntaxError as error:
                        snippets.append(f"{path.relative_to(ROOT)}:{line}: {error.msg} (block line {error.lineno})")
                if args.structured_snippets:
                    try:
                        if check_structured_snippet(language, code):
                            syntax_counts[language] += 1
                    except (ValueError, ET.ParseError, OSError, subprocess.TimeoutExpired) as error:
                        errors.append(f"Invalid {language} snippet: {path.relative_to(ROOT)}:{line}: {error}")
        except ValueError as error:
            errors.append(f"{path}: {error}")
    images = json.loads((ROOT / "docs/blog-image-prompts.json").read_text())["images"]
    images += json.loads((ROOT / "docs/multimodal-model-blogs.json").read_text())["images"]
    for image in images:
        path = ROOT / image["path"]
        post = path.parent.parent / "index.md"
        if not path.is_file() or not post.is_file() or f"assets/{path.name}" not in post.read_text():
            errors.append(f"Generated image missing or unused: {path}")
    public = args.public.resolve()
    html = {path: Page(path.read_text(encoding="utf-8")) for path in public.rglob("*.html")}
    if not html:
        errors.append("No Hugo output; run hugo --minify first")
    for requested in args.strict_math or []:
        if public / requested not in html:
            errors.append(f"Unknown strict-math output path: {requested}")
    learning = html.get(public / "learning-paths/index.html")
    if learning is None:
        errors.append("Missing learning-path index")
    index_page = html.get(public / "posts/index.html")
    if index_page is None or index_page.filter_data is None:
        errors.append("Missing full-article filter inventory")
    def article_route(path):
        value = path.relative_to(ROOT / "content").as_posix()
        return "/" + re.sub(r"/index\.md$|\.md$", "", value).lower() + "/"
    shared_articles = {article_route(path) for path, record in records.items()
                       if not record["draft"] or args.include_drafts}
    cases = {}
    ids_by_path = {article_route(path): record["id"] for path, record in records.items()}
    for route in shared_articles:
        target = html.get(public / route.lstrip("/") / "index.html")
        if target is not None:
            cases[route] = target.case_title
    experiment_pages = {
        path.relative_to(ROOT / "content").as_posix():
            (article_route(path), html.get(public / article_route(path).lstrip("/") / "index.html"))
        for path in records
    }
    hub = html.get(public / "experiments/index.html")
    groups = json.loads((ROOT / "data/blog_experiments.json").read_text())
    issues, experiments = experiment_errors(
        groups, experiment_pages, hub,
        {path for path, (route, _) in experiment_pages.items() if route in shared_articles})
    errors.extend(issues)
    lab_questions = {}
    for group in groups:
        for item in group["items"]:
            if item["post"] in experiment_pages:
                route, _ = experiment_pages[item["post"]]
                lab_questions.setdefault(route, []).append({
                    "label": item["label"], "question": item["question"],
                    "jump": item.get("standalone") or "#try-" + item["id"],
                })
    latest_links = None
    for relative in ("index.html", "zh-cn/index.html"):
        home = html.get(public / relative)
        if home is None or len(home.latest_links) != 3 or not set(home.latest_links) <= shared_articles:
            errors.append(f"Missing latest articles or draft leak on home page: {relative}")
        elif latest_links is not None and home.latest_links != latest_links:
            errors.append("Language home pages must link to the same latest canonical articles")
        else:
            latest_links = home.latest_links
    discovery = {}
    for language in ("en", "zh-cn"):
        files = list(public.glob(f"{language}.search-data*.json"))
        if len(files) != 1:
            errors.append(f"Expected one fresh search index for {language}, found {len(files)}")
            continue
        index = json.loads(files[0].read_text())
        indexed_articles = {route for route in index if route.startswith("/posts/") and route != "/posts/"}
        if indexed_articles != shared_articles:
            errors.append(f"Search inventory mismatch or draft leak for {language}")
        discovery[language] = {key: item for key, item in index.items() if key not in indexed_articles}
    errors.extend(shared_search_errors(discovery))
    published_stages = set()
    for topic in topics:
        try:
            stages = {ROOT / "content" / p: anchor for p, anchor in topic_stage_ids(topic).items()}
        except ValueError as error:
            errors.append(str(error))
            continue
        paths = [ROOT / "content" / path for path in topic["posts"]]
        visible = [path for path in paths if args.include_drafts or not records[path]["draft"]]
        stage_ids = {stages[path] for path in visible}
        published_stages.update(stage_ids)
        if learning is not None:
            if topic["id"] not in learning.ids:
                errors.append(f"Missing topic anchor: {topic['id']}")
            if learning.ids.intersection(stages.values()) != stage_ids:
                errors.append(f"Missing or empty stages in {topic['id']}")
            for path in paths:
                count = learning.links.count(article_route(path))
                if count != (1 if path in visible else 0):
                    errors.append(f"Incorrect topic listing or draft leak: {path}")
        for index, path in enumerate(visible):
            page = html.get(public / article_route(path).lstrip("/") / "index.html")
            if page is None:
                continue
            if "/learning-paths/#" + stages[path] not in page.links:
                errors.append(f"Missing link to learning group: {path}")
            expected_links = [("", "/learning-paths/#" + topic["id"])]
            if index > 0:
                expected_links.append(("prev", article_route(visible[index-1])))
            if index + 1 < len(visible):
                expected_links.append(("next", article_route(visible[index+1])))
            actual_links = [(a.get("rel", ""), a.get("href")) for a in page.topic_links]
            if actual_links != expected_links:
                errors.append(f"Incorrect topic neighbors: {path}: {actual_links}")
            record = records[path]
            related = [url.rstrip("/").lower() + "/" for url in record["related_posts"]]
            if [ids_by_path.get(url) for url in related] != record["related"]:
                errors.append(f"Editorial article IDs and related URLs disagree: {path}")
            neighbors = [target for rel, target in expected_links if rel]
            errors.extend(f"{path}: {issue}" for issue in recommendation_errors(
                page, article_route(path), neighbors, related, cases))
    schema_count = 0
    sharing_image_count = 0
    exercise_count = 0
    download_count = 0
    for path, record in records.items():
        if record["draft"] and not args.include_drafts:
            continue
        route = path.relative_to(ROOT / "content").as_posix()
        source_route = re.sub(r"/index\.md$|\.md$", "", route)
        route = source_route.lower()
        page = html.get(public / route / "index.html")
        if page is None:
            continue  # Missing output is already reported above.
        if page.has_draft_notice != record["draft"]:
            errors.append(f"Incorrect draft preview notice: {route}")
        errors.extend(f"{problem}: {route}" for problem in exercise_errors(page, self_checks.get(path, [])))
        exercise_count += len(page.exercises)
        errors.extend(f"{problem}: {route}" for problem in
                      article_file_errors(page, ROOT / "content", public, source_route))
        download_count += len(page.downloads)
        schemas = [s for s in page.schemas if isinstance(s, dict)
                   and s.get("@type") == "BlogPosting"]
        if (len(schemas) != 1 or schemas[0].get("inLanguage") != "zh-CN"
                or not schemas[0].get("author")
                or not schemas[0].get("datePublished")
                or not schemas[0].get("dateModified")):
            errors.append(f"Missing or invalid BlogPosting metadata: {route}")
        else:
            schema_count += 1
            covers = page.meta.get("og:image", [])
            if len(covers) == 1:
                cover = covers[0]
                image = next((item for item in page.images if
                              urlsplit(item.get("src", "")).path == urlsplit(cover).path), None)
                if image and all(image.get(key) for key in ("width", "height")):
                    schema_image = schemas[0].get("image", {})
                    expected_meta = {"og:image:width": image["width"],
                                     "og:image:height": image["height"],
                                     "og:image:alt": image.get("alt", ""),
                                     "twitter:image:alt": image.get("alt", ""),
                                     "twitter:image": cover}
                    if any(page.meta.get(key) != [value] for key, value in expected_meta.items()):
                        errors.append(f"Inconsistent sharing image metadata: {route}")
                    if (schema_image.get("url") != cover
                            or not image_dimension_matches(schema_image.get("width"), image["width"])
                            or not image_dimension_matches(schema_image.get("height"), image["height"])
                            or schema_image.get("caption") != image.get("alt")):
                        errors.append(f"Inconsistent BlogPosting image: {route}")
                    sharing_image_count += 1
    collection_pages = 0
    filter_indexes = 0
    tag_count = 0
    tag_index = html.get(public / "tags/index.html")
    post_index = html.get(public / "posts/index.html")
    if tag_index and post_index and isinstance(post_index.filter_data, list):
        expected_tags = {tag["url"] for row in post_index.filter_data
                         for tag in row.get("tags", [])}
        actual_tags = Counter(tag_index.taxonomy_cards)
        tag_count = len(actual_tags)
        if set(actual_tags) != expected_tags or any(n != 1 for n in actual_tags.values()):
            errors.append("Tag index must list every active tag exactly once")
        if tag_index.has_ungrouped_tags:
            errors.append("Assign new tags to a field in data/tag_groups.yaml")
    for path, page in html.items():
        if not (any(path.is_relative_to(public / section) for section in
                    ("posts", "tags", "categories", "series", "archives")) or
                path == public / "learning-paths/index.html"):
            continue
        collection_pages += 1
        relative = path.relative_to(public).as_posix()
        if page.filter_data is not None:
            filter_indexes += 1
            data = page.filter_data
            visible = {article_route(p): record for p, record in records.items()
                       if args.include_drafts or not record["draft"]}
            if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
                errors.append(f"Invalid filter data: {relative}")
            elif len(data) != len(visible) or {row.get("url") for row in data} != set(visible):
                errors.append(f"Filter coverage or draft leak: {relative}")
            else:
                for row in data:
                    if row.get("draft") != visible[row["url"]]["draft"]:
                        errors.append(f"Incorrect filter draft flag: {relative}: {row['url']}")
                    if row.get("lab") != experiments.get(row["url"], ""):
                        errors.append(f"Incorrect experiment filter: {relative}: {row['url']}")
                    expected_labs = lab_questions.get(row["url"], [])
                    if row.get("labs", []) != expected_labs:
                        errors.append(f"Incorrect experiment questions: {relative}: {row['url']}")
                    for lab in expected_labs:
                        jump = lab["jump"]
                        page.links.append(row["url"] + jump if jump.startswith("#") else jump)
                    article = html.get(public / row["url"].lstrip("/") / "index.html")
                    if article and row.get("caseTitle") != article.case_title:
                        errors.append(f"Incorrect filter case: {relative}: {row['url']}")
                    if article:
                        filenames = [d["name"] for d in article.downloads]
                        if row.get("files") != filenames:
                            errors.append(f"Incorrect download filter: {relative}: {row['url']}")
                        for name in filenames:
                            page.links.append(row["url"] + "#article-file-" + name)
                        if article.file_references:
                            page.links.append(row["url"] + "#article-files")
                    if row.get("caseTitle"):
                        page.links.append(row["url"] + "#worked-case")
                    page.links.append(row["url"])
                    page.links.extend(tag["url"] for tag in row.get("tags", []))
    page_checks = check_html_pages(public, html, strict_math=args.strict_math)
    errors.extend(page_checks["errors"])
    math_warnings.extend(page_checks["unrendered_math_warnings"])
    print(json.dumps({"reviewed_posts": len(expected), "learning_paths": len(topics), "learning_groups": len(published_stages),
                      "acceptance_checks": sum(map(len, self_checks.values())),
                      "rendered_questions": exercise_count,
                      "rendered_downloads": download_count,
                      "interactive_experiments": len(hub.experiment_links) if hub else 0,
                      "blog_posting_schemas": schema_count, "sharing_images": sharing_image_count,
                      "shared_search_indexes": len(discovery),
                      "classified_tags": tag_count, "code_blocks": block_count,
                      "syntax_checked_by_language": dict(sorted(syntax_counts.items())),
                      "html_pages": len(html), "html_pages_checked": page_checks["html_pages_checked"],
                      "local_references_checked": page_checks["local_references_checked"],
                      "collection_pages_checked": collection_pages, "filter_indexes_checked": filter_indexes,
                      "errors": sorted(set(errors)), "python_fragment_warnings": snippets,
                      "unrendered_math_warnings": math_warnings},
                     ensure_ascii=False, indent=2))
    return bool(errors or snippets)


if __name__ == "__main__":
    raise SystemExit(main())
