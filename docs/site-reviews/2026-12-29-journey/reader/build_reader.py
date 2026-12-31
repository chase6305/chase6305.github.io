"""Bundle three Hugo posts and their exercises into a new directory. No HTTP requests."""
import base64
import json
import mimetypes
import re
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from zipfile import ZipFile

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DOMAIN = "https://chase6305.github.io"
LOCAL = {"chase6305.github.io", "127.0.0.1", "localhost", "::1"}
SIM = "/posts/robotics/dynamics/differentiable-simulation/"
APG = "/posts/robotics/dynamics/analytic-policy-gradient/"
RL = "/posts/rl/"
PRIMER = "/experiments/two-second-cart/"
SHEET = PRIMER + "practice/"
FILES = {
    SIM: "differentiable-simulation",
    APG: "analytic-policy-gradient",
    RL: "reinforcement-learning",
    PRIMER: "first-steps",
    SHEET: "worksheet",
}
LABELS = {SIM: "可微仿真", APG: "解析策略梯度", RL: "强化学习", PRIMER: "两秒小车", SHEET: "六道练习"}
CLIENT_SCRIPTS = ("core/blog-reading.js", "core/toc-scroll.js", "core/code-copy.js", "image-viewer.js")
LAB_SCRIPT = re.compile(r"/(?:cart-lab|gradient-lab|lab-share|policy-baseline)\.")


def required(node, selector):
    element = node.select_one(selector)
    if element is None:
        raise ValueError(f"Missing {selector}")
    return element


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one instance of {old!r}")
    return text.replace(old, new)


def embed(path):
    types = {".py": "text/x-python", ".woff2": "font/woff2", ".webp": "image/webp"}
    mime = types.get(path.suffix) or mimetypes.guess_type(path.name)[0]
    if not mime:
        raise ValueError(f"No media type for {path}")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def lab_index():
    """Use the site's own lab questions and the worksheet's existing targets."""
    sheets = json.loads((ROOT / "data/cart_practice.json").read_text(encoding="utf-8"))
    groups = json.loads((ROOT / "data/blog_experiments.json").read_text(encoding="utf-8"))
    exercises = {(task["post"] + "/", task["lab"]): (i, task["id"])
                 for i, task in enumerate(sheets, 1)}
    chapters = []
    for home in (SIM, APG, RL):
        rows = []
        for group in groups:
            for item in group["items"]:
                if "/" + item["post"] != home + "index.md":
                    continue
                key = item["id"]
                url = f"{FILES[home]}.html#try-{key}"
                note = ""
                if (home, key) in exercises:
                    number, mark = exercises.pop((home, key))
                    note = f'<a class="task" href="worksheet.html#{escape(mark)}">第 {number} 题</a>'
                rows.append(f'<li><a class="jump" href="{escape(url)}">{escape(item["question"])}</a>{note}</li>')
        chapters.append(f'<section><h3>{LABELS[home]}</h3><ol>{"".join(rows)}</ol></section>')
    if exercises:
        raise ValueError(f"Unmatched worksheet questions: {exercises}")
    return "\n".join(chapters)


class Course:
    def __init__(self, public, output):
        self.public = public.resolve()
        self.output = output

    def path(self, uri, base=DOMAIN + "/"):
        url = urlsplit(urljoin(base, uri))
        path = (self.public / unquote(url.path.lstrip("/"))).resolve()
        if url.hostname not in LOCAL or not path.is_relative_to(self.public):
            raise ValueError(f"Expected a resource in the Hugo build: {uri}")
        return path

    def page(self, route):
        path = self.path(route + "index.html")
        return BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")

    def css(self, uri):
        def inline(match):
            value = match[1].strip().strip("\"'")
            if value.startswith(("data:", "#")):
                return match[0]
            path = self.path(value, urljoin(DOMAIN + "/", uri))
            return f'url("{embed(path)}")'

        return re.sub(r"url\(([^)]+)\)", inline, self.path(uri).read_text(encoding="utf-8"))

    def link(self, anchor, home):
        raw = anchor["href"]
        if not raw or raw.startswith(("#", "data:", "?lab=")):
            return
        url = urlsplit(urljoin(DOMAIN + home, raw))
        if url.hostname not in LOCAL:
            if url.scheme not in ("https", "http", "mailto"):
                raise ValueError(f"Unexpected URL: {raw}")
            return
        route = url.path.rstrip("/") + "/"
        path = self.path(raw, DOMAIN + home)
        if route in FILES:
            same = route == home and (url.query or url.fragment)
            filename = "" if same else FILES[route] + ".html"
            anchor["href"] = urlunsplit(("", "", filename, url.query, url.fragment))
            anchor.attrs.pop("target", None)
        elif path.is_file() and path.suffix in {".py", ".csv", ".zip", ".json", ".webp", ".png", ".jpg"}:
            anchor["href"] = embed(path)
            anchor["download"] = path.name
            for key in ("rel", "target"):
                anchor.attrs.pop(key, None)
        else:
            anchor["href"] = urlunsplit(("https", "chase6305.github.io", url.path, url.query, url.fragment))
            anchor["title"] = "联网打开站内延伸阅读"

    def write(self, slug, html):
        if re.search(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?=[:/])", html):
            raise ValueError(f"Preview address in {slug}")
        (self.output / (slug + ".html")).write_text(html, encoding="utf-8")

    def article(self, home):
        page = self.page(home)
        title = required(page, "h1")
        if home == RL and title.string and "，" in title.string:
            before, after = title.string.split("，", 1)
            title.string = before + "，"
            group = page.new_tag("span", attrs={"class": "reader-phrase"})
            group.string = after
            title.append(group)
        body = required(page, "article .content")
        meta = required(page, ".blog-post-meta")
        dialog = required(page, "dialog#blog-chapters")
        menu = required(page, "a.blog-chapters-link")
        styles = [self.css(el["href"]) for el in page.select("link[rel=stylesheet]")]
        styles.append((HERE / "reading.css").read_text(encoding="utf-8"))
        scripts = [self.path(el["src"]).read_text(encoding="utf-8")
                   for el in page.select("script[src]") if LAB_SCRIPT.search(el["src"])]
        scripts += [(ROOT / "assets/js" / name).read_text(encoding="utf-8") for name in CLIENT_SCRIPTS]
        scripts.append((HERE / "theme.js").read_text(encoding="utf-8"))
        for el in body.select("link,script,.blog-related,.blog-topic-nav"):
            el.decompose()
        for el in body.select(".subheading-anchor"):
            el["aria-label"] = "本节链接"
        for image in body.select("img"):
            path = self.path(image.get("data-zoom-src", image["src"]), DOMAIN + home)
            image["src"] = embed(path)
            for key in ("srcset", "sizes", "loading", "data-zoom-src", "data-zoom-still"):
                image.attrs.pop(key, None)
            anchor = image.find_parent("a")
            if anchor and "post-image-link" in anchor.get("class", []):
                anchor["href"] = image["src"]
                anchor["download"] = path.name
                anchor["aria-label"] = "下载原图，" + image["alt"]
                anchor.attrs.pop("target", None)
        if body.select_one("source[srcset]"):
            raise ValueError(f"Review responsive image sources in {home}")
        for anchor in body.select("a[href]"):
            self.link(anchor, home)
        # Further reading outside this edition keeps the same arrow as the
        # site's external sources. A local exercise stays open in its own tab.
        arrow = required(body, 'a[href^="https://"] > svg[aria-hidden="true"]')
        notice = page.new_tag("span", id="reader-online")
        notice.string = "带右上箭头的链接需要联网，会在新标签页打开。"
        required(body, ".blog-reading-guide__meta").append(notice)
        for anchor in body.select('a[href^="https://"],a[href^="http://"]'):
            anchor["target"] = "_blank"
            anchor["rel"] = sorted(set(anchor.get("rel", [])) | {"noopener", "noreferrer"})
            anchor["aria-describedby"] = " ".join(filter(None, (anchor.get("aria-describedby"), notice["id"])))
            if not anchor.find("svg"):
                anchor.append(deepcopy(arrow))
        for button in body.select("[data-copy-settings]"):
            button["hidden"] = ""
        for anchor in body.select("[data-replay]"):
            anchor["title"] = "在本机新标签页中查看这组设置"
        nav = "".join(f'<a href="{slug}.html">{LABELS[route]}</a>'
                      for route, slug in FILES.items() if route != home)
        style = "\n".join(dict.fromkeys(styles))
        code = "\n".join("<script>" + js.replace("</script", "<\\/script") + "</script>"
                         for js in dict.fromkeys(scripts))
        slug = FILES[home]
        self.write(slug, f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>{escape(title.get_text(strip=True))}</title><style>{style}</style></head>
<body>
<header class="hextra-nav-container offline-head"><nav aria-label="阅读工具">
<a href="index.html">导读</a>{menu}<a href="{slug}.pdf">PDF</a>
<button type="button" id="paper-color" hidden>亮色</button>
</nav></header>{dialog}
<article><main id="content" tabindex="-1" lang="zh-CN">{title}{meta}{body}
<nav class="offline-nav" aria-label="继续阅读"><a href="index.html">导读</a>{nav}<a href="#content">返回开头</a></nav>
</main></article>{code}</body></html>
""")
        return len(body.select("div.blog-experiment"))

    def worksheet(self):
        page = self.page(SHEET)
        questions = required(page, ".cart-sheet")
        for i, block in enumerate(questions.select("section"), 1):
            block["id"] = f"q{i}"
        for anchor in questions.select("a[href]"):
            if anchor["href"].endswith("/experiments/"):
                anchor["href"] = "index.html#route"
                anchor.string = "按问题选择"
            else:
                self.link(anchor, SHEET)
        style = (HERE / "guide.css").read_text(encoding="utf-8")
        source = required(page, 'link[href*="/cart-practice."]')
        style += "\n" + self.css(source["href"])
        self.write("worksheet", f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>六道练习 · 小车实验室</title><style>{style}</style></head>
<body><article><main class="sheet" id="content">
<div class="strip"><strong>小车实验室</strong>
<nav aria-label="练习导航"><a href="index.html">回到导读</a><a href="worksheet.pdf">打印用 PDF</a></nav></div>
<h1>六道练习</h1><div class="content">{questions}</div>
<footer><nav><a href="index.html">回到导读</a><a href="comparison.html">投球对照</a></nav></footer>
</main></article></body></html>
""")

    def exercises(self):
        archive = self.path(SIM + "gradient-lab.zip").read_bytes()
        if archive != self.path(APG + "gradient-lab.zip").read_bytes():
            raise ValueError("The two cart exercises must match")
        target = self.output / "gradient-lab.zip"
        target.write_bytes(archive)
        (self.output / "fork-examples.zip").write_bytes(self.path(RL + "fork-examples.zip").read_bytes())
        with ZipFile(target) as bundle:
            for name in ("first-steps", "comparison"):
                html = bundle.read(f"gradient-lab/{name}.html").decode()
                if name == "first-steps":
                    html = replace_once(html, '<main class="cart-primer">',
                        '<main class="cart-primer" data-speed-url="differentiable-simulation.html#try-cart-speed" '
                        'data-gain-url="analytic-policy-gradient.html#try-cart-gain">')
                    href, label = "differentiable-simulation.html#cue-shot", "试着算一杆台球"
                else:
                    href, label = "analytic-policy-gradient.html#fixed-noise", "分开算两次动作的影响"
                    # Only the full reader includes an adjacent APG article.
                    # Keep the extracted exercise independent of that file.
                    html = replace_once(html, "</section>", """
<div class="reader-home"><a id="shot-resume" href="analytic-policy-gradient.html#try-cart-vote">到正文比较两球的平均方向</a></div>
</section>""")
                    html = replace_once(html, "</body>", """<script>
(() => {
  const link = document.getElementById('shot-resume');
  const target = new URL(link.href);
  const input = document.getElementById('move');
  function sync() {
    if (input.closest('[hidden]')) return;
    target.searchParams.set('lab', 'cart-vote');
    target.searchParams.set('action', input.value);
    link.href = target.href;
    link.textContent = '带着落点 ' + document.getElementById('action').textContent + ' 到正文比较两球';
  }
  // Bubble after the lesson has updated its pointer, score and averages.
  const controls = input.closest('.controls');
  controls.addEventListener('input', sync);
  controls.addEventListener('click', sync);
  window.addEventListener('pageshow', sync);
  sync();
})();
</script></body>""")
                nav = (f'<nav aria-label="离线阅读" class="reader-home"><a href="index.html">回到导读</a>'
                       f'<a href="{name}.pdf">PDF</a><a href="{href}">{label}</a></nav>')
                html = replace_once(html, "</head>", """<style>
.reader-home{display:flex;gap:.35em 1em;max-width:48rem;margin:.3em auto;flex-wrap:wrap;align-items:center;padding:.3em .9em}
.reader-home a{display:inline-flex;align-items:center;min-height:44px;color:inherit;text-decoration:underline;text-underline-offset:.2em}
.reader-home a:focus-visible{outline:3px solid currentColor;outline-offset:3px}
@media print{.reader-home{display:none!important}}
</style></head>""")
                self.write(name, re.sub(r"(<body[^>]*>)", lambda m, links=nav: m[1] + links, html, count=1))

    def build(self):
        total = sum(self.article(home) for home in (SIM, APG, RL))
        if total != 19:
            raise ValueError("Update the reader notes after changing the experiments")
        self.worksheet()
        self.exercises()
        html = (HERE / "guide.html").read_text(encoding="utf-8")
        css = (HERE / "guide.css").read_text(encoding="utf-8")
        html = replace_once(html, "<!-- experiment-index -->", lab_index())
        html = replace_once(html, '<link rel="stylesheet" href="guide.css">', f"<style>{css}</style>")
        self.write("index", replace_once(html, "cart-speed.webp", embed(self.path(SIM + "assets/cart-speed.webp"))))
        (self.output / "README.txt").write_bytes((HERE / "about.txt").read_bytes())
        (self.output / "NOTICE.txt").write_text(licenses(), encoding="utf-8")


def licenses():
    def checked(path, expected):
        text = (ROOT / path).read_bytes()
        if sha256(text).hexdigest() != expected:
            raise ValueError(f"Changed license: {path}")
        return text.decode().strip()

    notices = [("离线读本由 https://chase6305.github.io/ 的文章生成。插图、样式、脚本和公式字体均内嵌在 HTML 中。"
                "页面沿用站点的主题定制和实验程序，调整了目录、原图下载、配色切换和打印分页。")]
    for label, filename in [("Hextra", "theme-overrides"), ("Hugo", "render-overrides")]:
        manifest = json.loads((ROOT / "docs" / (filename + ".json")).read_text(encoding="utf-8"))
        text = checked(manifest["published_license"], manifest["license_sha256"])
        version = manifest.get("source_commit") or manifest["source_version"]
        notices.append(f"{label} {version}\n{manifest['source_repository']}\n\n{text}")
    vendor = json.loads((ROOT / "docs/vendor-assets.json").read_text(encoding="utf-8"))
    katex = next(row for row in vendor if row["package"] == "katex")
    entry = next(row for row in katex["files"] if row["path"].endswith("/LICENSE"))
    text = checked(entry["path"], entry["sha256"])
    notices.append(f"KaTeX {katex['version']}\n{katex['source']}\n\n{text}")
    return "\n\n".join(notices) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, help="fresh minified root-site build")
    parser.add_argument("output", type=Path, help="new directory for the portable reader")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output directory")
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "reader"
        stage.mkdir()
        Course(args.public, stage).build()
        stage.rename(args.output)
    print("Wrote seven HTML pages, two exercise archives and two text files.")


if __name__ == "__main__":
    main()
