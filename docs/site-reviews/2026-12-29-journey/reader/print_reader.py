"""Print a local reader with Chromium and check its PDF text and links with Poppler."""
import re
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import chapters
from guide_pages import annotate, check_experiments, check_references
from playwright.sync_api import sync_playwright
from shot_scale import check_scale

HERE = Path(__file__).resolve().parent
TITLES = {
    "first-steps": "两秒小车",
    "differentiable-simulation": "可微仿真",
    "analytic-policy-gradient": "解析策略梯度 APG",
    "comparison": "一次投球，两个方向",
    "reinforcement-learning": "强化学习",
    "worksheet": "六道练习",
    "index": "小车实验室 · 速查表",
}

PREPARE = r"""async name => {
  document.body.dataset.edition = name;
  for (const item of document.querySelectorAll('details')) item.open = true;
  await document.fonts.ready;
  await Promise.all([...document.images].map(image => image.decode()));
  // Keep external citations and within-document links. Never export file: URLs
  // or embed binary data in PDF annotations. Use short names for long fragments.
  const aliases = new Map();
  for (const link of document.querySelectorAll('a[href]')) {
    let raw = link.getAttribute('href');
    // A PDF cannot replay custom input values. Keep the jump to the same
    // article's static example, without embedding an offline file path.
    if (raw.startsWith('?lab=') && link.hash.startsWith('#try-')) {
      raw = link.hash;
      link.setAttribute('href', raw);
    }
    if (/^https?:/.test(raw)) continue;
    if (raw.startsWith('#') && raw.length > 1 && !link.matches('.subheading-anchor')) {
      const id = decodeURIComponent(raw.slice(1));
      const target = document.getElementById(id);
      if (!target) throw Error('Missing destination: ' + id);
      if (encodeURIComponent(id).length > 110) {
        if (!aliases.has(target)) aliases.set(target, 'reader-ref-' + aliases.size);
        link.setAttribute('href', '#' + aliases.get(target));
      }
      continue;
    }
    link.removeAttribute('href');
    link.removeAttribute('download');
  }
  for (const [target, id] of aliases) {
    if (document.getElementById(id)) throw Error('Duplicate destination: ' + id);
    const mark = document.createElement('span');
    mark.style.cssText = 'position:absolute;width:1px;height:1px;pointer-events:none';
    mark.setAttribute('aria-hidden', 'true');
    mark.id = id;
    target.prepend(mark);
  }
  return [...document.querySelectorAll('.cart-sheet section')].map(block =>
    [block.querySelector('p').textContent, block.querySelector('details p').textContent]);
}"""


def poppler(*args):
    done = subprocess.run(args, capture_output=True, check=True, timeout=90)
    return done.stdout.decode("utf-8")


def check_pdf(path, questions):
    meta = poppler("pdfinfo", path)
    if not re.search(r"Tagged:\s*yes", meta) or "(A4)" not in meta:
        raise ValueError(f"Expected tagged A4 paper in {path}")
    links = poppler("pdfinfo", "-url", path)
    if re.search(r"127\.0\.0\.1|localhost|file:|data:|/tmp/|/home/", links):
        raise ValueError(f"A local link survived in {path}")
    pages = int(re.search(r"Pages:\s*(\d+)", meta)[1])
    if path.stem == "comparison" and pages != 1:
        raise ValueError("Keep the printed comparison on a single page")
    if path.stem in ("comparison", "analytic-policy-gradient"):
        check_scale(path, 2)
    if path.stem == "worksheet":
        if pages != 2 or len(questions) != 6:
            raise ValueError("Check worksheet pagination")
        text = poppler("pdftotext", "-raw", path, "-").strip().split("\f")
        for pair in questions:
            for index, field in enumerate(pair):
                needle = "".join(field.split())
                if needle not in "".join(text[index].split()) or needle in "".join(text[1-index].split()):
                    raise ValueError(f"Review worksheet page {index + 1}: {field}")
    return pages


def export(browser, folder, target, slug):
    page = browser.new_page(viewport={"width": 1240, "height": 900}, reduced_motion="reduce",
                            color_scheme="light", locale="zh-CN", offline=True)
    errors = []

    def request(req):
        if not req.url.startswith(("file:", "data:", "blob:")):
            errors.append(req.url[:150])

    page.on("request", request)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto((folder / (slug + ".html")).as_uri(), wait_until="load", timeout=45000)
    labs = page.locator("div.blog-experiment").evaluate_all("""items =>
        items.map(box => [box.id, box.querySelector('section').textContent])""")
    if slug == "index":
        references = annotate(page, folder, target, TITLES)
    questions = page.evaluate(PREPARE, slug)
    rules = f"""@page {{ size:A4; margin:15mm 15mm 18mm;
      @bottom-left {{ content:'{TITLES[slug]}';font:9pt "Noto Sans CJK SC",sans-serif;color:#42576b; }}
      @bottom-right {{ content:counter(page) ' / ' counter(pages);font:9pt sans-serif;color:#42576b; }}
    }}"""
    rules += (HERE / "paper.css").read_text(encoding="utf-8")
    if slug == "index":
        rules += (HERE / "guide-paper.css").read_text(encoding="utf-8")
    page.add_style_tag(content=rules)
    page.emulate_media(media="print")
    wide = page.evaluate("""async () => {
      document.documentElement.getBoundingClientRect();
      await document.fonts.ready;
      for (let i=0; i<3; i++) await new Promise(requestAnimationFrame);
      return [...document.querySelectorAll('main table,main pre,main .katex-display,.content figure,main .blog-experiment')]
        .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 3)
        .map(el => [el.localName, el.className, el.innerText.slice(0, 32)]);
    }""")
    path = target / (slug + ".pdf")
    options = dict(format="A4", prefer_css_page_size=True, print_background=True, tagged=True, outline=True)
    if labs:
        entries = page.evaluate(chapters.INSERT)
        page.pdf(path=path, **options)
        chapters.fill(page, path, entries)
    page.pdf(path=path, **options)
    if labs:
        chapters.check(path, entries)
    page.context.close()
    if errors or wide:
        raise ValueError(f"Review {slug}: {errors}, {wide}")
    pages = check_pdf(path, questions)
    check_experiments(path, labs)
    if slug == "index":
        check_references(path, references)
    print(f"{slug}: {pages} pages, {path.stat().st_size} bytes", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="reader built by build_reader.py")
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    parser.add_argument("--only", choices=list(TITLES), nargs="+")
    args = parser.parse_args()
    folder = args.directory.resolve()
    names = [name for name in TITLES if not args.only or name in args.only]
    if "index" in names:
        for name in TITLES:
            if name not in names and not (folder / (name + ".pdf")).is_file():
                parser.error("Generate the other six PDFs before the page index")
    for name in names:
        if not (folder / (name + ".html")).is_file():
            parser.error(f"Missing {name}.html")
        dest = folder / (name + ".pdf")
        if dest.exists() or dest.is_symlink():
            parser.error(f"Existing PDF: {dest}")
    with TemporaryDirectory(dir=folder.parent) as tmp, sync_playwright() as driver:
        for name in names:
            browser = driver.chromium.launch(executable_path=args.chrome,
                args=["--disable-gpu", "--renderer-process-limit=2", "--disable-background-networking"])
            try:
                export(browser, folder, Path(tmp), name)
            finally:
                browser.close()
        for name in names:
            path = Path(tmp) / (name + ".pdf")
            with (folder / path.name).open("xb") as stream:
                stream.write(path.read_bytes())


if __name__ == "__main__":
    main()
