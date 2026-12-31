"""Check a local reader with scripts enabled and disabled before making an optional ZIP."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from chapters import check_saved
from guide_pages import annotate, check_references
from playwright.sync_api import sync_playwright
from print_reader import TITLES

PAGES = [name + ".html" for name in TITLES]
CONTENTS = [*PAGES, *(name + ".pdf" for name in TITLES),
            "gradient-lab.zip", "fork-examples.zip", "README.txt", "NOTICE.txt"]
ARTICLES = {
    "differentiable-simulation.html": "posts/robotics/dynamics/differentiable-simulation",
    "analytic-policy-gradient.html": "posts/robotics/dynamics/analytic-policy-gradient",
    "reinforcement-learning.html": "posts/rl",
}


def check_article(page, original):
    # Read the initial HTML with scripts disabled. Parse Hugo in an inert
    # template so its scripts and image URLs never run in the local reader.
    counts = page.evaluate(r"""source => {
        const template = document.createElement("template");
        template.innerHTML = source;
        function collect(root) {
            const body = root.querySelector('article .content').cloneNode(true);
            body.querySelectorAll('link, script, .blog-related, .blog-topic-nav, #reader-online')
                .forEach(el => el.remove());
            const text = el => el.textContent.trim().replace(/\s+/g, ' ');
            const values = (selector, read = text) => Array.from(body.querySelectorAll(selector), read);
            // Check small parts first. A changed TeX annotation would otherwise
            // be reported as a change to its enclosing paragraph or table.
            return {
                title: [text(root.querySelector('h1'))],
                formulas: values('annotation[encoding="application/x-tex"]', e => e.textContent),
                code: values('pre', e => e.textContent),
                images: values('img', e => e.getAttribute('alt')),
                controls: values('input,select,option', e => [e.localName, ...[
                    'name','type','value','min','max','step','selected','checked'
                ].map(name => e.getAttribute(name))]),
                headings: values('h2,h3,h4,h5,h6', e => [e.id, text(e)]),
                captions: values('figcaption'), rows: values('tr'), paragraphs: values('p'),
                body: [text(body)]
            };
        }
        const expected = collect(template.content), actual = collect(document), counts = {};
        for (const [key, items] of Object.entries(expected)) {
            const mismatch = items.findIndex((value, i) =>
                JSON.stringify(value) !== JSON.stringify(actual[key][i]));
            if (mismatch >= 0 || items.length !== actual[key].length) {
                const index = mismatch >= 0 ? mismatch : items.length;
                throw Error(location.pathname + ': changed ' + key + ' at item ' + (index + 1));
            }
            counts[key] = items.length;
        }
        return counts;
    }""", original.read_text(encoding="utf-8"))
    print(f"{original.parent.name}: {counts['paragraphs']} paragraphs, "
          f"{counts['formulas']} formulas and {counts['code']} code blocks matched")


def check_labels(page):
    # Closed dialogs can be absent from the browser's accessibility tree.
    # Check the actual references before opening any controls.
    return page.evaluate(r"""() => {
        let count = 0;
        for (const attr of ['for','aria-labelledby','aria-describedby','aria-controls','aria-owns']) {
            for (const node of document.querySelectorAll('[' + attr + ']')) {
                for (const id of node.getAttribute(attr).trim().split(/\s+/)) {
                    const target = document.getElementById(id);
                    if (!target || (attr === 'for' && node.matches('label') && node.control !== target))
                        throw Error(location.pathname + ': invalid ' + attr + ' reference ' + id);
                    ++count;
                }
            }
        }
        for (const opener of document.querySelectorAll('[aria-haspopup="dialog"]')) {
            const target = document.getElementById(opener.getAttribute('aria-controls'));
            if (!target?.matches('dialog')) throw Error(location.pathname + ': missing dialog');
        }
        return count;
    }""")


def check_links(folder, ids, links):
    for source, address in links:
        url = urlsplit(address)
        if url.scheme in ("https", "http", "mailto"):
            continue  # Optional further reading is outside the offline bundle.
        dest = Path(unquote(url.path))
        if url.scheme != "file" or dest.parent != folder or dest.name not in CONTENTS:
            raise ValueError(f"Unexpected local link in {source}: {address}")
        mark = unquote(url.fragment)
        if mark and mark not in ids[dest.name]:
            raise ValueError(f"Missing {dest.name}#{mark} linked from {source}")
        if url.query:
            fields = parse_qsl(url.query, keep_blank_values=True)
            args = dict(fields)
            if len(args) != len(fields) or "try-" + args.get("lab", "") != mark:
                raise ValueError(f"Wrong exercise in {address}")


def check_settings(area, address):
    # Read the form itself. Comparing two links produced by the same script
    # could miss a dropped field that quietly reverted to its default.
    url = urlsplit(address)
    settings = dict(parse_qsl(url.query, keep_blank_values=True))
    lab = settings.pop("lab", None)
    fields = area.locator('input[name], select[name]').evaluate_all("""items => items.map(c =>
        [c.name, c.type === "checkbox" ? String(Number(c.checked)) : c.value])""")
    actual = dict(fields)
    if (not actual or len(actual) != len(fields) or actual != settings or
            area.get_attribute("id") != "try-" + str(lab)):
        raise ValueError(f"Settings mismatch in {address}, got {fields}")
    if lab in {"cart-speed", "cart-gain", "speed-step", "gain-step", "cart-arrival", "cart-brake"}:
        value, = settings.values()
        matched = area.locator("[data-lab-fields] button").evaluate_all("""(buttons, value) =>
            buttons.length === 4 && buttons.every(button => {
                const {preset, rate, value: command} = button.dataset;
                const selected = button.getAttribute("aria-current") === "true";
                return selected === (Number(preset ?? rate ?? command) === Number(value));
            })""", value)
        if not matched:
            raise ValueError(f"Wrong preset marker in {address}")


def exercise(area):
    link = area.locator('[data-replay]')
    before = link.get_attribute("href")
    for control in area.locator('input[name], select[name]').all():
        kind = control.evaluate("c => c.type")
        if kind == "select-one":
            control.select_option(index=control.evaluate("c => (c.selectedIndex + 1) % c.options.length"))
        elif kind == "checkbox":
            control.press("Space")
        elif kind == "range":
            control.press("ArrowRight" if control.evaluate("c => +c.value < +c.max") else "ArrowLeft")
        else:
            raise ValueError(f"Unknown control type {kind}")
        after = link.get_attribute("href")
        if before == after:
            raise ValueError(f"Unchanged settings for {area.get_attribute('id')}")
        check_settings(area, after)
        before = after
    return link.evaluate("a => a.href")


def open_locator(page):
    page.locator(".locator summary").press("Enter")
    if not page.locator("#experiments").is_visible():
        raise ValueError("Cannot open the experiment list")
    for selector, expected in (("a.jump", 19), ("a.task", 6)):
        links = page.locator("#experiments " + selector).evaluate_all("els => els.map(a => a.href)")
        if len(links) != expected or len(set(links)) != expected:
            raise ValueError(f"Expected {expected} different {selector} links")
    page.keyboard.press("Tab")
    if not page.locator("#experiments .jump").first.evaluate("a => a === document.activeElement"):
        raise ValueError("The first experiment link must follow the disclosure")


def check_chapters(page, enabled):
    """A chapter jump must agree with the next opening of the contents."""
    button = page.locator(".blog-chapters-link")
    dialog = page.locator("#blog-chapters")
    panel = dialog if enabled else page.locator(".blog-mobile-toc")
    button.press("Enter")
    link = panel.locator("a").nth(4)
    expected = link.evaluate("a => a.hash")
    link.press("Enter")
    page.wait_for_timeout(90)
    if not page.evaluate("""hash => {
        const heading = document.getElementById(decodeURIComponent(hash.slice(1)));
        const bar = document.querySelector('.offline-head').getBoundingClientRect();
        const y = heading?.getBoundingClientRect().top;
        return location.hash === hash && y >= bar.bottom - 1 && y < innerHeight - 36;
    }""", expected):
        raise ValueError(f"Chapter is not visible after following {expected}")
    if enabled:
        button.press("Enter")
        for width, height in ((320, 844), (740, 318), (1440, 844)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(90)
            if not dialog.evaluate("""(el, hash) => {
                const focused = document.activeElement, link = focused.getBoundingClientRect();
                const box = el.querySelector('.blog-chapters-list').getBoundingClientRect();
                return el.open && el.querySelector('[aria-current="location"]') === focused &&
                  focused.hash === hash && link.top >= box.top - 1 &&
                  link.top + Math.min(link.height, box.height) <= box.bottom + 1;
            }""", expected):
                raise ValueError(f"Lost current chapter {expected} at {width}px")
        page.keyboard.press("Escape")
    page.locator('.offline-nav a[href="#content"]').press("Enter")
    if not page.locator("h1").evaluate("""title => {
        const y = title.getBoundingClientRect().top;
        return y >= document.querySelector('.offline-head').getBoundingClientRect().bottom - 1 && y < innerHeight;
    }"""):
        raise ValueError(f"Back to top left the article title under the toolbar in {page.url}")


def check_table_numbers(page, name, enabled):
    """A narrow cell can split a decimal even when the page itself fits."""
    page.set_viewport_size({"width": 320, "height": 844})
    page.evaluate("""() => {
      document.querySelectorAll('.content details:not(.blog-mobile-toc)').forEach(d => d.open = true);
      const style = document.createElement('style');
      style.textContent = 'main :is(th,td) {letter-spacing:.12em;word-spacing:.16em;line-height:1.5}';
      style.id = 'table-spacing-probe';
      style.media = 'not all';
      document.head.append(style);
    }""")
    for size in (100, 200):
        page.evaluate("""size => {
          document.documentElement.style.fontSize = size + '%';
          document.getElementById('table-spacing-probe').media = size === 200 ? 'screen' : 'not all';
          document.documentElement.getBoundingClientRect();
          return document.fonts.ready;
        }""", size)
        if enabled:
            # First allow ResizeObserver to fire, then wait for its scheduled
            # DOM writes and the resulting layout, including on long articles.
            page.evaluate("""async () => {
              for (let frame = 0; frame < 3; ++frame)
                await new Promise(done => requestAnimationFrame(done));
            }""")
        result = page.evaluate(r"""() => {
          const tables = [...document.querySelectorAll('.content table')];
          const split = [], inaccessible = [];
          let count = 0;
          for (const [index, table] of tables.entries()) {
            if (table.scrollWidth > table.clientWidth + 1 && table.tabIndex !== 0) inaccessible.push(index);
            for (const cell of table.querySelectorAll('th,td')) {
              const walker = document.createTreeWalker(cell, NodeFilter.SHOW_TEXT);
              for (let text = walker.nextNode(); text; text = walker.nextNode()) {
                if (text.parentElement.closest('math,.katex,svg,pre,code')) continue;
                for (const m of text.data.matchAll(/[+−-]?\d+(?:[.,]\d+)*(?:%|‰)?/g)) {
                  if (m[0].length < 2) continue;
                  const range = document.createRange();
                  range.setStart(text, m.index);
                  range.setEnd(text, m.index + m[0].length);
                  const boxes = [...range.getClientRects()].filter(r => r.width && r.height);
                  if (boxes.length) count++;
                  if (boxes.length > 1 && boxes.at(-1).top >= boxes[0].bottom - 1)
                    split.push([index, cell.parentElement.rowIndex, cell.cellIndex, m[0]]);
                }
              }
            }
          }
          return {count, split, inaccessible, spill: document.documentElement.scrollWidth > innerWidth + 1};
        }""")
        if not result['count'] or result['split'] or result['inaccessible'] or result['spill']:
            raise ValueError(f"Table reflow failed in {name} at {size}%: {result}")


def check_lessons(page, name, enabled):
    """Follow the two comparisons from their printed defaults to a new input."""
    def match(**fields):
        for key, expected in fields.items():
            actual = page.locator('[data-' + key.replace('_', '-') + ']').text_content()
            if actual != expected:
                raise ValueError(f"{name} {key}: expected {expected!r}, found {actual!r}")

    def carry(selector, lab, field, value):
        link = page.locator(selector)
        address = link.evaluate("a => a.href")
        url = urlsplit(address)
        if (dict(parse_qsl(url.query)) != {'lab': lab, field: value}
                or url.fragment != 'try-' + lab or value not in link.inner_text()):
            raise ValueError(f"Wrong continuation for {field}={value} in {address}")
        return address

    carry_links = []
    if name == 'first-steps.html':
        page.locator('.primer-split summary').press('Enter')
        match(intermediate='2.265', final='2.2797', early='前移 1.5 厘米', late='再前移 1.47 厘米')
        if enabled:
            page.locator('#speed').press('End')
            page.locator('#gain').press('End')
            match(finish='甲跑得最远，乙正好到线。', intermediate='3.3', final='2.88',
                  early='前移 105 厘米', late='后移 42 厘米')
            for key, value in (('speed', '2'), ('gain', '1.2')):
                carry_links.append(carry(f'aside:has(#{key}) .primer-resume', 'cart-' + key, key, value))
            page.locator('#speed').fill('1.1')
            page.locator('#gain').fill('0.51')
        page.locator('.primer-split summary').press('Enter')
    elif name == 'comparison.html':
        summary = page.locator('details:has([data-path-average]) summary')
        summary.press('Enter')
        match(path_average='+0.5，向右', ratio_average='+1，向右')
        if enabled:
            page.locator('button[value="2.5"]').press('Enter')
            match(path_average='+0.25，向右', ratio_average='+0.34375，向右')
            carry_links.append(carry('#shot-resume', 'cart-vote', 'action', '2.5'))
            page.locator('#move').press('ArrowRight')
            carry_links.append(carry('#shot-resume', 'cart-vote', 'action', '2.6'))
            page.locator('button[value="3"]').press('Enter')
            match(path_average='0，不动', ratio_average='−1，向左')
            page.locator('button[value="2"]').press('Enter')
        summary.press('Enter')
    return carry_links


def check_pages(browser, folder, enabled, public=None):
    issues = []
    ids, links, replays, presets = {}, [], [], set()
    references = 0

    def request(req):
        if not req.url.startswith(("file:", "data:", "blob:")):
            issues.append(req.url[:190])

    for name in PAGES:
        page = browser.new_page(java_script_enabled=enabled, reduced_motion="reduce", offline=True,
                                viewport={"width": 390, "height": 844}, locale="zh-CN")
        page.set_default_timeout(8000)
        page.on("request", request)
        page.on("pageerror", lambda exc: issues.append(str(exc)))
        page.goto((folder / name).as_uri(), wait_until="load", timeout=30000)
        page.evaluate('document.fonts.ready')
        page.evaluate('Promise.all([...document.images].map(image => image.decode()))')
        found = page.locator("[id]").evaluate_all("els => els.map(el => el.id)")
        if len(set(found)) != len(found):
            raise ValueError(f"Duplicate IDs in {name}")
        ids[name] = set(found)
        references += check_labels(page)
        presets.update(check_lessons(page, name, enabled))
        if public and not enabled and name in ARTICLES:
            check_article(page, public / ARTICLES[name] / "index.html")
        if name == "index.html":
            open_locator(page)
        elif page.locator("article").count():
            bad = page.locator('a[href^="https://"],a[href^="http://"]').evaluate_all("""links =>
                links.filter(a => !a.querySelector('svg') || !a.relList.contains('noopener') ||
                    a.target !== '_blank' || !a.getAttribute('aria-describedby')?.split(' ').includes('reader-online'))
                    .map(a => a.href)""")
            if bad:
                raise ValueError(f"Review the online links in {name}: {bad}")
        anchors = page.locator('a[href]:not([href^="data:"])').evaluate_all("items => items.map(a=>a.href)")
        links.extend((name, href) for href in anchors)
        prepared = page.locator('a[href*="?lab="]:not([data-replay])').evaluate_all("items => items.map(a=>a.href)")
        expected = {"index.html": 7, "worksheet.html": 6}.get(name)
        if expected and len(set(prepared)) != expected:
            raise ValueError(f"Expected {expected} different exercise presets in {name}")
        if name == "index.html" and not any(url.endswith(
                "analytic-policy-gradient.html?lab=control-period&steps=2&duration=0.5#try-control-period"
        ) for url in prepared):
            raise ValueError("Missing two-step, half-second control example in the guide")
        presets.update(prepared)
        for width, zoom in [(320, 100), (320, 200), (1440, 100)]:
            page.set_viewport_size({"width": width, "height": 844})
            page.evaluate("n => document.documentElement.style.fontSize = n + '%'", zoom)
            page.evaluate("document.fonts.ready")
            if page.evaluate("document.documentElement.scrollWidth > innerWidth + 1"):
                raise ValueError(f"Horizontal page overflow in {name} at {width}px, {zoom}%")
            if (width, zoom) == (320, 200) and page.locator(".offline-head").count():
                check_chapters(page, enabled)
        if enabled:
            for area in page.locator(".blog-experiment").all():
                replays.append(exercise(area))
        elif page.locator(".blog-experiment [data-lab-fields]:visible").count():
            raise ValueError(f"Exposed inactive controls in {name}")
        if enabled and name == "index.html":
            check_references(folder / "index.pdf", annotate(page, folder, folder, TITLES))
        if name in ARTICLES:
            check_table_numbers(page, name, enabled)
            if not enabled:
                check_saved(page, (folder / name).with_suffix(".pdf"))
        page.context.close()

    check_links(folder, ids, links)
    if enabled:
        if len(replays) != 19:
            raise ValueError(f"Expected 19 replay links, got {len(replays)}")
        page = browser.new_page(offline=True, reduced_motion="reduce", viewport={"width": 390, "height": 844})
        page.on("request", request)
        page.on("pageerror", lambda exc: issues.append(str(exc)))
        for url in [*replays, *sorted(presets)]:
            check_links(folder, ids, [("replay", url)])
            page.goto(url, wait_until="load")
            target = page.locator("#" + urlsplit(url).fragment)
            if not target.locator("[data-lab-fields]").is_visible():
                raise ValueError(f"Hidden controls for {url}")
            check_settings(target, url)
        page.context.close()
    if issues:
        raise ValueError(issues)
    print(f"scripts={enabled}, {references} label/ARIA references, {len(links)} links, {len(presets)} presets, "
          f"{len(replays)} edited exercises checked", flush=True)


def package(folder, destination):
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "reader.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
            for name in CONTENTS:
                archive.write(folder / name, f"cart-lab/{name}")
        with ZipFile(path) as archive:
            for name in CONTENTS:
                if archive.read(f"cart-lab/{name}") != (folder / name).read_bytes():
                    raise ValueError(f"Unexpected archive content: {name}")
        with path.open("rb") as source, destination.open("xb") as target:
            copyfileobj(source, target)
    print(f"Saved {len(CONTENTS)} files to {destination}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--public", type=Path, help="compare the three articles to a fresh Hugo build")
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    parser.add_argument("--zip", type=Path, help="new ZIP file to create after validation")
    args = parser.parse_args()
    folder = args.directory.resolve()
    if args.zip and (args.zip.exists() or args.zip.is_symlink()):
        parser.error("Choose a new ZIP file")
    for name in CONTENTS:
        path = folder / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            parser.error(f"Missing or invalid reader file: {name}")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
            args=["--disable-gpu", "--renderer-process-limit=2", "--disable-background-networking"])
        for enabled in (True, False):
            check_pages(browser, folder, enabled, args.public)
        browser.close()
    if args.zip:
        package(folder, args.zip)


if __name__ == "__main__":
    main()
