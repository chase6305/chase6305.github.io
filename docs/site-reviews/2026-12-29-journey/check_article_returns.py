"""Follow in-article references and return to the exact source link with browser Back."""

import json
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

from playwright.sync_api import sync_playwright

# Skip generated heading permalinks, downloads, and chapter navigation.
LINKS = """() => {
    const root = document.querySelector('main#content');
    let section = '';
    const rows = [];
    for (const node of root.querySelectorAll('h2[id], h3[id], h4[id], a[href^="#"]')) {
        if (node.matches('h2,h3,h4')) {section=node.id;continue}
        if (node.closest('.blog-mobile-toc, .blog-file, .blog-topic-nav, .blog-related, .subheading-anchor, dialog') ||
            !node.hash || node.target || node.hasAttribute('download')) continue;
        const id = decodeURIComponent(node.hash.slice(1));
        const kind = node.closest('.blog-question')?'question':
            node.closest('.blog-reading-guide')?'guide':'body';
        node.dataset.returnNumber = rows.length;
        rows.push({section:section===id?'':section,id,kind,label:node.textContent.trim().slice(0,60)});
    }
    return rows;
}"""

POSITION = """node => {
    const bar = document.querySelector('.hextra-nav-container nav')?.getBoundingClientRect().bottom || 0;
    const box = node.getBoundingClientRect();
    const lines = [...node.getClientRects()];
    return {top:Math.round(box.top), bottom:Math.round(box.bottom), bar:Math.round(bar),
        inView: lines.some(r=>r.bottom>bar+1 && r.top<innerHeight-1 && r.width>0 && r.height>0),
        focus:node===document.activeElement, height:innerHeight,
        overflow:document.documentElement.scrollWidth>innerWidth+1};
}"""
PREP = """el => {
    for (let node=el;node;node=node.parentElement) if(node.tagName==='DETAILS')node.open=true;
    el.scrollIntoView({block:'center',behavior:'instant'});
    el.focus({preventScroll:true});
}"""


def one_page(browser, url, width, size, active, limit):
    page = browser.new_page(
        viewport={"width": width, "height": 844},
        java_script_enabled=active,
        reduced_motion="reduce",
        locale="zh-CN",
    )
    page.set_default_timeout(9000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="load", timeout=35000)
    page.evaluate("z=>document.documentElement.style.fontSize=z+'%'", size)
    page.evaluate("document.fonts.ready")
    rows = page.evaluate(LINKS)
    if limit:
        rows = rows[:limit]
    for i, row in enumerate(rows):
        ref = page.locator('[data-return-number="' + str(i) + '"]')
        source = page.evaluate(
            """id=>{
            const desired=location.pathname+(id?'#'+encodeURIComponent(id):'');
            if(location.pathname+location.hash!==desired)location.href=desired;
            return location.href;
        }""",
            row["section"],
        )
        page.wait_for_url(source, wait_until="commit")
        ref.evaluate(PREP)
        page.wait_for_timeout(65)
        before = ref.evaluate(POSITION)
        row["before"] = before
        if not before["inView"]:
            row["issue"] = "source"
            continue
        ref.press("Enter")
        page.wait_for_url(
            lambda u, fragment=row["id"]: unquote(urlparse(u).fragment) == fragment, wait_until="commit"
        )
        page.wait_for_timeout(125)
        dest = page.evaluate_handle(
            """id=>{
            const a=document.getElementById(id);
            return a.closest('h1,h2,h3,h4,h5,h6')||a.querySelector(':scope>summary')||a;
        }""",
            row["id"],
        )
        target = dest.evaluate(POSITION)
        dest.dispose()
        row["target"] = target
        page.go_back(wait_until="commit")
        page.wait_for_url(source, wait_until="commit")
        page.wait_for_timeout(125)
        after = ref.evaluate(POSITION)
        row["after"] = after
        if active and after["focus"] and abs(after["top"] - before["top"]) > 2:
            row["drift"] = after["top"] - before["top"]
        if active and not after["focus"]:
            row["issue"] = "focus"
            page.keyboard.press("Tab")
            row["next"] = ref.evaluate("""a=>{
                const el=document.activeElement;
                const delta=el.getBoundingClientRect().top-a.getBoundingClientRect().bottom;
                return [el.tagName,el.id,el.textContent.trim().slice(0,30),Math.round(delta)];
            }""")
        if target["top"] < target["bar"] - 2 or target["top"] > target["height"] - 25 or target["overflow"]:
            row["issue"] = "landing"
        if not after["inView"] or after["overflow"]:
            row["issue"] = row.get("issue", "") + "back"
    page.context.close()
    assert not errors, (url, errors)
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--all", action="store_true", help="include all published articles")
    parser.add_argument("--offset", type=int, default=0, help="skip this many published articles")
    parser.add_argument("--count", type=int, help="check a slice of the article list")
    parser.add_argument("--match", default="")
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    assert urlparse(args.base).hostname in ("127.0.0.1", "::1", "localhost")
    args.out.mkdir(parents=True)
    cases = 0
    problems = 0
    articles = json.loads(Path("docs/blog-editorial-review.json").read_text())["posts"]
    articles = [p for p in articles if not p["draft"]][args.offset :][: args.count]
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            executable_path=args.chrome, args=["--disable-gpu", "--renderer-process-limit=2"]
        )
        for post in articles:
            slug = (
                post["path"].removeprefix("content/").removesuffix("/index.md").removesuffix(".md").lower()
            )
            if args.match not in slug:
                continue
            if not args.all and slug.split("/")[-1] not in [
                "differentiable-simulation",
                "analytic-policy-gradient",
                "rl",
            ]:
                continue
            file = args.out / (slug.replace("/", "_") + ".json")
            result = one_page(
                b, urljoin(args.base, slug + "/"), args.width, args.size, not args.native, args.limit
            )
            file.write_text(json.dumps(result, ensure_ascii=False))
            print(slug, len(result), "issues", sum("issue" in row for row in result), flush=True)
            cases += len(result)
            problems += sum("issue" in row for row in result)
        b.close()
    print(cases, "round trips,", problems, "to review")
    if not cases or problems:
        raise SystemExit(1)
