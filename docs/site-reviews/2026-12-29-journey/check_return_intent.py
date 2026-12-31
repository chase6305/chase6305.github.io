"""Exercise Back/Forward across a prose link without overriding later input."""

from argparse import ArgumentParser
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright

ARTICLE = "posts/robotics/dynamics/analytic-policy-gradient/"
LINK = '.content p a[href="#braking"]'
GUIDE = '.blog-reading-guide a[href="#self-check"]'
TARGET = "#braking"


def verify(browser, base, width, mode):
    page = browser.new_page(
        viewport={"width": width, "height": 844},
        reduced_motion="reduce",
        java_script_enabled=mode != "native",
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(7000)
    if mode == "legacy":
        page.add_init_script("Object.defineProperty(window,'navigation',{value:undefined})")
    address = urljoin(base, ARTICLE)
    page.goto(address + "#worked-case", timeout=20000)
    page.evaluate("document.fonts.ready")
    link = page.locator(LINK).first
    guide = page.locator(GUIDE)
    initial = page.evaluate("history.state")
    link.evaluate("a=>a.scrollIntoView({block:'center',behavior:'instant'})")
    link.focus()
    before = link.bounding_box()["y"]
    link.press("Enter")
    page.wait_for_url(address + TARGET)
    page.go_back()
    page.wait_for_url(address + "#worked-case")
    page.wait_for_timeout(150)
    assert page.evaluate("history.state") == initial
    if mode == "enhanced":
        assert link.evaluate("a=>a===document.activeElement")
        assert abs(link.bounding_box()["y"] - before) < 2
        page.go_forward()
        page.wait_for_url(address + TARGET)
        page.go_back()
        page.wait_for_url(address + "#worked-case")
        page.wait_for_timeout(125)
        assert link.evaluate("a=>a===document.activeElement")
        # The next keyboard action must be allowed to leave the link.
        page.keyboard.press("Tab")
        page.wait_for_timeout(160)
        assert not link.evaluate("a=>a===document.activeElement")
        # An intentional change of focus during history traversal wins.
        link.press("Enter")
        page.wait_for_url(address + TARGET)
        page.evaluate(
            """selector=>addEventListener('popstate',()=>{
            document.querySelector(selector).focus({preventScroll:true});
        },{once:true})""",
            GUIDE,
        )
        page.go_back()
        page.wait_for_timeout(200)
        assert guide.evaluate("a=>a===document.activeElement")
        # Do not reopen a disclosure the reader explicitly closed.
        folded = page.locator(".blog-experiment-list")
        folded.evaluate("el=>el.open=true")
        jump = folded.locator('a[href^="#"]').first
        dest = jump.get_attribute("href")
        jump.press("Enter")
        page.wait_for_url(address + dest)
        folded.evaluate("el=>el.open=false")
        page.go_back()
        page.wait_for_timeout(180)
        assert not folded.evaluate("el=>el.open || el.contains(document.activeElement)")
        # No side effects on modifier activation. Cancel at document level
        # after all article handlers so the test never opens another tab.
        result = link.evaluate("""a=>['ctrlKey','metaKey','altKey','shiftKey'].map(key=>{
          let prevented;
          document.addEventListener('click', event=>{
            prevented=event.defaultPrevented;
            event.preventDefault();
          }, {once:true});
          a.dispatchEvent(new MouseEvent('click',{bubbles:true,cancelable:true,[key]:true}));
          return prevented;
        })""")
        assert result == [False] * 4, result
    assert page.url == address + "#worked-case"
    page.context.close()
    if errors:
        raise RuntimeError(errors)
    print(width, mode, "passed", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    assert urlsplit(args.base).hostname in ("localhost", "127.0.0.1", "::1")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            executable_path=args.chrome, args=["--disable-gpu", "--renderer-process-limit=2"]
        )
        try:
            for width in (320, 1440):
                for mode in ("enhanced", "legacy", "native"):
                    verify(browser, args.base, width, mode)
        finally:
            browser.close()
