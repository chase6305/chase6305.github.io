"""Exercise the single-file lesson and export the verified two-page version."""
import hashlib
import subprocess
from argparse import ArgumentParser
from pathlib import Path

from playwright.sync_api import sync_playwright

AXE = '20c09fe157a8a34a30e241aaa1fcdade657734f08ab379ecfbeb7d45cc46e878'


def print_pages(page):
    pdf = page.pdf(tagged=True, prefer_css_page_size=True, print_background=True)
    raw = subprocess.check_output(['pdftotext','-layout','-','-'], input=pdf).decode()
    pages = [''.join(p.split()) for p in raw.split('\f') if p.strip()]
    assert len(pages) == 2, [p[:25] for p in pages]
    return pdf, pages


def changed_print(page):
    """A teacher can print a different pair of examples after editing both."""
    page.locator('.cart-force [data-preset="7"]').press('Space')
    page.locator('#period-duration').select_option('0.5')
    control = page.locator('.cart-period [data-preset="64"]')
    control.press('Enter')
    before = page.locator('[role=status]').all_text_contents()
    _, pages = print_pages(page)
    assert all(text in pages[0] for text in ['每秒7步', '2.969388', '15.689', '1.07143'])
    assert all(text in pages[1] for text in ['0.5秒分64步', '1.12540', '+0.06386', '+0.06457'])
    assert control.evaluate("e=>document.activeElement===e")
    assert before == page.locator('[role=status]').all_text_contents()
    assert page.locator('details[open]').count() == 1


def inspect(page, enabled, source, axe, screens):
    errors = []
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('request', lambda req: errors.append(req.url) if req.url != source else None)
    session = page.context.new_cdp_session(page)
    if not enabled:
        session.send('Emulation.setScriptExecutionDisabled', {'value':True})
    page.goto(source)
    page.evaluate('document.fonts.ready')
    assert page.locator('[data-physics-controls]:visible').count() == (2 if enabled else 0)
    assert page.locator('[data-end]').inner_text() == '3.03'
    headings=[node for node in session.send("Accessibility.getFullAXTree")["nodes"]
              if node["role"]["value"]=="heading" and not node["ignored"]]
    levels=[next(p["value"]["value"] for p in node["properties"] if p["name"]=="level")
            for node in headings]
    assert levels==[1,2,2,3,3], levels
    assert all(h["name"]["value"].strip() for h in headings)
    assert page.locator('[data-held-exact]').inner_text() == '−0.77546'
    page.locator('summary').press('Enter')
    assert page.locator('[data-net]').inner_text() == '21.75'
    for width, zoom in [(320, 100), (320, 200), (390, 100), (1440, 100)]:
        page.set_viewport_size({'width':width, 'height':844})
        page.evaluate("z=>document.documentElement.style.fontSize=z+'%'", zoom)
        if enabled:
            for n, value in [(6, '18.229'), (7, '15.689'), (5, '21.75')]:
                button = page.locator(f'.cart-force [data-preset="{n}"]')
                button.tap()
                assert button.get_attribute('aria-pressed') == 'true'
                assert page.locator('[data-net]').inner_text() == value
                if n==7:
                    assert page.locator('[data-fixed-x]').inner_text() == '3'
            page.locator('#period-duration').select_option('0.5')
            assert page.locator('[data-refreshed-exact]').inner_text() == '+0.03657'
            page.locator('.cart-period [data-preset="64"]').press('Space')
            assert page.locator('[data-held-exact]').inner_text() == '−1.11899'
            assert page.locator('[data-refreshed-exact]').inner_text() == '+0.06457'
            page.locator('#period-duration').select_option('0.4')
            page.locator('.cart-period [data-preset="2"]').tap()
        assert not page.evaluate("""()=>document.documentElement.scrollWidth>innerWidth+1 ||
            [...document.querySelectorAll('button,select,input,summary,nav a')].some(e=>{
              const r=e.getBoundingClientRect();
              return r.width && (r.left< -1 || r.right>innerWidth+1 || r.height<44)
            })"""),(width, zoom)
        if screens and enabled and width==390:
            page.screenshot(path=screens/'lesson.png',full_page=True)
    for ref in ('two','one'):
        page.locator('a[href="#'+ref+'"]').press('Enter')
        page.wait_for_url(source+'#'+ref)
        assert page.locator('#'+ref).evaluate('el=>el.getBoundingClientRect().top<innerHeight/2')
    assert not errors,errors
    pdf, pages = print_pages(page)
    assert all(x in pages[0] for x in ('多算一步','21.75','3.06','相同起点重跑'))
    assert all(x in pages[1] for x in ('半路再看一眼','0.77546','+0.00057','0.191','0.037','实车测量'))
    if enabled:
        changed_print(page)
    if axe:
        # After measuring native navigation and print, enable timers for axe
        # only. The original document is not reloaded.
        session.send('Emulation.setScriptExecutionDisabled', {'value':False})
        page.evaluate(axe)
        result = page.evaluate("""async()=> (await axe.run(document)).violations.map(v=>[v.id,v.nodes.map(n=>n.target)])""")
        assert not result, result
        assert page.locator('[data-physics-controls]:visible').count() == (2 if enabled else 0)
    assert not errors, errors
    print('scripts',enabled,'four layouts, two printed pages and both exercises passed',flush=True)
    return pdf


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--pdf',type=Path)
    parser.add_argument('--screens',type=Path)
    parser.add_argument('--chrome',default='/usr/bin/google-chrome')
    parser.add_argument('--axe',type=Path)
    args=parser.parse_args()
    if args.screens:
        args.screens.mkdir(exist_ok=True)
    engine=None
    if args.axe:
        assert hashlib.sha256(args.axe.read_bytes()).hexdigest()==AXE
        engine=args.axe.read_text(encoding='utf-8')
    with sync_playwright() as driver:
        browser=driver.chromium.launch(executable_path=args.chrome,args=['--disable-gpu','--renderer-process-limit=2'])
        for active in (False,True):
            for palette in ('light','dark'):
                p=browser.new_page(has_touch=True,offline=True,color_scheme=palette)
                p.set_default_timeout(7000)
                pdf=inspect(p,active,args.source.resolve().as_uri(),engine,args.screens if palette=='light' else None)
                p.close()
        browser.close()
    if args.pdf:
        with args.pdf.open('xb') as stream:
            stream.write(pdf)
