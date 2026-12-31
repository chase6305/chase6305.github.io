"""Exercise local reader chapter links by keyboard, with the network disabled."""
from argparse import ArgumentParser
from pathlib import Path

from playwright.sync_api import sync_playwright

from check_reader import ARTICLES


POSITION = r"""hash => {
  const node = document.getElementById(decodeURIComponent(hash.slice(1)));
  const title = node?.closest('h2,h3,h4,h5,h6') || node;
  const bar = document.querySelector('.offline-head').getBoundingClientRect();
  const r = title?.getBoundingClientRect();
  const ok = location.hash === hash && r && r.width && r.top>=bar.bottom-1 &&
    r.top < innerHeight-30 && document.documentElement.scrollWidth<=innerWidth+1;
  return {ok, hash, y:r?.top, nav:bar.bottom, actual:location.hash,
          scroll:document.documentElement.scrollWidth};
}"""


def visit(browser, path, enabled, width, height, zoom, limit):
    errors = []
    page = browser.new_page(java_script_enabled=enabled, reduced_motion="reduce",
                            offline=True, viewport=dict(width=width, height=height))
    page.set_default_timeout(6000)
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: errors.append(r.url[:180]) if r.url.startswith('http') else None)
    page.goto(path.as_uri(), wait_until="load")
    page.evaluate('size=>document.documentElement.style.fontSize=size+"%"',zoom)
    page.evaluate('document.fonts.ready')
    page.evaluate('Promise.all([...document.images].map(i=>i.decode()))')
    panel = page.locator('#blog-chapters' if enabled else '.blog-mobile-toc')
    button = page.locator('.blog-chapters-link')
    button.press('Enter')
    items = panel.locator('a')
    targets = items.evaluate_all('els=>els.map(a=>a.hash)')
    assert targets and len(set(targets)) == len(targets), path
    indices = range(len(targets)) if not limit else sorted({0,len(targets)//2,len(targets)-1})
    for i in indices:
        if not panel.evaluate('d=>d.open'):
            button.press('Enter')
        link = items.nth(i)
        if not link.is_visible():
            raise AssertionError((path.name,enabled,width,zoom,i,targets[i]))
        link.press('Enter')
        page.wait_for_timeout(90)
        result = page.evaluate(POSITION,targets[i])
        if not result['ok']:
            errors.append(result)
        if enabled and i<len(targets)-1:
            button.press('Enter')
            current = panel.locator('a[aria-current="location"]')
            if current.count()!=1 or not current.evaluate(
                    '(a,hash)=>a.hash===hash && a===document.activeElement',targets[i]):
                errors.append({'lost after reopening':targets[i]})
    page.context.close()
    print(path.name,enabled,width,height,zoom,len(indices), 'problems',len(errors),errors[:2],flush=True)
    return len(indices),len(errors)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--chrome',default='/usr/bin/google-chrome')
    parser.add_argument('--sample',action='store_true',help='First, middle and last chapters only')
    parser.add_argument('--mode', choices=('enhanced','native','both'),default='both')
    args=parser.parse_args()
    folder=args.directory.resolve()
    cases=issues=0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chrome,
                                    args=['--disable-gpu','--renderer-process-limit=2'])
        for enabled in (False,True):
            if args.mode not in ('both','enhanced' if enabled else 'native'):
                continue
            for width,height,zoom in ((320,844,200),(740,318,200),(1440,920,100)):
                for name in ARTICLES:
                    tests,errors=visit(browser,folder/name,enabled,width,height,zoom,args.sample)
                    cases+=tests
                    issues+=errors
        browser.close()
    print(cases,'chapter jumps,',issues,'problems')
    if issues:
        raise SystemExit(1)


if __name__=='__main__':
    main()
