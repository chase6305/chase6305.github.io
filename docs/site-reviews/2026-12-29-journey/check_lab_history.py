"""Check the restored reading position and settings after a *document* traversal."""
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urlsplit, urljoin

from playwright.sync_api import sync_playwright

from check_carry import APG, CASES, SIM, expected

RL = 'posts/rl/'
SOURCES = {**CASES, RL: {
    'policy-baseline': {'right':'90'}, 'ppo-ratio':{'right':'30'}, 'route-change':{'shift':'5'}
}}
LOCAL = {APG:'analytic-policy-gradient.html', SIM:'differentiable-simulation.html', RL:'reinforcement-learning.html'}


def read(page, lab):
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(240)
    return page.locator('#try-'+lab).evaluate("""box => {
      const field = box.querySelector('[data-lab-fields] :is(input[type=range],select)');
      const pos = Math.round(field.getBoundingClientRect().top);
      const values = Array.from(box.querySelectorAll('[data-lab-fields] :is(input,select)'),
          e => e.type==='checkbox' ? e.checked : e.value);
      return {pos, values, href:box.querySelector('[data-replay]').href,
        result:Array.from(box.querySelectorAll('section [role=status]'), e=>e.textContent.trim()),
        anchor:document.documentElement.style.overflowAnchor,
        restoration:history.scrollRestoration, location:location.href};
    }""")


def run(browser, base, width, local, full, failures):
    home = urljoin(base,'index.html')
    page = browser.new_page(offline=local, viewport={'width':width, 'height':844}, reduced_motion='reduce')
    page.set_default_timeout(8500)
    page.on('pageerror',lambda err: failures.append(str(err)))
    count = 0
    for slug, cases in SOURCES.items():
        for lab, settings in cases.items():
            if not full and lab not in ('cart-frame','force-loop','control-period','route-change'):
                continue
            page.goto(home)
            page.goto(expected(base, LOCAL[slug] if local else slug, lab, settings))
            control = page.locator('#try-'+lab+' [data-lab-fields] :is(input[type=range],select)').first
            page.evaluate('document.fonts.ready')
            initial = control.input_value()
            assert initial == settings[control.get_attribute('name')], (lab, initial, settings)
            if control.evaluate("node=>node.type==='select-one'"):
                control.press('End' if control.evaluate("e=>e.selectedIndex===0") else 'Home')
            else:
                control.press('ArrowRight')
            assert control.input_value() != initial, (lab, initial)
            # Deliberately move away from the anchor. Re-scrolling to the hash
            # on pageshow would clobber this independent reading position.
            control.evaluate("node=>node.scrollIntoView({block:'center',behavior:'instant'})")
            original = read(page, lab)
            assert 200 < original['pos'] < 520, (lab, original['pos'])
            page.go_back()
            page.go_forward()
            forward = read(page, lab)
            page.goto(home)
            page.go_back()
            back = read(page, lab)
            for label, result in [('forward',forward), ('back',back)]:
                diffs = [k for k in original if k!='pos' and original[k]!=result[k]]
                if diffs or abs(result['pos']-original['pos'])>2 or result['anchor'] or result['restoration']!='auto':
                    failures.append((width,lab,label,diffs,original['pos'],result['pos']))
            count += 2
    page.close()
    print(width, count, 'history traversals, cumulative failures', len(failures), flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', help='loopback URL or the generated offline book directory')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--width',type=int,nargs='+',default=[320,390,768,1440])
    parser.add_argument('--chrome',default='/usr/bin/google-chrome')
    args=parser.parse_args()
    local=not urlsplit(args.base).scheme
    base=(Path(args.base).resolve().as_uri() if local else args.base).rstrip('/')+'/'
    assert local or urlsplit(base).hostname in ('127.0.0.1','localhost','::1')
    failures=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chrome, args=['--disable-gpu','--renderer-process-limit=2'])
        for width in args.width:
            run(browser,base,width,local,args.all,failures)
        browser.close()
    if failures:
        raise SystemExit(str(failures))
