"""Exercise the sticky article contents on a fresh loopback Hugo preview."""
import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

from playwright.sync_api import sync_playwright

APG = 'posts/robotics/dynamics/analytic-policy-gradient/'
SIM = 'posts/robotics/dynamics/differentiable-simulation/'
TRIGGER = '.blog-chapters-link'
DIALOG = '#blog-chapters'
INLINE = '.blog-mobile-toc'
AXE = '20c09fe157a8a34a30e241aaa1fcdade657734f08ab379ecfbeb7d45cc46e878'


def new_page(browser, mode='script'):
    page = browser.new_page(viewport={'width': 320, 'height': 700},
                            is_mobile=True, has_touch=True,
                            java_script_enabled=mode != 'native')
    page.set_default_timeout(12000)
    failures = []
    page.on('pageerror', lambda err: failures.append(str(err)))
    if mode == 'blocked':
        page.route('**/js/main*.js', lambda route: route.abort())
    if mode == 'no-dialog':
        page.add_init_script('HTMLDialogElement.prototype.showModal = undefined')
    return page, failures


def size(page, width, height, scale, theme='light'):
    page.set_viewport_size({'width': width, 'height': height})
    page.emulate_media(forced_colors='active' if theme == 'forced' else 'none')
    page.evaluate("""([z,theme])=>{
      const root=document.documentElement;
      root.classList.remove('dark','warm');
      if (['dark','warm'].includes(theme)) root.classList.add(theme);
      root.style.fontSize=z+'%';
    }""", [scale, theme])
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(110)


def snapshot(page):
    return page.evaluate("""()=>({
      scroll:Math.round(scrollY), href:location.href, length:history.length,
      inputs:[...document.querySelectorAll('article input')].map(x=>[x.value,x.checked]),
      details:[...document.querySelectorAll('article details')].map(x=>x.open)
    })""")


def inspect(page):
    return page.evaluate("""()=>{
      const dialog=document.querySelector('#blog-chapters');
      const native=document.querySelector('.blog-mobile-toc');
      const source=[...native.querySelectorAll('a')];
      const copy=[...dialog.querySelectorAll('a')];
      const panel=dialog.querySelector('.blog-chapters-list');
      const active=document.activeElement, r=active.getBoundingClientRect(), b=panel.getBoundingClientRect();
      const target=active.hash && document.getElementById(decodeURIComponent(active.hash.slice(1)));
      const ids=[...document.querySelectorAll('[id]')].map(e=>e.id);
      return {count:copy.length, reported:parseInt(native.querySelector('summary span').textContent,10),
        formulas:dialog.querySelectorAll('.katex').length, open:dialog.open,
        matching:copy.length===source.length && copy.every((a,i)=>a.href===source[i].href
          && a.innerHTML===source[i].innerHTML),
        unique:ids.length===new Set(ids).size,
        focus:!!target && active.matches('a[aria-current=location]') && panel.contains(active),
        visible:r.top>=b.top-1 && Math.min(b.height,r.height)<=b.bottom-r.top+1,
        visibleCount:copy.filter(e=>e.hasAttribute('aria-current')).length,hash:active.hash,
        overflow:[document.documentElement,dialog,panel,...copy].filter(e=>e.scrollWidth>e.clientWidth+1)
          .map(e=>[e.tagName,e.hash||e.id,e.scrollWidth,e.clientWidth]),
        small:[dialog.querySelector('button'),...copy].filter(e=>e.getBoundingClientRect().height<43.99).length};
    }""")


def check_visible(state, context):
    assert state['matching'] and state['unique'] and state['open'], (context, state)
    assert state['count'] == state['reported'] > 0, (context, state)
    assert state['focus'] and state['visibleCount'] == 1 and state['visible'], (context, state)
    assert not state['overflow'] and not state['small'], (context, state)


def position(page, selector):
    page.locator(selector).first.evaluate("e=>e.scrollIntoView({behavior:'instant',block:'start'})")
    page.wait_for_timeout(90)


def enhanced(browser, base, screens):
    page, errors = new_page(browser)
    count = 0
    layouts = [(320, 700, 100), (320, 640, 200), (390, 844, 100),
               (740, 310, 200), (768, 800, 100), (1279, 720, 200)]
    for path, anchor in ((APG, '#apg-ppo'), (SIM, '#event-time')):
        page.goto(urljoin(base, path) + anchor)
        trigger = page.get_by_role('link', name='本文目录', exact=True)
        modal = page.get_by_role('dialog', name='本文目录', exact=True)
        assert trigger.get_attribute('aria-haspopup') == 'dialog'
        assert trigger.get_attribute('aria-controls') == DIALOG[1:]
        for theme in ('light', 'dark', 'warm', 'forced'):
            for i, (width, height, zoom) in enumerate(layouts):
                size(page, width, height, zoom, theme)
                position(page, anchor)
                before = snapshot(page)
                key = f'{path.split("/")[-2]}-{theme}-{width}-{zoom}'
                rect = trigger.bounding_box()
                assert rect['width'] >= 44 and rect['height'] >= 44, key
                if i % 2 == 0:
                    trigger.tap()
                else:
                    trigger.focus()
                    page.keyboard.press('Enter')
                state = inspect(page)
                check_visible(state, key)
                assert state['hash'] == anchor and modal.is_visible(), (key, state)
                assert before == snapshot(page), key
                if screens and i in (0, 1, 3):
                    page.screenshot(path=screens / (key + '.png'))
                if i % 3 == 0:
                    page.keyboard.press('Escape')
                elif i % 3 == 1:
                    modal.get_by_role('button', name='关闭').tap()
                else:
                    page.touchscreen.tap(2, 4)
                modal.wait_for(state='hidden')
                assert trigger.evaluate('a=>document.activeElement===a'), key
                assert before == snapshot(page) and page.evaluate(
                    'getComputedStyle(document.documentElement).overflowY!=="hidden"'), key
                count += 1
    page.close()
    assert not errors, errors
    print(count, 'touch, large-text and keyboard layouts passed', flush=True)


def fallback(browser, base):
    for mode in ('native', 'blocked', 'no-dialog'):
        page, errors = new_page(browser, mode)
        for scale in (100, 200):
            page.goto(urljoin(base, APG) + '#apg-ppo')
            size(page, 320, 700, scale)
            trigger = page.locator(TRIGGER)
            assert not trigger.get_attribute('aria-haspopup')
            assert not trigger.get_attribute('aria-controls')
            if mode == 'no-dialog':
                page.locator('.hextra-hamburger-menu').tap()
                assert page.evaluate('document.getElementById("content").inert')
            trigger.tap()
            page.wait_for_url(re.compile('#TableOfContents$'))
            page.wait_for_timeout(100)
            assert not page.evaluate('document.getElementById("content").inert')
            assert page.locator(INLINE).evaluate("""d=>{
              const panel=d.querySelector('nav'),r=panel.getBoundingClientRect();
              return d.open && r.top>=document.querySelector('.hextra-nav-container').getBoundingClientRect().bottom
                && r.top<innerHeight-40 && panel.scrollWidth<=panel.clientWidth+1
                && [...panel.querySelectorAll('a')].every(a=>a.getBoundingClientRect().height>=43.99);
            }"""), (mode, scale)
            page.locator(INLINE+' a').first.tap()
            page.wait_for_url(re.compile('#worked-case$'))
            assert not page.locator(DIALOG).is_visible()
        page.close()
        assert not errors, errors
    print('6 native, blocked-script and unavailable-dialog layouts passed', flush=True)


def reflow_open_menu(browser, base):
    page, errors = new_page(browser)
    page.goto(urljoin(base, APG) + '#apg-ppo')
    size(page, 390, 844, 100)
    position(page, '#apg-ppo')
    page.locator(TRIGGER).press('Enter')
    before = snapshot(page)
    size(page, 740, 318, 200)
    state = inspect(page)
    check_visible(state, 'rotated')
    assert state['hash'] == '#apg-ppo'
    page.keyboard.press('Tab')
    for dims in ((320, 760, 200), (740, 318, 100), (390, 844, 100)):
        size(page, *dims)
        state = inspect(page)
        assert state['visible'] and state['hash'] == '#fixed-noise', (dims, state)
    # Leave keyboard focus on the same chapter but browse other links.
    panel = page.locator('.blog-chapters-list')
    box = panel.bounding_box()
    page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    page.mouse.wheel(0, -10000)
    page.wait_for_timeout(200)
    assert panel.evaluate('el=>el.scrollTop') <= 1
    size(page, 740, 318, 200)
    assert panel.evaluate('el=>el.scrollTop') <= 1
    assert inspect(page)['hash'] == '#fixed-noise'
    page.keyboard.press('Shift+Tab')
    size(page, 320, 700, 200)
    check_visible(inspect(page), 'keyboard resumed')
    page.keyboard.press('Escape')
    after = snapshot(page)
    for key in ('href', 'length', 'inputs', 'details'):
        assert before[key] == after[key], key
    page.close()
    assert not errors, errors
    print('Rotation, enlarged text, independent scrolling and keyboard return passed', flush=True)


def interaction(browser, base, axe):
    page, errors = new_page(browser)
    page.goto(urljoin(base, APG) + '?lab=force-loop&steps=6#apg-ppo')
    size(page, 390, 844, 100)
    position(page, '#apg-ppo')
    trigger = page.locator(TRIGGER)
    modal = page.locator(DIALOG)
    before = snapshot(page)
    trigger.tap()
    original = inspect(page)
    assert original['hash'] == '#apg-ppo'
    assert page.evaluate("""()=>{
      const modified=(a,key)=>{let taken;
        const probe=e=>{taken=e.defaultPrevented;e.preventDefault()};
        document.addEventListener('click',probe,{once:true});
        a.dispatchEvent(new MouseEvent('click',{bubbles:true,cancelable:true,[key]:true}));
        return taken;
      };
      return ['shiftKey','ctrlKey','altKey','metaKey'].every(mod=>
        !modified(document.activeElement,mod) && !modified(document.querySelector('.blog-chapters-link'),mod));
    }""")
    assert original == inspect(page)
    if axe:
        assert hashlib.sha256(axe.read_bytes()).hexdigest() == AXE
        page.add_script_tag(path=str(axe))
        results = page.evaluate("""async()=>{
          const r=await axe.run(document.getElementById('blog-chapters'));
          return ['violations','incomplete'].map(k=>r[k].map(v=>[v.id,v.nodes.slice(0,2).map(n=>n.target)]));
        }""")
        assert not results[0], results[0]
        print('axe-core manual review', results[1], flush=True)
    page.keyboard.press('Tab')
    page.keyboard.press('Enter')
    page.wait_for_url(re.compile('#fixed-noise$'))
    assert page.evaluate("""()=>{
      const h=document.activeElement;
      return h.id==='fixed-noise' && !document.getElementById('blog-chapters').open
        && h.getBoundingClientRect().top>=document.querySelector('.hextra-nav-container').offsetHeight;
    }""")
    page.go_back()
    page.wait_for_timeout(200)
    after = snapshot(page)
    assert before['href'] == after['href'] and abs(before['scroll']-after['scroll']) <= 1, (before, after)
    assert before['inputs'] == after['inputs']
    page.go_forward()
    page.wait_for_url(re.compile('#fixed-noise$'))
    page.wait_for_timeout(160)
    trigger.tap()
    assert inspect(page)['hash'] == '#fixed-noise'
    # Rapid selection then reopening must survive the prior queued hashchange.
    page.evaluate("""()=>{
      document.querySelector('#blog-chapters a[href="#apg-ppo"]').click();
      document.querySelector('.blog-chapters-link').click();
    }""")
    page.wait_for_timeout(150)
    assert inspect(page)['hash'] == '#apg-ppo'
    page.keyboard.press('Escape')
    menu = page.locator('.hextra-hamburger-menu')
    menu.tap()
    assert menu.get_attribute('aria-expanded') == 'true'
    trigger.tap()
    assert modal.is_visible() and menu.get_attribute('aria-expanded') == 'false'
    assert not page.evaluate('document.getElementById("content").inert')
    page.keyboard.press('Escape')
    size(page, 390, 844, 100, 'dark')
    position(page, '#apg-ppo')
    trigger.tap()
    before = snapshot(page)
    pdf = page.pdf(format='A4', print_background=True, tagged=True)
    text = subprocess.run(['pdftotext', '-', '-'], input=pdf, stdout=subprocess.PIPE,
                          check=True, timeout=30).stdout.decode()
    assert 'APG' in text and '本文目录' not in re.sub(r'\s+', '', text)
    page.wait_for_timeout(180)
    assert snapshot(page) == before and not modal.is_visible()
    assert trigger.evaluate('a=>document.activeElement===a')
    trigger.tap()
    size(page, 1280, 900, 100)
    assert not modal.is_visible() and not trigger.is_visible()
    assert page.locator('.hextra-toc').is_visible()
    for other in ['', 'posts/', 'experiments/two-second-cart/']:
        page.goto(urljoin(base, other))
        assert not page.locator(TRIGGER).count()
    page.close()
    assert not errors, errors
    print('history, modified clicks, reopening, drawer, PDF, resize and non-articles passed', flush=True)


def sweep(browser, base, root):
    page, errors = new_page(browser)
    total = count = formulas = 0
    for i, path in enumerate(sorted((root / 'posts').rglob('index.html'))):
        if 'blog-reading-guide' not in path.read_text():
            continue
        url = urljoin(base, quote(path.parent.relative_to(root).as_posix()) + '/')
        page.goto(url)
        page.evaluate('document.fonts.ready')
        # Vary the start point and find actual targets, including old span IDs.
        selected = page.locator(INLINE + ' a').evaluate_all("""(links,i)=>{
          const link=links[Math.floor((0.3+0.15*(i%4))*links.length)];
          const a=document.getElementById(decodeURIComponent(link.hash.slice(1)));
          const h=a.closest('h1,h2,h3,h4,h5,h6')||a;
          h.scrollIntoView({behavior:'instant'});
          return link.hash;
        }""", i)
        page.locator(TRIGGER).tap()
        info = inspect(page)
        check_visible(info, url)
        assert info['hash'] == selected, (url, selected, info)
        page.keyboard.press('Enter')
        assert page.evaluate("""()=>{
          const a=document.getElementById(decodeURIComponent(location.hash.slice(1)));
          return !document.querySelector('#blog-chapters').open
            && document.activeElement===(a.closest('h1,h2,h3,h4,h5,h6')||a);
        }"""), url
        total += 1
        count += info['count']
        formulas += info['formulas']
        if total % 20 == 0:
            print(total, 'articles checked', flush=True)
    page.close()
    assert total and formulas and not errors, errors
    print(total, 'articles,', count, 'links,', formulas, 'rendered formulas passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--screens', type=Path)
    parser.add_argument('--axe', type=Path)
    parser.add_argument('--all-articles', type=Path, help='Sweep only, using this Hugo output directory')
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
                  args=['--disable-gpu', '--renderer-process-limit=2'])
        if args.all_articles:
            sweep(browser, base, args.all_articles)
        else:
            enhanced(browser, base, args.screens)
            fallback(browser, base)
            reflow_open_menu(browser, base)
            interaction(browser, base, args.axe)
        browser.close()


if __name__ == '__main__':
    main()
