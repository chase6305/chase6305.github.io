"""Follow local numbered illustrations on a private Hugo preview, including native Back."""
import argparse
import re
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

from check_mobile_chapters import size
from playwright.sync_api import sync_playwright

REFERENCES = r"""()=>{
  const links=[];
  const all=[...document.querySelectorAll('article .content a[href^="#"]')];
  for (const [index,a] of all.entries()) {
    const id=decodeURIComponent(a.hash.slice(1)), target=document.getElementById(id);
    const label=a.textContent.replace(/\s+/g,'');
    if(!/^图[0-9]+$/.test(label)||!target?.matches('figure.article-figure'))continue;
    links.push({index,id,label,number:target.querySelector('.article-figure__number')?.textContent.replace(/\s+/g,'')});
  }
  return links;
}"""


def check_link(page, item):
    link = page.locator('article .content a[href^="#"]').nth(item['index'])
    assert item['label'] == item['number'], item
    link.evaluate("""link=>{
      for(let p=link.parentElement;p;p=p.parentElement) if(p.matches('details'))p.open=true;
      link.scrollIntoView({block:'center',behavior:'instant'});
      link.focus({preventScroll:true});
    }""")
    assert link.evaluate('a=>a===document.activeElement'), item
    page.keyboard.press('Enter')
    page.wait_for_timeout(130)
    assert unquote(urlsplit(page.url).fragment) == item['id'], (page.url, item)
    state = page.evaluate("""id=>{
      const el=document.getElementById(id), img=el.querySelector('img');
      const rect=el.getBoundingClientRect(), css=getComputedStyle(el);
      return {top:rect.top, bottom:rect.bottom, width:rect.width,
        visible:el.matches(':target')&&el.checkVisibility()&&img.clientWidth>0,
        overflow:document.documentElement.scrollWidth>innerWidth+1,
        outline:css.outlineStyle==='solid' && parseFloat(css.outlineWidth)>=2};
    }""", item['id'])
    assert state['visible'] and state['outline'] and not state['overflow'], (item, state)
    assert 55 <= state['top'] <= page.viewport_size['height'] - 48, (item, state)
    page.go_back(wait_until='commit')
    page.wait_for_timeout(45)
    assert not urlsplit(page.url).fragment and link.is_visible(), (item, page.url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('public', type=Path)
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    pages = []
    for path in sorted((args.public / 'posts').rglob('index.html')):
        body = path.read_text(encoding='utf-8')
        if 'article-figure__number' in body and re.search(r'<a\b[^>]*href=["\x27]?#[^>]*>图\s*[0-9]+</a>', body):
            pages.append(quote(path.parent.relative_to(args.public).as_posix()) + '/')
    assert pages
    failures = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=args.chrome,
                                         args=['--disable-gpu', '--renderer-process-limit=2'])
        for scripts in (True, False):
            total = 0
            for path in pages:
                page = browser.new_page(java_script_enabled=scripts, reduced_motion='reduce')
                page.on('pageerror', lambda error: failures.append(str(error)))
                page.goto(urljoin(base, path), wait_until='load')
                references = page.evaluate(REFERENCES)
                for w, zoom, theme in [(320, 100, 'light'), (320, 200, 'dark'), (1440, 100, 'warm')]:
                    size(page, w, 850, zoom, theme)
                    for item in references:
                        try:
                            check_link(page, item)
                        except Exception:
                            print('Review:', path, w, zoom, theme, scripts, item, flush=True)
                            raise
                        total += 1
                page.close()
            assert total and not failures, failures
            print(len(pages), 'pages', total, 'keyboard jumps and returns, scripts', scripts, flush=True)
        browser.close()


if __name__ == '__main__':
    main()
