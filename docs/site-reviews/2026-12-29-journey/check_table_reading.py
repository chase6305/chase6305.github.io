"""Exercise article tables serially, including a real horizontal key press."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

from playwright.sync_api import sync_playwright

SELECTOR = 'article .content table:is(.table-numeric,.table-compact,.table-readable,:has(time,.table-term))'
MEASURE = r"""(tables, [scripts, printing])=>tables.map((t,i)=>{
  const cells=[...t.querySelectorAll('th,td')], errors=[];
  const numeric=t.classList.contains('table-numeric');
  const wide=t.scrollWidth>t.clientWidth, screen=t.getBoundingClientRect();
  if (!t.clientWidth || screen.left<-1 || screen.right>innerWidth+1) errors.push('table bounds');
  if (printing && t.scrollWidth>t.clientWidth+1) errors.push('page width');
  if (!printing && wide && t.tabIndex!==0) errors.push('missing keyboard entry');
  if (!printing && scripts && !wide && t.hasAttribute('tabindex')) errors.push('unneeded keyboard entry');
  const hint=t.previousElementSibling?.matches('.blog-table-scroll-hint') && t.previousElementSibling;
  const visible=Boolean(hint && hint.getClientRects().length);
  if (visible!==(!printing && scripts && wide)) errors.push('wrong hint visibility');
  if (visible && (hint.scrollWidth>hint.clientWidth+1 || hint.getAttribute('aria-hidden')!=='true'))
    errors.push('clipped or repeated hint');
  const reference='blog-table-scroll-help';
  const described=(t.getAttribute('aria-describedby')||'').split(/\s+/).includes(reference);
  if (!printing && (described!==visible || (described && !document.getElementById(reference))))
    errors.push('wrong scroll description');
  const over=[], narrow=[];
  for (let n=0;n<cells.length;n++) {
    const cell=cells[n], css=getComputedStyle(cell), r=cell.getBoundingClientRect();
    if (r.width+1<parseFloat(css.minWidth) || !cell.clientWidth || cell.scrollWidth>cell.clientWidth+2) over.push(n);
    if (numeric && !printing && cell.tagName==='TD' && css.whiteSpace!=='nowrap') errors.push('split value');
    if (printing) continue;
    // Look at the text's line boxes. A cell may wrap while the date or
    // model name inside it should still fit on a single line.
    for (const name of cell.querySelectorAll('time,.table-term')) {
      const range=document.createRange();
      range.selectNodeContents(name);
      const lines=[...range.getClientRects()].filter(r=>r.width>0 && r.height>0);
      if (!lines.length || lines.at(-1).top>=lines[0].bottom-1)
        errors.push('split or missing label '+name.textContent);
    }
    // Flag real near-vertical CJK runs for inspection. Ignore tall cells with
    // large amounts of prose, images or short two-line labels.
    const value=cell.innerText.replace(/\s+/g,'');
    const han=(value.match(/\p{Script=Han}/gu)||[]).length;
    if (han<4 || cell.querySelector('.katex,img,svg')) continue;
    const range=document.createRange();range.selectNodeContents(cell);
    const line=parseFloat(css.lineHeight);
    const lines=Math.ceil((range.getBoundingClientRect().height-1)/line);
    if (lines>=4 && value.length/lines<2.5) narrow.push(n);
  }
  if (over.length) errors.push('cell bounds '+over.join(','));
  return {i,style:t.className,columns:t.rows[0].cells.length,cells:cells.length,
    width:t.clientWidth,content:t.scrollWidth,wide,errors,narrow};
})"""


def exercise_key(page, table, scripts):
    table.evaluate("""e=>{
      e.scrollLeft=0;
      e.scrollIntoView({block:'center',behavior:'instant'});
      e.focus({preventScroll:true});
    }""")
    if scripts:
        page.wait_for_function("""t=>t.previousElementSibling.dataset.direction==='right'""",
                               arg=table.element_handle(), timeout=2000)
    page.keyboard.press('ArrowRight')
    moved = False
    for _ in range(10):
        page.wait_for_timeout(42)
        if table.evaluate('t=>t===document.activeElement && t.scrollLeft>0'):
            moved = True
            break
    # Reach the far edge without losing the row to the document scroller.
    edge = table.evaluate("""e=>{
      e.scrollLeft=e.scrollWidth;
      const after=e.rows[0].cells[e.rows[0].cells.length-1].getBoundingClientRect();
      return after.right<=e.getBoundingClientRect().right+2 && scrollX===0;
    }""")
    if scripts:
        page.wait_for_function("""t=>t.previousElementSibling.dataset.direction==='left'""",
                               arg=table.element_handle(), timeout=2000)
    table.evaluate("t=>{t.blur(); t.scrollLeft=0}")
    return moved and edge


def scan(browser, scripts, files, base, root, out, text_only, all_tables):
    selector = 'article .content table' if all_tables else SELECTOR
    counts = Counter()
    errors = []
    review = []
    page = None
    for index, path in enumerate(files):
        # Release renderer caches between small sets of long, formula-heavy posts.
        if index % 3 == 0:
            if page:
                page.close()
            page = browser.new_page(viewport={'width':320,'height':844},
                                    java_script_enabled=scripts, reduced_motion='reduce')
            page.set_default_timeout(15000)
            page.on('pageerror', lambda e: errors.append(['pageerror', str(e)]))
        route = path.parent.relative_to(root).as_posix() + '/'
        page.goto(urljoin(base, quote(route)))
        page.evaluate("""()=>{
          for(const d of document.querySelectorAll('article details:not(.blog-mobile-toc)')) d.open=true;
        }""")
        count = page.locator(selector).count()
        if not count:
            continue
        if text_only:
            assert not page.locator(selector).locator('img,picture').count(), route
        if all_tables:
            page.evaluate("""() => {
              const style=document.createElement('style');
              style.textContent=`
                @media screen {
                  html.wide-spacing main :is(p,li,dt,dd,summary,button,label,th,td) {
                    letter-spacing:.12em; word-spacing:.16em; line-height:1.5;
                  }
                }`;
              document.head.append(style);
            }""")
        counts['articles'] += 1
        counts['tables'] += count
        for width, zoom, print_view in ((320,100,False),(320,200,False),(716,100,True)):
            page.set_viewport_size({'width':width, 'height':844})
            page.evaluate("""z=>{
              document.documentElement.style.fontSize=z+'%';
              document.documentElement.classList.toggle('wide-spacing', z===200);
            }""", zoom)
            page.emulate_media(media='print' if print_view else 'screen')
            page.evaluate('document.documentElement.getBoundingClientRect();document.fonts.ready')
            if scripts:
                # Allow ResizeObserver and the following batched DOM write.
                page.evaluate("""async () => {
                  for (let i=0;i<3;i++) await new Promise(requestAnimationFrame);
                }""")
            else:
                page.wait_for_timeout(140)
            if not print_view:
                size = page.evaluate('parseFloat(getComputedStyle(document.documentElement).fontSize)')
                assert size == 16*zoom/100, (route, size, zoom)
            tables = page.locator(selector)
            rows = tables.evaluate_all(MEASURE, [scripts, print_view])
            assert len(rows) == count
            if page.evaluate('document.documentElement.scrollWidth>innerWidth+1'):
                errors.append([route, width, zoom, 'document overflow'])
            for row in rows:
                if not print_view and row['wide']:
                    if not exercise_key(page, tables.nth(row['i']), scripts):
                        row['errors'].append('ArrowRight or right edge')
                    counts['key presses'] += 1
                counts['layouts'] += 1
                if row['errors']:
                    errors.append([route, width, zoom, row])
                if row['narrow']:
                    review.append([route, width, zoom, row])
            if out:
                with out.open('a') as f:
                    print(json.dumps([scripts, route, width, zoom, rows], ensure_ascii=False), file=f)
        page.emulate_media(media='screen')
        page.set_viewport_size({'width':320, 'height':844})
        if counts['articles'] % 20 == 0:
            print('scripts', scripts, counts, 'errors', len(errors), flush=True)
    page.close()
    print('scripts', scripts, counts, 'manual review', len(review), review[:2], flush=True)
    assert counts['key presses'] and not errors, (len(errors), errors[:5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('public', type=Path)
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--out', type=Path, help='optional new JSON Lines file')
    parser.add_argument('--text-only', action='store_true',
                        help='skip unrelated images for text-table checks on memory-limited hosts')
    parser.add_argument('--mode', choices=('both','native','enhanced'), default='both')
    parser.add_argument('--part', metavar='I/N', default='1/1',
                        help='process one of N disjoint batches, numbered from 1')
    parser.add_argument('--all-tables', action='store_true',
                        help='include unmarked tables and widen text spacing at 200%%')
    args = parser.parse_args()
    if not re.fullmatch(r'[1-9][0-9]*/[1-9][0-9]*', args.part):
        parser.error('--part expects positive integers I/N')
    part, total = map(int, args.part.split('/'))
    if part > total:
        parser.error('--part expects I <= N')
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    if args.out:
        args.out.touch(exist_ok=False)
    marked = re.compile(r'<table\b[^>]*\btable-(?:numeric|compact|readable)\b|<time>|\btable-term\b')
    files = []
    for path in sorted((args.public / 'posts').rglob('index.html')):
        html = path.read_text()
        if 'blog-reading-guide' in html and (args.all_tables or marked.search(html)) and '<table' in html:
            files.append(path)
    files = files[part - 1::total]
    if not files:
        parser.error('no articles with matching tables in this batch')
    with sync_playwright() as driver:
        flags = ['--disable-gpu', '--renderer-process-limit=2']
        if args.text_only:
            flags.append('--blink-settings=imagesEnabled=false')
        browser = driver.chromium.launch(executable_path=args.chrome, args=flags)
        modes = [True, False] if args.mode == 'both' else [args.mode == 'enhanced']
        for scripts in modes:
            scan(browser, scripts, files, base, args.public, args.out, args.text_only, args.all_tables)
        browser.close()


if __name__ == '__main__':
    main()
