"""Test the actual zipped primer in Chrome with the network disabled."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import math
import re
import subprocess
from playwright.sync_api import sync_playwright


def check_math(page):
    # The HTML computes each second separately. Compare with closed forms
    # for the endpoints and the remaining error after two decisions.
    fields = page.evaluate("""() => {
      const series = [];
      for (const input of document.querySelectorAll('input')) {
        const box = input.closest('aside');
        const number = name => Number(box.querySelector('[data-'+name+']').textContent);
        const count = Math.round((+input.max - +input.min)/+input.step);
        const fields = input.id==='speed' ? ['hold','reset','sensor'] : ['end','error','loss','intermediate','final'];
        for(let i=0;i<=count;i++){
          input.value = +input.min + i*+input.step;
          input.dispatchEvent(new Event('input'));
          series.push([input.id,input.valueAsNumber,...fields.map(number)]);
        }
      }
      return series;
    }""")
    assert len(fields) == 392
    for key, u, *actual in fields:
        if key == 'speed':
            expected = (2*u, 1+u, 1.5+u/2)
        else:
            expected = (3*u*(2-u), 3*(1-u)**2, 4.5*(1-u)**4, 1.5*(1+u), 3-3*(1-u)**2)
        for got, target in zip(actual, expected):
            assert math.isclose(got, target, abs_tol=1e-11), (key, u, got, target)


def check_paper(page, scripts):
    pdf = page.pdf(format='A4', prefer_css_page_size=True, tagged=True, print_background=True)
    output = subprocess.check_output(['pdftotext', '-layout', '-', '-'], input=pdf)
    pages = [re.sub(r'\s+', '', t) for t in output.decode().strip().split('\f')]
    assert len(pages) == 2, len(pages)
    assert ('甲跑得最远，也正好到线' if scripts else '甲跑得最远，也离目标最近') in pages[0]
    assert ('后移42厘米' if scripts else '再前移1.47厘米') in pages[1]
    assert '甲车刚好到线' in pages[0] and '0.226875' in pages[1]
    assert ('起步速度为每秒1.5米' if scripts else '起步速度为每秒1.1米') in pages[0]
    assert ('比例为1.2' if scripts else '比例为0.51') in pages[1]


def check_page(browser, file, scripts):
    errors = []
    page = browser.new_page(java_script_enabled=scripts, offline=True, has_touch=True)
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda r: errors.append(r.url) if r.url.startswith('http') else None)
    page.set_default_timeout(5000)
    page.goto(file.as_uri())
    page.evaluate('document.fonts.ready')
    assert page.get_by_role('banner').get_by_role('heading', level=1).inner_text() == '两秒小车'
    assert page.get_by_role('main').count() == 1
    assert page.evaluate('document.images.length===2 && [...document.images].every(i=>i.naturalWidth>0)')
    assert page.locator('#speed').is_visible() == scripts
    assert page.locator('#gain').is_visible() == scripts
    assert page.locator('[data-sensor]').inner_text() == '2.05'
    assert page.locator('[data-end]').inner_text() == '2.2797'
    assert page.locator('[data-early]').text_content() == '前移 1.5 厘米'
    assert page.locator('[data-late]').text_content() == '再前移 1.47 厘米'
    if scripts:
        check_math(page)
    for width in (320,390,768,1440):
        page.set_viewport_size({'width': width, 'height': 844})
        for size in (100,200):
            page.evaluate("n => document.documentElement.style.fontSize = n + '%'", size)
            if scripts:
                for button in page.locator('button').all():
                    button.tap()
                    assert button.get_attribute('aria-pressed') == 'true'
                    assert button.bounding_box()['height'] >= 44
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    page.evaluate('document.documentElement.style.fontSize="100%"')
    if scripts:
        page.locator('#speed').press('Home')
        page.keyboard.press('Tab')
        page.keyboard.press('Enter')
        assert page.locator('#speed').input_value() == '1'
        page.locator('[value="1.5"][type="button"]').click()
        assert page.locator('[data-sensor]').inner_text() == '2.25'
        assert page.locator('[data-second]').inner_text() == '往回走 0.72 米'
    page.locator('summary').first.press('Enter')
    assert page.locator('details[open]').count() == 1
    check_paper(page, scripts)
    assert page.locator('details[open]').count() == 1
    if scripts:
        assert page.locator('#gain').input_value() == '1.2'
    page.locator('a[href="comparison.html"]').click()
    page.wait_for_url(file.with_name('comparison.html').as_uri())
    assert page.locator('#ratio').inner_text().startswith('+1')
    assert not errors, errors
    page.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--archive', type=Path, default=Path(
        'content/posts/robotics/dynamics/analytic-policy-gradient/gradient-lab.zip'))
    args = parser.parse_args()
    with TemporaryDirectory() as work, ZipFile(args.archive) as archive, sync_playwright() as pw:
        for name in ('first-steps.html', 'comparison.html'):
            archive.extract('gradient-lab/' + name, work)
        browser = pw.chromium.launch(executable_path=args.chrome,
                                     args=['--disable-gpu', '--renderer-process-limit=2'])
        for scripts in (True, False):
            check_page(browser, Path(work)/'gradient-lab/first-steps.html', scripts)
        browser.close()
    print('392 settings, 16 layouts, 72 touch presets, 2 offline PDFs and comparison links passed')


if __name__ == '__main__':
    main()
