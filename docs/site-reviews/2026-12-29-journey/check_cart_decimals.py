"""Check the exact decimal, selection and line endings of every gain setting."""
from argparse import ArgumentParser
from decimal import Decimal
import subprocess
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from check_carry import APG, PRIMER

PROBE = r"""async ({root, size, spacing, expected}) => {
  document.documentElement.style.fontSize = size+'%';
  const box = document.querySelector(root);
  box.style.letterSpacing = spacing ? '0.12em' : '';
  box.style.wordSpacing = spacing ? '0.16em' : '';
  box.querySelectorAll('details').forEach(e=>e.open=true);
  const input = box.querySelector('#gain') || box.querySelector('input');
  await document.fonts.ready;
  const outputs = [...box.querySelectorAll('[data-loss],[data-paired-loss]')];
  const selection = getSelection();
  const range = document.createRange();
  let split = 0, inspected = 0;
  for (const [index, value] of expected.entries()) {
    input.value = index/200;
    input.dispatchEvent(new Event('input'));
    if (document.documentElement.scrollWidth>innerWidth+1) throw Error('Page overflow '+input.value);
    for (const node of outputs) {
      const bounds = node.getBoundingClientRect();
      range.selectNodeContents(node);
      selection.removeAllRanges();
      selection.addRange(range);
      if (!bounds.width || node.textContent !== value || node.innerText !== value ||
          selection.toString() !== value) throw Error('Decimal changed '+[index, value, node.innerText, selection.toString()]);
      const lines = new Map();
      for (const part of node.childNodes) {
        if (part.nodeType !== Node.TEXT_NODE) continue;
        for (let i=0;i<part.length;i++) {
          range.setStart(part, i); range.setEnd(part, i+1);
          const r = range.getBoundingClientRect();
          if (!r.width || r.left < bounds.left-1 || r.right > bounds.right+1)
            throw Error('Outside field '+[index, value, part.textContent]);
          lines.set(r.top, (lines.get(r.top)||'') + part.data[i]);
        }
      }
      const rows = [...lines.values()];
      if (rows.length>1) {
        split++;
        if (!rows[0].includes('.') || rows.at(-1).length<3 ||
            rows.slice(0,-1).some(line=>line.split('.').at(-1).length%3!==0))
          throw Error('Broken triplet '+[index,value,rows]);
      }
      inspected++;
    }
  }
  selection.removeAllRanges();
  return {inspected,split};
}"""


def print_decimals(page, root, count, expected):
    slider = page.locator('#gain' if count == 1 else '.cart-lab input[type=range]')
    page.evaluate("s=>document.querySelectorAll(s+' details').forEach(d=>d.open=true)",root)
    page.evaluate("Promise.all([...document.images].map(i=>{i.loading='eager';return i.decode()}))")
    for width,size,fmt in ((1440,100,'A4'),(320,200,'Letter')):
        page.set_viewport_size(dict(width=width,height=844))
        page.evaluate('z=>document.documentElement.style.fontSize=z+"%"',size)
        page.evaluate('document.fonts.ready')
        # The two settings on either side of 1 have equal nonzero losses.
        for i in (1,199,201,239):
            slider.fill(str(i/200))
            slider.focus()
            before = slider.input_value()
            paper = page.pdf(format=fmt,tagged=True,print_background=True)
            output = subprocess.check_output(['pdftotext','-raw','-','-'],input=paper,timeout=45).decode()
            pages = output.strip().split('\f')
            if count == 1:
                assert len(pages)==2, (root,fmt,before,len(pages))
            assert output.count(expected[i]) >= count, (root,fmt,before,expected[i],output.count(expected[i]))
            assert slider.input_value()==before
            assert slider.evaluate("e=>e===document.activeElement")
        print(root,fmt,'4 exact printed losses and focus passed',flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    args = parser.parse_args()
    base = args.base.rstrip('/') + '/'
    assert urlsplit(base).hostname in ('127.0.0.1', 'localhost', '::1')
    # The two-step final error is 3*(1-k)**2. Use exact arithmetic so that
    # rounded or dropped digits cannot pass an absolute tolerance test.
    expected = [format(Decimal('4.5') * (1-Decimal(i)/200)**4, 'f').rstrip('0').rstrip('.') or '0'
                for i in range(241)]
    archive = Path('content') / APG / 'gradient-lab.zip'
    with TemporaryDirectory() as tmp, ZipFile(archive) as z, sync_playwright() as pw:
        html = Path(z.extract('gradient-lab/first-steps.html', tmp))
        browser = pw.chromium.launch(executable_path=args.chrome,
                                     args=['--disable-gpu', '--renderer-process-limit=2'])
        for route, root, count in [(PRIMER,'.cart-primer',1), (APG,'.cart-lab',2),
                                    (html.as_uri(),'.cart-primer',1)]:
            page = browser.new_page(offline=route.startswith('file:'))
            page.goto(urljoin(base, route))
            page.wait_for_selector(root+' input', timeout=6000)
            for width, size, spacing in [(320,100,False),(320,200,False),(320,200,True),
                                          (390,200,True),(768,200,False),(1440,100,False)]:
                page.set_viewport_size({'width':width,'height':844})
                result = page.evaluate(PROBE, dict(root=root,size=size,spacing=spacing,expected=expected))
                assert result['inspected'] == count*len(expected)
                print(route.split('/')[-2] if not route.startswith('file:') else 'zip',
                      width, size, spacing, result, flush=True)
            print_decimals(page, root, count, expected)
            page.close()
        browser.close()


if __name__ == '__main__':
    main()
