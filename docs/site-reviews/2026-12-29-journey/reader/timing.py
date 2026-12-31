"""Make one independent, offline two-experiment lesson from a fresh Hugo build."""
from argparse import ArgumentParser
from pathlib import Path

from build_reader import APG, HERE, Course, replace_once, required


def make(public, target):
    course = Course(public, target.parent)
    page = course.page(APG)
    css = required(page, 'link[href*="/cart-feedback."]')['href']
    js = required(page, 'script[src*="/cart-lab."]')['src']
    html = (HERE/'timing.html').read_text(encoding='utf-8')
    for kind in ('force', 'period'):
        section = required(page, 'section.cart-'+kind)
        if kind == 'force':
            # Use the lesson's seventh-step question as a touch preset.
            button = required(section, '[data-preset="10"]')
            button['data-preset'] = button.string = '7'
            button['aria-label'] = '每秒 7 步'
        html = replace_once(html, '<!-- '+kind+' -->', str(section))
    html = replace_once(html, '/* lab styles */', course.css(css))
    code = course.path(js).read_text(encoding='utf-8')
    html = replace_once(html, '/* calculations */', code.replace('</script', '<\\/script'))
    with target.open('x', encoding='utf-8') as output:
        output.write(html)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('public', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    make(args.public, args.target)
