"""Give each long article one printable, linked contents page.

The first render gives us the actual Chrome PDF destinations after pagination.
Only the numbers in fixed-width columns change for the final render.
"""
import re
import subprocess
import unicodedata
from xml.etree import ElementTree

from guide_pages import destinations


INSERT = r"""async () => {
  const article = document.querySelector('article');
  const headings = [...article.querySelectorAll('.content :is(h2,h3)[data-hextra-search-id]')];
  if (!headings.length) throw Error('No chapters');
  const add = (parent, tag, text) => {
    const node=document.createElement(tag);
    if (text) node.textContent=text;
    parent.append(node);
    return node;
  };
  const contents=document.createElement('nav');
  contents.className='paper-toc';
  contents.setAttribute('aria-label','章节目录');
  article.before(contents);
  const intro=add(contents,'header');
  add(intro,'div','小车实验室　/　章节目录');
  add(intro,'strong',article.querySelector('h1').innerText.trim());
  add(intro,'p','正文从第 2 页开始。点击标题跳转。实验显示默认值，换参数请打开同名网页。');
  const columns=add(contents,'div');
  const left=add(columns,'ol'),right=add(columns,'ol');
  const entries=headings.map((heading,i)=>{
    const id='paper-chapter-'+(i+1);
    if (document.getElementById(id)) throw Error('Duplicate PDF destination');
    const copy=heading.cloneNode(true);
    copy.querySelectorAll('.subheading-anchor, [aria-hidden=true]').forEach(e=>e.remove());
    const text=copy.textContent.trim();
    if (!text) throw Error('Empty chapter title');
    const anchor=document.createElement('span');
    anchor.style.cssText='position:absolute;width:1px;height:1px;pointer-events:none';
    anchor.id=id;
    heading.prepend(anchor);
    const row=add(left,'li');
    row.className=heading.localName==='h2'?'chapter':'topic';
    const link=add(row,'a');
    link.setAttribute('href','#'+id);
    add(link,'span',text);
    add(link,'b','00');
    return {text,id};
  });
  await document.fonts.ready;
  // Find a balanced break without separating a main chapter from its topics.
  const rows=[...left.children];
  let best=Infinity, cut;
  for(let i=1;i<rows.length;i++){
    if(!rows[i].classList.contains('chapter'))continue;
    left.replaceChildren(...rows.slice(0,i));
    right.replaceChildren(...rows.slice(i));
    const tallest=Math.max(left.offsetHeight,right.offsetHeight);
    if(tallest<best){best=tallest;cut=i}
  }
  if(!cut) throw Error('Need at least two chapters');
  left.replaceChildren(...rows.slice(0,cut));
  right.replaceChildren(...rows.slice(cut));
  const labs=add(contents,'section');
  add(labs,'strong','随文实验');
  const list=add(labs,'ul');
  const links=[...article.querySelectorAll('#article-experiments a[href^="#try-"]')];
  if (links.length!==article.querySelectorAll('div.blog-experiment').length)
    throw Error('Mismatch in experiment navigation');
  for(const original of links){
    const id=original.hash.slice(1);
    const text=original.querySelector('strong').textContent.trim();
    const link=add(add(list,'li'),'a');
    link.setAttribute('href',original.hash);
    add(link,'span',text);
    add(link,'b','00');
    entries.push({text,id});
  }
  return entries;
}"""


def fill(page, path, entries):
    numbers=destinations(path)
    for entry in entries:
        entry['number']=numbers[entry['id']]
    page.evaluate("""entries=>{
      for(const {id,number} of entries){
        const node=document.querySelector('.paper-toc a[href="#'+id+'"] b');
        node.textContent=number;
        if(node.scrollWidth>node.clientWidth+1)throw Error('Page number clipped: '+id);
      }
    }""",entries)


def check_links(path, entries):
    """Independently read the PDF links on page one, including wrapped titles."""
    radicals = str.maketrans("⻢⻋⻓⻆⻔", "马车长角门")

    def normalize(text):
        # Poppler's XML output can use compatibility forms for CJK radicals.
        return ''.join(unicodedata.normalize('NFKC', text).translate(radicals).split())

    data = subprocess.check_output(
        ['pdftohtml', '-xml', '-i', '-f', '1', '-l', '1', '-stdout', path],
        timeout=30)
    parts = iter(ElementTree.fromstring(data).iter('a'))
    for entry in entries:
        expected = normalize(entry['text']) + str(entry['number'])
        label = ''
        while len(label) < len(expected):
            link = next(parts, None)
            if link is None or link.get('href') != f"{path.stem}.html#{entry['number']}":
                raise ValueError(f"Review the PDF link for {entry} in {path.name}")
            label += normalize(''.join(link.itertext()))
        if label != expected:
            raise ValueError(f"Review the linked text for {entry} in {path.name}: {label}")
    if next(parts, None) is not None:
        raise ValueError(f"Unexpected links on the first page of {path.name}")


def check(path, entries):
    numbers=destinations(path)
    raw=subprocess.check_output(['pdftotext','-raw',path,'-'],timeout=45).decode()
    pages=[re.sub(r'[\s\u200b\u2060\ufeff]', '', p) for p in raw.strip().split('\f')]
    if '章节目录' not in pages[0] or '读前提示' not in pages[1]:
        raise ValueError(f"Check first two pages in {path}")
    for entry in entries:
        key=entry['id']
        title=''.join(entry['text'].split())
        n=entry['number']
        if not (2 <= n <= len(pages) and numbers[key]==n and
                title+str(n) in pages[0] and
                (key.startswith('try-') or title in pages[n-1])):
            raise ValueError(f"Review chapter in {path.name}: {entry}")
    check_links(path, entries)
    print(f'{path.stem}: {len(entries)} printed chapter and experiment labels and destinations matched',flush=True)


def check_saved(page, path):
    """Rebuild the expected contents from the unmodified HTML before packaging."""
    entries = page.evaluate("""() => {
      const rows = [];
      for (const heading of document.querySelectorAll('.content [data-hextra-search-id]')) {
        if (!heading.matches('h2,h3')) continue;
        const title = heading.cloneNode(true);
        title.querySelectorAll('[aria-hidden=true], .subheading-anchor').forEach(el => el.remove());
        rows.push({id: 'paper-chapter-' + (rows.length + 1), text: title.textContent.trim()});
      }
      for (const item of document.querySelectorAll('#article-experiments a[href^="#try-"]')) {
        rows.push({id: item.hash.slice(1), text: item.querySelector('strong').textContent.trim()});
      }
      return rows;
    }""")
    numbers = destinations(path)
    expected = {row['id'] for row in entries}
    actual = {key for key in numbers if key.startswith(('paper-chapter-', 'try-'))}
    if not entries or len(expected) != len(entries) or actual != expected:
        raise ValueError(f"Review HTML and PDF chapter lists in {path.name}: {actual ^ expected}")
    for row in entries:
        row['number'] = numbers[row['id']]
    check(path, entries)
