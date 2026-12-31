"""Add the printed page numbers of the companion PDFs to the two-page guide."""
import re
import subprocess
from urllib.parse import unquote


def destinations(path):
    output = subprocess.check_output(["pdfinfo", "-dests", path], timeout=20).decode()
    found = {"": 1}
    for line in output.splitlines():
        row = re.fullmatch(r'\s*(\d+)\s+\[.*?\]\s+"([^"]+)"\s*', line)
        if row:
            number, fragment = int(row[1]), unquote(row[2])
            if found.setdefault(fragment, number) != number:
                raise ValueError(f"Ambiguous destination {fragment} in {path.name}")
    return found


def check_experiments(path, blocks):
    """Verify that the heading and final result of every lab share its target page."""
    if not blocks:
        return

    def compact(text):
        return re.sub(r"[\s\u200b\u2060\ufeff]", "", text.replace("−", "-"))

    numbers = destinations(path)
    raw = subprocess.check_output(["pdftotext", "-raw", path, "-"], timeout=45).decode()
    pages = [compact(page) for page in raw.split("\f")]
    for fragment, text in blocks:
        number = numbers[fragment]
        body = compact(text)
        # Use short excerpts because tables and hidden sliders change the
        # linear order of the text between the first and last line.
        if len(body) < 23 or body[:8] not in pages[number-1] or body[-15:] not in pages[number-1]:
            raise ValueError(f"Check {fragment} in {path.name}, page {number}: {body[:8]} … {body[-15:]}")


def annotate(page, folder, target, titles):
    entries = {}
    for slug, title in titles.items():
        if slug == "index":
            continue
        filename = slug + ".pdf"
        path = target / filename
        numbers = destinations(path if path.is_file() else folder / filename)
        entries[slug + ".html"] = {"title": title, "pages": numbers}
    return page.evaluate(r"""entries => {
        const lines = [[], []];
        function lookup(link) {
            const url = new URL(link.href);
            const book = entries[url.pathname.split('/').pop()];
            const page = book?.pages[decodeURIComponent(url.hash.slice(1))];
            if (!Number.isInteger(page)) throw Error('Missing printed destination for ' + link.href);
            return {book, page};
        }
        function label(link, full) {
            const {book, page} = lookup(link);
            const text = (full ? book.title + ' · ' : '') + '第 ' + page + ' 页';
            const stamp = document.createElement('strong');
            stamp.className = 'page';
            stamp.textContent = text;
            const row = link.closest('li');
            row.append(stamp);
            const words = [link.textContent];
            if (full) for (const also of row.querySelectorAll('p a')) {
                const dest = lookup(also);
                if (book === dest.book && page === dest.page) continue;
                const name = book === dest.book ? '' : dest.book.title + ' ';
                const hint = document.createElement('span');
                hint.textContent = '（' + name + '第 ' + dest.page + ' 页）';
                hint.className = 'next-page';
                also.after(hint);
                words.push(also.textContent, hint.textContent);
            }
            words.push(text);
            lines[full ? 0 : 1].push(words);
        }
        document.querySelectorAll('.rows h3 a').forEach(a => label(a, true));
        document.querySelectorAll('#experiments .jump').forEach(a => label(a, false));
        document.querySelector('#path-heading').textContent = '先挑一个问题';
        document.querySelector('#find').textContent = '按文章查找 19 个实验';
        document.querySelector('.locator > p').textContent =
            '按每篇正文右下角的页码查找。带题号的实验，可以在《六道练习》里换一组条件再算。';
        const note = document.createElement('p');
        note.textContent = '第一次读，先用《两秒小车》试试车速和增益。下面的页码指向各篇 PDF。想换参数，请打开同名网页。';
        document.querySelector('#path-heading').after(note);
        document.querySelector('main').replaceChildren(
            document.querySelector('#route'), document.querySelector('.locator'));
        return lines;
    }""", entries)


def check_references(path, lines):
    raw = subprocess.check_output(["pdftotext", "-raw", path, "-"], timeout=30).decode()
    output = ["".join(page.split()) for page in raw.strip().split("\f")]
    if len(output) != 2 or list(map(len, lines)) != [9, 19]:
        raise ValueError(f"Review the two-page guide: {len(output)} pages, {list(map(len, lines))} rows")
    for page, expected in zip(output, lines):
        for row in expected:
            for text in row:
                match = "".join(text.split())
                if match not in page:
                    raise ValueError(f"Missing or misordered entry: {text}")
                page = page.partition(match)[2]
