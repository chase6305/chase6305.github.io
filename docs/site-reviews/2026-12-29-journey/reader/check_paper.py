"""Check actual ink in the four margins of each reader PDF, one page at a time."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess


def check(path):
    info = subprocess.check_output(['pdfinfo', path], timeout=25).decode()
    count = int(re.search(r'^Pages:\s+(\d+)',info,re.M)[1])
    assert '(A4)' in info and re.search(r'Tagged:\s+yes', info)
    # At 72 dpi one sample is approximately one PDF point. Text extraction
    # boxes can contain generous CJK font ascenders. Measure painted pixels.
    margins = []
    for page in range(1,count+1):
        out = subprocess.check_output(
            ['pdftoppm','-gray','-r','72','-singlefile','-f',str(page),'-l',str(page),path], timeout=45)
        kind, size, maximum, body = out.split(b'\n',3)
        width,height = map(int,size.split())
        assert kind==b'P5' and maximum==b'255' and len(body)==width*height
        ink = body.translate(bytes(1 if value<220 else 0 for value in range(256)))
        rows = [ink[i:i+width] for i in range(0,len(ink),width)]
        # A running footer on a blank page is still a blank body.
        if not any(b'\1' in row for row in rows[35:-50]):
            raise ValueError(f'No body on {path.name} page {page}')
        left = min(row.index(1) for row in rows if b'\1' in row)
        right = width-1-max(row.rindex(1) for row in rows if b'\1' in row)
        top,bottom = ink.index(1)//width, (len(ink)-1-ink.rindex(1))//width
        margins.append((left,top,right,bottom))
        if min(left,top,right)<32 or bottom<12:
            raise ValueError(f'Review ink at the edge of {path.name} page {page}: {margins[-1]}')
    print(path.name,count,'pages, minimum left/top/right/bottom in points:',tuple(map(min,zip(*margins))),flush=True)
    return count


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    folder=parser.parse_args().directory.resolve()
    files=sorted(folder.glob('*.pdf'))
    if len(files)!=7:
        parser.error('Expected the seven reader PDFs')
    print(sum(map(check,files)),'pages checked')
