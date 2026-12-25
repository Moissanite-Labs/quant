"""Build the review copy in isolation. Requires TeX Live, qpdf and Poppler."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
PDF = 'PAPER_DRAFT.pdf'


def ascii_pdf(data):
    """Encode qpdf's flat, single-section output in lossless PDF ASCIIHex.

    Use the cross-reference table and declared byte counts, never sentinel
    searches inside compressed data. Reject any other layout.
    """
    start = int(data.rsplit(b'startxref\n', 1)[1].splitlines()[0])
    table, trailer = data[start:].split(b'trailer ', 1)
    lines = table.splitlines()
    if lines[0] != b'xref' or lines[1] != b'0 %d' % (len(lines)-2):
        raise ValueError('Expected a flat cross-reference table')
    offsets = [int(line[:10]) for line in lines[3:]] + [start]
    out = bytearray(data.splitlines()[0]+b'\n')
    pointers = [b'0000000000 65535 f \n']
    for number, (lo, hi) in enumerate(zip(offsets, offsets[1:]), 1):
        obj = data[lo:hi]
        if not obj.startswith(b'%d 0 obj\n' % number):
            raise ValueError('Unexpected object order')
        pointers.append(b'%010d 00000 n \n' % len(out))
        header, sep, payload = obj.partition(b'\nstream\n')
        if sep:
            match = re.search(rb'/Length (\d+)\b', header)
            if not match or header.count(b'/Filter /FlateDecode') != 1:
                raise ValueError('Unexpected stream type')
            size = int(match[1])
            if payload[size:].strip() != b'endstream\nendobj':
                raise ValueError('Stream length mismatch')
            encoded = b'\n'.join(payload[i:min(size, i+48)].hex().encode('ascii')
                                 for i in range(0, size, 48)) + b'>'
            header = header[:match.start(1)]+str(len(encoded)).encode()+header[match.end(1):]
            header = header.replace(b'/Filter /FlateDecode', b'/Filter [/ASCIIHexDecode /FlateDecode]')
            obj = header+sep+encoded+b'\nendstream\nendobj\n'
        out.extend(obj)
    xref = len(out)
    out.extend(b'xref\n0 %d\n' % len(pointers)+b''.join(pointers))
    out.extend(b'trailer '+trailer.split(b'startxref\n')[0])
    out.extend(b'startxref\n%d\n%%%%EOF\n' % xref)
    if not out.isascii() or b'\0' in out:
        raise ValueError('Non-ASCII object outside encoded streams')
    return out


def check_layout(folder):
    pages = ET.parse(folder/'words.xml').findall('.//{*}page')
    if not pages:
        raise ValueError('Empty document')
    for number, page in enumerate(pages, 1):
        width = float(page.get('width'))
        if abs(width - 595.276) > 0.1 or abs(float(page.get('height')) - 841.89) > 0.1:
            raise ValueError('Expected A4')
        words = page.findall('.//{*}word')
        left = min(float(w.get('xMin')) for w in words)
        right = max(float(w.get('xMax')) for w in words)
        edge = 23.5 * 72 / 25.4
        if min(left, width-right) < edge-0.15 or right-left < width-2*edge-3:
            raise ValueError(f'Page {number} has unexpected text bounds {left} to {right}')
        print(f'Page {number:2d}    {left:6.2f} to {right:6.2f} pt')
    aux = (folder/'PAPER_DRAFT.aux').read_text()
    cited = set(re.findall(r'\\citation\{([^}]+)\}', aux))
    entries = re.findall(r'\\bibcite\{([^}]+)\}', aux)
    if not cited or cited != set(entries) or len(cited) != len(entries):
        raise ValueError('Unresolved or duplicate citations')
    print(f'Checked {len(cited)} distinct citations')


def build(folder):
    env = dict(os.environ, SOURCE_DATE_EPOCH='1797379200', FORCE_SOURCE_DATE='1', TZ='UTC')

    def run(*args):
        proc = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=90)
        if proc.returncode:
            raise RuntimeError((proc.stdout+proc.stderr)[-2000:].decode(errors='replace'))
        return proc.stdout

    for name in ('PAPER_DRAFT.tex', 'REFERENCES.bib'):
        shutil.copyfile(ROOT/name, folder/name)
    for i in range(3):
        run('pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error',
            '-file-line-error', 'PAPER_DRAFT.tex')
        if i == 0:
            run('bibtex', 'PAPER_DRAFT')
    log = (folder/'PAPER_DRAFT.log').read_text()
    if re.search(r'undefined|multiply defined|rerun to get|overfull \\[hv]box|missing character|fatal error',
                 log, re.I):
        raise ValueError('Review TeX output\n'+log[-1600:])
    run('qpdf', '--object-streams=disable', '--stream-data=preserve',
        '--deterministic-id', PDF, 'flat.pdf')
    result = folder/'review.pdf'
    result.write_bytes(ascii_pdf((folder/'flat.pdf').read_bytes()))
    run('qpdf', '--check', result.name)
    for cmd, flag in [('pdftotext', '-layout'), ('pdfinfo', '-url')]:
        def inspect(name):
            args = [cmd, flag, name]
            if cmd == 'pdftotext':
                args.append('-')
            return run(*args)
        original = inspect(PDF)
        if original != inspect(result.name) or b'??' in original:
            raise ValueError('Review text, citations or links')
    run('pdftotext', '-bbox', result.name, 'words.xml')
    check_layout(folder)
    shutil.copyfile(result, ROOT/PDF)


if __name__ == '__main__':
    with TemporaryDirectory() as work:
        build(Path(work))
