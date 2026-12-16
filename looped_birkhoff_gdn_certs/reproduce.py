"""Linux runner. All build products live outside the checkout."""

import ast
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODULE = 'LoopCertificates'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', LEAN_NUM_THREADS='1',
           LEAN_PATH='.', ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
           UBSAN_OPTIONS='halt_on_error=1')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(work, *command, cap=350):
    # wait4 reports this child's high-water mark in KiB on Linux.
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(command, cwd=work, env=ENV, stdout=log) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        output = log.read()
    print(' '.join(map(str, command)), f'({usage.ru_maxrss} KiB)', flush=True)
    if child.returncode:
        sys.stderr.buffer.write(output)
        raise subprocess.CalledProcessError(child.returncode, command)
    require(usage.ru_maxrss < cap * 1024, 'RSS limit exceeded')
    return output


def verify(work):
    for path in HERE.glob('*.py'):
        tree = ast.parse(path.read_bytes(), filename=path.name)
        require(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), path.name)
    records = []
    expected = (HERE / 'results.json').read_bytes()
    for i, flags in enumerate([('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error')]):
        report = work / f'results-{i}.json'
        records.append(run(work, sys.executable, *flags, HERE / 'verify.py', '--report', report))
        require(report.read_bytes() == expected, 'extended result mismatch')
    cc = os.environ.get('CC', 'cc')
    flags = ['-std=c11', '-pedantic', '-Wall', '-Wextra', '-Werror']
    run(work, cc, *flags, '-O3', HERE / 'verify.c', '-o', 'fast')
    records.append(run(work, './fast', '--bench'))
    run(work, cc, *flags, '-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
        '-fno-omit-frame-pointer', HERE / 'verify.c', '-o', 'sanitised')
    records.append(run(work, './sanitised'))
    require(len(set(records)) == 1, 'C/Python verification record mismatch')
    print(records[0].decode().strip())
    print('record SHA-256', sha256(records[0]).hexdigest())
    print('results SHA-256', sha256(expected).hexdigest())

    source = MODULE + '.lean'
    shutil.copyfile(HERE / source, work / source)
    shutil.copyfile(HERE / 'lean-toolchain', work / 'lean-toolchain')
    text = (work / source).read_text(encoding='utf-8')
    require(not re.search(r'\b(sorry|admit|axiom)\b', text), 'unchecked proof')
    require(all(name.startswith('Init.') for name in re.findall(r'^import (\S+)', text, re.M)),
            'unexpected import')
    names = re.findall(r'^theorem (\w+)', text, re.M)
    lines = run(work, 'lean', '-o', MODULE + '.olean', source, cap=250).decode().splitlines()
    clean = [f"'{MODULE}.{name}' does not depend on any axioms" for name in names]
    require(len(names) == 38 and sorted(lines) == sorted(clean), 'axiom audit failed')
    run(work, 'leanchecker', '--fresh', MODULE, cap=250)
    print(len(names), 'theorems, zero axioms')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        verify(Path(directory))
