"""Require the intended failure for each separate edit under optimised Python."""

from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import sys

EDITS = (
    ("admission", "size - 1)//size", "size)//size", "ceiling"),
    ("admission", "horizon*growth", "0", "ceiling"),
    ("admission", "type(w) is int", "isinstance(w, int)", "boolean count"),
    ("admission", "require(pinned >= 0)", "require(True)", "negative pinned"),
    ("admission", "w <= capacity - pinned", "w <= capacity", "pinned head"),
    ("admission", "while used > capacity:", "while used >= capacity:", "free equality"),
    ("verify", "r = max(ready, ends[h])", "r = ready", "blocking recurrence"),
    ("verify", "max(r, x) + b", "r + b", "release oracle"),
    ("verify", "a+b+c, b+c, c", "a+b+c+1, b+c, c", "matrix"),
    ("verify", "range(i, n)", "range(i, i+1)", "outer loses"),
    ("verify", "bandwidth > bound", "bandwidth >= bound", "strict tie"),
    ("verify", "F(w)/slack", "2*F(w)/slack", "crossover"),
    ("verify", "middle = b if augment else 0", "middle = 0", "repair"),
    ("verify", "start <= t < end", "start <= t <= end", "half open"),
    ("verify", "99*len(xs)-1", "100*len(xs)-1", "rank"),
    ("verify", "length > limit", "length >= limit", "slack absorbs wait"),
    ("continuous", "a*a - b*b*d", "a*a + b*b*d", "root order"),
    ("continuous", "a+b*root", "a", "rational root"),
)


def main():
    root = Path(__file__).resolve().parent
    sources = {p: (root/(p+".py")).read_text(encoding="utf-8")
               for p in ("verify", "admission", "continuous")}
    with TemporaryDirectory(dir=root) as tmp:
        for module, old, new, reason in EDITS:
            if sources[module].count(old) != 1:
                raise ValueError("ambiguous edit " + old)
            for name, source in sources.items():
                variant = source.replace(old, new) if module == name else source
                (Path(tmp)/(name+".py")).write_text(variant, encoding="utf-8")
            trial = run([sys.executable, "-I", "-O", "-B", str(Path(tmp)/"verify.py"), "--controls"],
                        capture_output=True, text=True, timeout=10)
            if trial.returncode != 1 or not trial.stderr.rstrip().endswith("Failure: " + reason):
                raise RuntimeError(f"unexpected result for {old!r} {trial.stderr}")
    print(f"{len(EDITS)} source mutations rejected")


if __name__ == "__main__":
    main()
