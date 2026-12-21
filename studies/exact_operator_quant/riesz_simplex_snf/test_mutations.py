"""Each one-line source corruption must trigger the intended mathematical check."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


CASES = (
    ("volume(t + sum(w))", "volume(t)", "clipped volume"),
    ("factorial(n) * prod(w))", "prod(w))", "clipped volume"),
    ("(u + 1) * m", "u * m", "clipped volume"),
    ("volume(t + 1)", "volume(t + 2)", "clipped volume"),
    ("bits = max(0, width - g)", "bits = max(0, width - g) + 1", "kernel enumeration"),
    ("minors // d", "minors", "Smith factors"),
    ("(1 + h * k) * u - h", "(1 + h * k) * u - h + 1", "right witness"),
    ("return ((2 ** bits - 1) * sum(aligned)).bit_length()",
     "return bits + max(exponents) - min(exponents)", "width minimality"),
    ("(b - a * k) << (4 - g)", "b << (4 - g)", "linear readout precision"),
    ("check(dot(w, x) <= budget", "check(dot(w, x) <= budget + 1", "surviving mutation accepted overflow"),
    ("natural(k) and k > 0", "k > 0", "surviving mutation fractional weight"),
    ("target + extra", "target + extra + int(name == \"matched\")", "equal width"),
)


def main():
    root = Path(__file__).resolve().parent
    (path,) = root.glob("verify_*.py")
    source = path.read_text(encoding="utf-8")
    with TemporaryDirectory(dir=root) as temp:
        script = Path(temp) / "mutant.py"
        for old, new, reason in CASES:
            if source.count(old) != 1:
                raise RuntimeError("mutation site changed " + old)
            script.write_text(source.replace(old, new), encoding="utf-8")
            result = subprocess.run([sys.executable, "-I", "-O", "-B", str(script)],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode != 1 or not result.stderr.strip().endswith("Rejected: " + reason):
                raise RuntimeError(f"unexpected outcome for {old!r} {result.stderr[-220:]}")
    print(f"{len(CASES)} source mutations rejected under optimisation")


if __name__ == "__main__":
    main()
