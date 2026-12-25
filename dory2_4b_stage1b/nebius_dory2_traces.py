# SPDX-License-Identifier: Apache-2.0
"""Offline by default. One sequential request per reservation, no redirects or retries."""

import argparse
import http.client
import json
import os
import sqlite3
import sys
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import SNAPSHOT as BASE, STAGE1A_DIR as STAGE, TEACHER_MODEL as MODEL
DOMAINS = ("math", "code", "ifbench", "tool", "long")
# Integer units of $0.0000001. No discounts or speculative credit for failures.
CAP, IN_MAX, OUT_MAX = 20_000_000, 32768, 512
RESERVE = IN_MAX + 3 * OUT_MAX
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "active": {"type": "boolean"},
                    "cursor": {"type": ["string", "null"]},
                },
                "required": ["id", "active", "cursor"],
            },
        },
    }
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def task(domain, i):
    a, b, c = 21 + i, 7 + i % 17, 3 + i % 11
    if domain == "math":
        return (
            f"Compute ({a} + {b}) * {c}. Show two lines, A + B = S then S * C = P. "
            "Replace all letters with numbers. No other text.",
            f"{a} + {b} = {a + b}\n{a + b} * {c} = {(a + b) * c}",
        )
    if domain == "code":
        lang, fn = [
            ("Python", "def f(x): return x + C"),
            ("C", "int f(int x) { return x + C; }"),
            ("CUDA", "__device__ int f(int x) { return x + C; }"),
        ][i % 3]
        return (
            f"Write a {lang} function adding {a} to x for 0 <= x <= 100. "
            f"Output exactly the following signature and body with C replaced by the constant, no fences. {fn}",
            fn.replace("C", str(a)),
        )
    if domain == "ifbench":
        return (
            f"Output only three lines. Count down from {a} by two. Prefix each number with ITEM- "
            "and end each line with a single exclamation mark.",
            "\n".join(f"ITEM-{a - 2 * j}!" for j in range(3)),
        )
    if domain == "tool":
        return (
            f"Search for {'active' if i % 2 else 'inactive'} record {a} with a null cursor.",
            {"id": a, "active": bool(i % 2), "cursor": None},
        )
    require(domain == "long", "unknown domain")
    rows = [
        f"Report {j} has been filed for ordinary review.\n"
        for j in range(460 + 65 * (i % 4))
    ]
    rows.insert((73 * i + 49) % len(rows), f"URGENT report RED covers {a} cases.\n")
    rows.insert((113 * i + 319) % len(rows), f"URGENT report BLUE covers {b} cases.\n")
    return (
        "".join(rows)
        + "Summarize the urgent reports only. Use exactly RED=N BLUE=N TOTAL=N "
        "with counts and their sum.",
        f"RED={a} BLUE={b} TOTAL={a + b}",
    )


def prompt(domain, i):
    user, expected = task(domain, i)
    if domain == "tool":
        user += " Return only JSON arguments for search(id: integer, active: boolean, cursor: string or null)."
    require(len(user.encode()) + 512 <= IN_MAX, "input exceeds conservative envelope")
    return user


def build(domain, i, answer, tok, template, source="offline-fixture"):
    user, expected = task(domain, i)
    assistant = {"role": "assistant", "content": ""}
    tools = []
    if domain == "tool":
        actual = json.loads(answer)
        require(
            json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "tool mismatch",
        )
        assistant["tool_calls"] = [
            {"type": "function", "function": {"name": "search", "arguments": expected}}
        ]
        tools = TOOLS
    else:
        require(answer.strip() == expected, "witness mismatch")
        assistant["content"] = answer.strip()
    messages = [{"role": "user", "content": user}, assistant]
    text = template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    marker = "<|im_start|>assistant\n"
    require(
        text.count(marker) == 1 and text.endswith("<|im_end|>\n"), "bad chat delimiters"
    )
    split = text.index(marker) + len(marker)
    enc = tok.encode(text, add_special_tokens=False)
    start = next(j for j, (left, right) in enumerate(enc.offsets) if left >= split)
    stop = max(j for j, t in enumerate(enc.ids) if t == 11) + 1
    require(
        enc.offsets[start][0] == split and stop - start >= 5 and stop <= 8192,
        "invalid supervision",
    )
    if domain == "long":
        require(start >= 4096, "short retrieval window")
    if tools:
        require(
            "\nnull\n" in text and ("\ntrue\n" if i % 2 else "\nfalse\n") in text,
            "tool JSON types lost",
        )
    return dict(
        source=source,
        domain=domain,
        seed=i,
        messages=messages,
        tools=tools,
        text=text,
        ids=enc.ids[:stop],
        start=start,
    )


def validate(row, tok, template):
    d, i = row["domain"], row["seed"]
    require(row["source"] == "offline-fixture" or (MODEL and row["source"] == MODEL), "unrecognized source")
    require(d in DOMAINS and type(i) is int and 0 <= i < 10000, "bad seed")
    expected = task(d, i)[1]
    witness = json.dumps(expected) if d == "tool" else expected
    require(
        json.dumps(row, sort_keys=True)
        == json.dumps(
            build(d, i, witness, tok, template, row["source"]), sort_keys=True
        ),
        "invalid JSONL or template drift",
    )


class Ledger:
    """A pending row survives process death. Fail closed on ambiguous usage."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, charge INTEGER, pin INTEGER, pout INTEGER)"
        )

    def reserve(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            used, pending = self.db.execute(
                "SELECT coalesce(sum(charge),0),count(*)-count(pin) FROM calls"
            ).fetchone()
            require(not pending and used + RESERVE <= CAP, "pending charge or $2 cap")
            key = self.db.execute(
                "INSERT INTO calls(charge) VALUES (?)", (RESERVE,)
            ).lastrowid
            self.db.commit()
            return key
        except BaseException:
            self.db.rollback()
            raise

    def settle(self, key, u):
        p, q = u["prompt_tokens"], u["completion_tokens"]
        require(
            type(p) is type(q) is int
            and 0 < p <= IN_MAX
            and 0 <= q <= OUT_MAX
            and p + q == u["total_tokens"],
            "unreconciled usage",
        )
        change = self.db.execute(
            "UPDATE calls SET charge=?,pin=?,pout=? WHERE id=? AND pin IS NULL",
            (p + 3 * q, p, q, key),
        )
        require(change.rowcount == 1, "unknown reservation")

    def totals(self):
        return self.db.execute(
            "SELECT count(*),sum(pin),sum(pout),sum(charge) FROM calls"
        ).fetchone()


def request(user, ledger, key):
    body = json.dumps(
        dict(
            model=MODEL,
            messages=[dict(role="user", content=user)],
            max_tokens=OUT_MAX,
            temperature=0,
            stream=False,
        )
    )
    ticket = ledger.reserve()
    conn = http.client.HTTPSConnection("api.tokenfactory.nebius.com", timeout=60)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        require(reply.status == 200, "provider error, reservation retained")
        result = json.loads(reply.read())
    finally:
        conn.close()
    require(result["model"] == MODEL, "provider changed model")
    ledger.settle(ticket, result["usage"])
    choice = result["choices"][0]
    return choice["message"]["content"] if choice["finish_reason"] == "stop" else None


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    require(1 <= args.rounds <= 1000, "invalid round count")
    if args.out:
        require(
            args.out.parent.is_dir() and not args.out.exists(),
            "output must be a new file",
        )
    require(args.base is not None, "set DORY2_SNAPSHOT or pass --base")
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment().from_string(
        (STAGE / "chat_template.jinja").read_text()
    )
    if args.live:
        require(
            args.out and MODEL
            and os.environ.get("DORY2_NEBIUS_BUDGET")
            == "PI+hard-cap-2+rates-0.10-0.30+32768-512",
            "confirm PI, isolated provider cap, rates and billed token limits",
        )
        key = os.environ["NEBIUS_API_KEY"]
        require(key, "missing key")
        ledger = Ledger(args.out.with_suffix(".sqlite"))
    else:
        ledger = Ledger(":memory:")
    rows = []
    estimates = []
    for i in range(args.rounds):
        pack = []
        for d in DOMAINS:
            user = prompt(d, i)
            estimates.append(len(tok.encode(user, add_special_tokens=False).ids))
            if args.live:
                answer = request(user, ledger, key)
            else:
                expected = task(d, i)[1]
                answer = json.dumps(expected) if d == "tool" else expected
                p, q = estimates[-1] + 64, len(tok.encode(answer).ids)
                ledger.settle(
                    ledger.reserve(),
                    dict(prompt_tokens=p, completion_tokens=q, total_tokens=p + q),
                )
            try:
                require(isinstance(answer, str), "truncated")
                row = build(
                    d,
                    i,
                    answer,
                    tok,
                    template,
                    MODEL if args.live else "offline-fixture",
                )
                validate(json.loads(json.dumps(row)), tok, template)
                pack.append(row)
            except (ValueError, TypeError):
                if not args.live:
                    raise
                print(f"rejected {d} seed {i}", file=sys.stderr)
        if len(pack) == len(DOMAINS):
            rows.extend(pack)
    require(rows, "no complete verified rounds")
    if args.out:
        with args.out.open("x") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    print(
        json.dumps(
            dict(
                rows=len(rows),
                long_tokens=[len(r["ids"]) for r in rows if r["domain"] == "long"],
                max_prompt_dory=max(estimates),
                ledger_calls_in_out_units=ledger.totals(),
                spend="see ledger" if args.live else "$0.00",
                synthetic_usage=args.dry_run,
            )
        )
    )
    ledger.db.close()


if __name__ == "__main__":
    main()
