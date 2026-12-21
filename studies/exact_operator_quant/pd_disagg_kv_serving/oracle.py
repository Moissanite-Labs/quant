"""Reconstruct the worker-grid experiment from raw job fields using a clock event loop."""

import json
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path


def demand(ok, reason):
    if not ok:
        raise ValueError(reason)


def clock(order, processing, sizes, limit):
    # Simultaneous events retire work first. Every admitted item joins both FIFOs.
    i = j = k = 0
    ready = processing[order[0]][0]
    wire = done = None
    used = 0
    admissions, ends = [], []
    while k < len(order):
        now = min(t for t in (ready, wire, done) if t is not None)
        if done == now:
            used -= sizes[order[k]]
            ends.append(now)
            k += 1
            done = None
        if wire == now:
            j += 1
            wire = None
        if ready == now:
            if used + sizes[order[i]] <= limit:
                admissions.append(now)
                used += sizes[order[i]]
                i += 1
                ready = now + processing[order[i]][0] if i < len(order) else None
            else:
                ready = None
        if wire is None and j < i:
            wire = now + processing[order[j]][1]
        if done is None and k < j:
            done = now + processing[order[k]][2]
        if ready is None and i < len(order):
            # Prefill holds its completed item until the next decode departure.
            if done is not None:
                ready = done
            elif wire is not None:
                ready = wire
            else:
                raise ValueError("permanent block")
    return admissions, ends


def audit(record):
    jobs, page, capacity = record["jobs"], record["size"], record["cap"]
    net = F(record["B"])
    fifo = tuple(range(len(jobs)))
    sizes, near, raw = [], [], []
    for job in jobs:
        length, tokens, groups = (job[t] for t in ("length", "tokens", "groups"))
        size, rem = divmod(length+tokens, page)
        sizes.append((size+int(bool(rem)))*groups)
        near.append(max(1, size+int(2*rem >= page))*groups)
        raw.append((length+tokens)*groups)
        demand(job["p"] == 1+(length-1)//64 and job["q"] == tokens*job["gap"]
               and sizes[-1] == job["w"], "job cost")
    arms = record["arms"]
    minima = {}
    clocks = {}
    for k in range(1, 8):
        scale = net.numerator*k*(8-k)
        times = [(8*job["p"]*(8-k)*net.numerator, sizes[i]*k*(8-k)*net.denominator,
                  8*job["q"]*k*net.numerator) for i, job in enumerate(jobs)]
        clocks[k] = (scale, times)
        policies = {"fifo": fifo, "shortest": tuple(sorted(fifo, key=sizes.__getitem__))}
        for name in ("outer", "augmented"):
            early, late = [], []
            for i, (a, b, c) in enumerate(times):
                extra = b if name == "augmented" else 0
                if a <= c:
                    early.append((a+extra, i))
                else:
                    late.append((-c-extra, i))
            policies[name] = tuple(i for _, i in sorted(early)+sorted(late))
        for pi in permutations(fifo):
            _, ends = clock(pi, times, sizes, capacity)
            result = F(ends[-1], scale), k, pi
            for name in ("optimal", *policies):
                if name == "optimal" or policies[name] == pi:
                    if name not in minima or result < minima[name]:
                        minima[name] = result
    for name, (time, k, pi) in minima.items():
        r = arms[name]
        demand((F(r["makespan"]), F(r["theta"]), tuple(r["order"])) == (time, F(k, 8), pi),
               "policy optimum")
    for name, r in arms.items():
        pi = r["order"]
        if name in ("clean", "colocated"):
            gamma = F(record["gamma"]) if name == "colocated" else 1
            starts = [gamma*(sum(j["p"]+j["q"] for j in jobs[:i])+jobs[i]["p"]) for i in fifo]
            gaps = [gamma*j["gap"] for j in jobs]
            time = starts[-1]+gamma*jobs[-1]["q"]
        else:
            k = F(r["theta"])*8
            demand(k.denominator == 1, "worker count")
            scale, times = clocks[k]
            budget, limit = {"naive": (sizes, sum(sizes)), "nearest": (near, capacity),
                             "fluid": (raw, capacity*page)}.get(name, (sizes, capacity))
            times_in, ends = clock(pi, times, budget, limit)
            time = F(ends[-1], scale)
            starts = [F(t-times[i][2], scale) for i, t in zip(pi, ends)]
            gaps = [F(times[i][2], jobs[i]["tokens"]*scale) for i in pi]
            previous = over = waits = stalled = hol = peak = 0
            for u, job in enumerate(pi):
                due = previous+times[job][0]
                previous = times_in[u]
                if due < previous:
                    waits += 1
                    stalled += previous-due
                    available = capacity-sum(sizes[i] for i, t in zip(pi[:u], ends) if t > due)
                    hol += any(sizes[i] <= available for i in pi[u+1:])
                occupied = sum(sizes[i] for i, t in zip(pi[:u+1], ends) if t > previous)
                over += occupied > capacity
                peak = max(peak, occupied)
            demand([over, waits, hol, peak] == [r[h] for h in ("overflows", "blocks", "hol", "peak_pages")]
                   and F(stalled, scale) == F(r["stalled"]), "occupancy")
        demand(time == F(r["makespan"]) and r["starved"] == 0, "completion")
        demand([t+g for t, g in zip(starts, gaps)] == list(map(F, r["first"]))
               and gaps == list(map(F, r["gap"])), "token timing")


def main():
    doc = json.loads(Path(__file__).with_name("certificate.json").read_bytes())
    batches = doc["batches"]
    demand([b["seed"] for b in batches] == list(range(102401, 102421)), "seed panel")
    for batch in batches:
        audit(batch)
    for arm, totals in doc["summary"].items():
        rows = [b["arms"][arm] for b in batches]
        for key in ("makespan", "blocks", "stalled", "hol", "overflows", "starved"):
            demand(sum(F(row[key]) for row in rows) == F(totals[key]), "sum")
        for source, key in (("first", "ttft99"), ("gap", "tbt99")):
            pooled = [F(v) for row in rows for v in row[source]]
            demand(len(pooled) == 120 and sorted(pooled, reverse=True)[1] == F(totals[key]), "quantile")
    print("Clock replay passed for 100800 schedules and 220 reported arm traces")


if __name__ == "__main__":
    main()
