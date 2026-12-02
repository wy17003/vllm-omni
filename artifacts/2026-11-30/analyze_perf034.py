#!/usr/bin/env python3
"""analyze_perf034.py <serve_log> <rounds_dir> <outdir> [ar_stages] [label]
MRv2 perf (2026-11-30) analyzer for vllm-omni 0.34 poisson rounds (40 reqs).
Per-request: e2e (client json), TTFT ([TTFT] probe - arrival, order-aligned),
AR duration (OmniTiming AR stages, order-aligned), tokens (AR generated,
order-aligned), KVREQ (Successfully received KV cache wait=, order-aligned).
Aggregates per lambda: e2e/TTFT/TPOT p50 p95 max; AR throughput
(sum tokens / AR window); KVREQ p50; image ok rate.
ar_stages: comma list of OmniTiming stage indices = AR (nonpd: 0; pd: 0,1).
"""
import json, re, sys, glob, os
from datetime import datetime, timezone, timedelta

TZ = timezone(timedelta(hours=8))
TS_PAT = re.compile(r"^.*?(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.\d+)?.*$")
TTFT_PAT = re.compile(r"\[TTFT\] req=(\S+) ts=([\d.]+)")
AR_PAT = re.compile(r"AR generated (\d+) tokens")
OMNI_PAT = re.compile(r"\[OmniTiming\] req=(\S+) total=([\d.]+)s .*?stages=\[([^\]]*)\]")
KV_PAT = re.compile(r"Successfully received KV cache for (\S+), (\d+) bytes across \d+ key\(s\), wait=([\d.]+)s")


def logts(line):
    m = TS_PAT.match(line)
    if not m:
        return None
    mo, dd, hh, mi, ss = map(int, m.groups())
    return datetime(2026, mo, dd, hh, mi, ss, tzinfo=TZ).timestamp()


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = int((len(xs) - 1) * p / 100.0)
    return xs[k]


def load_facts(log):
    ttft, ar, om, kv = [], [], [], []
    _seen = set()
    for ln in open(log, errors="replace"):
        e = logts(ln)
        if e is None:
            continue
        m = TTFT_PAT.search(ln)
        if m:
            t = round(float(m.group(2)), 3)
            if t not in _seen:
                _seen.add(t)
                ttft.append((e, t))
        m = AR_PAT.search(ln)
        if m:
            ar.append((e, int(m.group(1))))
        m = OMNI_PAT.search(ln)
        if m:
            st = {}
            for q in m.group(3).split(","):
                q = q.strip()
                if ":" in q:
                    k, v = q.split(":")
                    st[int(k)] = float(v.rstrip("s"))
            om.append((e, m.group(1), float(m.group(2)), st))
        m = KV_PAT.search(ln)
        if m:
            kv.append((e, m.group(1), float(m.group(3))))
    return ttft, ar, om, kv


def main():
    log, rounds_dir, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    ar_stages = {int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0").split(",")}
    label = sys.argv[5] if len(sys.argv) > 5 else ""
    os.makedirs(outdir, exist_ok=True)
    ttft, ar, om, kv = load_facts(log)
    rounds = sorted(glob.glob(os.path.join(rounds_dir, f"{label}_perf_l*.json")))
    out_lines = []
    for fp in rounds:
        d = json.load(open(fp))
        if d.get("warm3"):
            continue
        reqs = d["requests"]
        lam = d["lambda"]
        t0 = min(r["arrival_ts"] for r in reqs) - 2.0
        t1 = max(r["start_ts"] + r["e2e_s"] for r in reqs) + 2.0
        w_ttft = sorted([t for e, t in ttft if t0 <= e <= t1 + 2])
        w_ar = sorted([(e, n) for e, n in ar if t0 <= e <= t1 + 2], key=lambda x: x[0])
        w_om = sorted([(e, rid, tot, st) for e, rid, tot, st in om if t0 <= e <= t1 + 2], key=lambda x: x[0])
        arr = sorted(reqs, key=lambda x: x["arrival_ts"])
        n = len(arr)
        rows = []
        for k in range(n):
            probe = w_ttft[k] if k < len(w_ttft) else None
            tok = w_ar[k][1] if k < len(w_ar) else None
            o = w_om[k] if k < len(w_om) else None
            ar_dur = sum(v for sk, v in o[3].items() if sk in ar_stages) if o else None
            rows.append({
                "arr": arr[k]["arrival_ts"], "ok": arr[k]["ok"],
                "e2e": arr[k]["e2e_s"],
                "ttft": (round(probe - arr[k]["arrival_ts"], 3) if probe is not None else None),
                "ar_dur": ar_dur, "tokens": tok,
            })
        ok = [r for r in rows if r["ok"]]
        e2e = [r["e2e"] for r in ok]
        tt = [r["ttft"] for r in ok if r["ttft"] is not None]
        tpot = [r["ar_dur"] / r["tokens"] for r in ok if r["ar_dur"] and r["tokens"]]
        toks = [r["tokens"] for r in rows if r["tokens"] is not None]
        comps = [o[0] - sum(v for sk, v in o[3].items() if sk not in ar_stages) for o in w_om]
        ar_window = (max(comps) - min(w_ttft)) if comps and w_ttft else None
        thrpt = (sum(toks) / ar_window) if toks and ar_window else None
        w_kv = sorted([v for e, r, v in kv if t0 <= e <= t1 + 2])
        rec = {
            "lambda": lam, "round": os.path.basename(fp),
            "ok": f"{len(ok)}/{n}", "img_fail": sum(1 for r in rows if not r["ok"]),
            "e2e_p50": round(pct(e2e, 50), 2) if e2e else None,
            "e2e_p95": round(pct(e2e, 95), 2) if e2e else None,
            "e2e_max": round(max(e2e), 2) if e2e else None,
            "ttft_p50": round(pct(tt, 50), 2) if tt else None,
            "ttft_p95": round(pct(tt, 95), 2) if tt else None,
            "ttft_max": round(max(tt), 2) if tt else None,
            "tpot_p50": round(pct(tpot, 50), 4) if tpot else None,
            "tpot_p95": round(pct(tpot, 95), 4) if tpot else None,
            "ar_toks_sum": int(sum(toks)) if toks else None,
            "ar_window": round(ar_window, 1) if ar_window else None,
            "ar_tput_tok_s": round(thrpt, 1) if thrpt else None,
            "kvreq_p50_s": round(pct(w_kv, 50), 3) if w_kv else None,
            "kvreq_n": len(w_kv),
        }
        out_lines.append(json.dumps(rec, indent=1, default=str) + chr(10))
        hdr = (f"lam={lam} {os.path.basename(fp)} ok={rec['ok']}\n"
               f"  e2e p50/p95/max = {rec['e2e_p50']}/{rec['e2e_p95']}/{rec['e2e_max']} s\n"
               f"  TTFT p50/p95/max = {rec['ttft_p50']}/{rec['ttft_p95']}/{rec['ttft_max']} s\n"
               f"  TPOT_AR p50/p95 = {rec['tpot_p50']}/{rec['tpot_p95']} s/tok\n"
               f"  AR tokens={rec['ar_toks_sum']} window={rec['ar_window']}s tput={rec['ar_tput_tok_s']} tok/s\n"
               f"  KVREQ p50={rec['kvreq_p50_s']}s n={rec['kvreq_n']}\n")
        print(hdr)
        out_lines.append(hdr)
    out = os.path.join(outdir, f"perf_summary_{label}.txt")
    open(out, "w").write("".join(out_lines))
    json.dump(out_lines, open(os.path.join(outdir, f"perf_summary_{label}.json"), "w"), indent=1, default=str)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
