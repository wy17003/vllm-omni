"""Benchmark client (Poisson) for vllm-omni 0.34 MRv2 perf (2026-11-30).
N=40 = 4 prompts x10 mixed order, i.i.d. Exp(lam) arrivals (seed 42).
Body matches 0.34 images/generations schema (no max_tokens/ignore_eos:
AR length is governed by yaml default_sampling_params.max_tokens).
--warm3: fire 3 immediate requests then exit.
"""
import argparse, base64, json, math, random, time, threading, urllib.request

def load_prompts(path):
    return [json.loads(l)["prompt"] for l in open(path) if l.strip()]

def build_body(prompt, seed=42):
    return {
        "model": "/data_2/HunyuanImage-3.0-Instruct",
        "prompt": prompt,
        "n": 1,
        "num_inference_steps": 50,
        "response_format": "b64_json",
        "seed": seed,
        "temperature": 0,
    }

def one(url, idx, prompt, seed, arrival, out, pidx=None):
    body = json.dumps(build_body(prompt, seed)).encode()
    start = time.time()
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            resp = r.read()
        d = json.loads(resp)
        nbytes = len(base64.b64decode(d["data"][0]["b64_json"])) if d.get("data") else -1
        out.append({"idx": idx, "prompt_idx": pidx, "arrival_ts": round(arrival, 3),
                    "start_ts": round(start, 3), "e2e_s": round(time.time() - start, 3),
                    "ok": nbytes > 0, "img_bytes": nbytes, "status": 200})
    except Exception as e:
        out.append({"idx": idx, "prompt_idx": pidx, "arrival_ts": round(arrival, 3),
                    "start_ts": round(start, 3), "e2e_s": round(time.time() - start, 3),
                    "ok": False, "img_bytes": 0, "status": getattr(e, "code", -1),
                    "err": str(e)[:120]})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1/images/generations")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts-file", default="/tmp/prompts4.jsonl")
    ap.add_argument("--out", default="/tmp/poisson.json")
    ap.add_argument("--warm3", action="store_true")
    args = ap.parse_args()

    prompts = load_prompts(args.prompts_file)
    rng = random.Random(args.seed)

    if args.warm3:
        results = []
        threads = []
        for i in range(3):
            th = threading.Thread(target=one, args=(args.url, i, prompts[i], args.seed, time.time(), results, i))
            th.start(); threads.append(th)
        for th in threads: th.join()
        ok = sum(1 for r in results if r["ok"])
        with open(args.out, "w") as f:
            json.dump({"warm3": True, "requests": results}, f, indent=1)
        print(f"warm3: ok={ok}/3", flush=True)
        return

    per = args.n // len(prompts)
    seq = []
    for i, p in enumerate(prompts):
        seq += [i] * per
    rng.shuffle(seq)

    arrivals = []
    t = 0.0
    for _ in range(args.n):
        u = rng.random()
        interval = -math.log(1.0 - u) / args.lam if args.lam and args.lam > 0 else 0.0
        t += interval
        arrivals.append(t)

    results = []
    threads = []
    t0 = time.time()
    for idx in range(args.n):
        while True:
            now = time.time() - t0
            if now >= arrivals[idx] - 1e-3:
                break
            time.sleep(0.01)
        th = threading.Thread(target=one, args=(args.url, idx, prompts[seq[idx]], args.seed,
                                                t0 + arrivals[idx], results, seq[idx]))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    results.sort(key=lambda r: r["arrival_ts"])
    with open(args.out, "w") as f:
        json.dump({"lambda": args.lam, "seed": args.seed, "n": args.n,
                   "prompt_order": seq, "requests": results}, f, indent=1)
    ok = [r for r in results if r["ok"]]
    if results:
        span = max(r["arrival_ts"] for r in results) - min(r["arrival_ts"] for r in results)
        done = max(r["start_ts"] + r["e2e_s"] for r in results)
        wall = done - min(r["arrival_ts"] for r in results)
    else:
        span = wall = 0
    print(f"poisson lam={args.lam}: reqs={len(results)} ok={len(ok)} arrival_span={span:.1f}s "
          f"wall={wall:.1f}s avg_e2e={sum(r["e2e_s"] for r in ok)/len(ok) if ok else 0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
