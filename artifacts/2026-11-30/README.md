# MRv2 PD vs non-PD perf artifacts (2026-11-30)

Run data for `docs/perf/2026-11-30/` report. Layout:

- `MRv2_PD_vs_nonPD_Perf_Test_Report_2026-11-30.md` — full report (EN only)
- `pd_perf_c32_orig_preIE.yaml` / `nonpd_perf_c32_orig_preIE.yaml` — deploy yamls used for the run
  (final run adds `ignore_eos: true` to AR/P/D `default_sampling_params`, see report §2/§4.5)
- `{pd,nonpd}_perf_{warm,l0_5,l1_0,l2_0,l4_0}.json` — per-request results (40 requests/round, seed 42)
- `perf_summary_{pd,nonpd}.txt|.json` — derived metrics
- `rerun_final.tgz` — json snapshot
- `legacy_buggy_eos/` — pre-fix (EOS early-stop) run data archive
- `bench_poisson2_034.py` — Poisson-arrival load client (interval = -ln(1-u)/lambda, u=Random(42))
- `analyze_perf034.py` — metric derivation (e2e / TTFT / TPOT / AR throughput)
- `prompts4.jsonl` — the 4 fixed prompts (208/391/622/836 input tokens)

- `images/` — functional e2e output images (1216x832, greedy/random, PD vs non-PD cat images)
