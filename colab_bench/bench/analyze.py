"""Compare every model folder under a results root: tables (CSV + Markdown) and charts.

Writes <out>/_comparison/: comparison.csv, comparison.md, per_category.csv,
collection_recall.csv, failures.csv and PNG charts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import read_jsonl
from .summary import flat_row, summarize

# colour-blind-safe categorical palette (Okabe-Ito)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]


def model_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "questions.jsonl").exists()
                  and not p.name.startswith("_"))


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _md_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols)
                          + " |\n" for r in rows)


def compare(root: Path, gpu_hour_usd: float = 0.0, charts: bool = True) -> list[dict]:
    root = Path(root)
    out = root / "_comparison"
    out.mkdir(parents=True, exist_ok=True)
    # summaries go to _comparison/summaries/, never into the model folders: a friend's
    # folder added as a Drive shortcut is read-only (shared as Viewer)
    sums = {d.name: summarize(d, gpu_hour_usd, out / "summaries" / f"{d.name}.json") for d in model_dirs(root)}
    if not sums:
        print(f"no model results under {root}")
        return []
    rows = [{"key": k, **flat_row(s)} for k, s in sums.items()]
    _write_csv(out / "comparison.csv", rows)

    cats = sorted({c for s in sums.values() for c in s["accuracy"]["by_category"]})
    cat_rows = [{"category": c, **{k: (lambda v: f"{v['passed']}/{v['n']}" if v else "")(
        s["accuracy"]["by_category"].get(c)) for k, s in sums.items()}} for c in cats]
    _write_csv(out / "per_category.csv", cat_rows)
    cols = sorted({c for s in sums.values() for c in s["accuracy"]["collection_recall"]})
    col_rows = [{"collection": c, **{k: s["accuracy"]["collection_recall"].get(c, {}).get("rate")
                                     for k, s in sums.items()}} for c in cols]
    _write_csv(out / "collection_recall.csv", col_rows)
    fails = []
    for k in sums:
        from .runner import latest_records, status_of
        for q in latest_records(root / k / "questions.jsonl"):
            if status_of(q) != "pass":
                fails.append({"model": k, "id": q["id"], "status": status_of(q), "category": q.get("category"),
                              "missing_tools": "|".join(q.get("missing_tools", [])),
                              "forbidden": "|".join(q.get("forbidden_called", [])),
                              "missing_terms": "|".join(q.get("missing_terms", [])),
                              "missing_args": "|".join(q.get("missing_args", [])),
                              "error": q.get("error", "")[:120], "tools_called": "|".join(q.get("tools_called", []))})
    _write_csv(out / "failures.csv", fails)

    md = ["# CareerGPT open-model benchmark\n"]
    md.append("## Accuracy and tool calling\n")
    md.append(_md_table(rows, ["model", "questions", "pass_strict", "routing", "facts", "args",
                               "multi_tool_routing", "invalid_tool_calls", "api_error_rate"]))
    md.append("\n## Speed, tokens and cost\n")
    md.append(_md_table(rows, ["model", "e2e_p50_s", "e2e_p95_s", "ttft_p50_s", "prefill_tps", "gen_tps",
                               "in_tok_per_q", "out_tok_per_q", "usd_per_1k_q", "best_rps",
                               "best_rps_concurrency"]))
    md.append("\n## Memory (MiB)\n")
    md.append(_md_table(rows, ["model", "total_params_b", "active_params_b", "quant", "file_gb", "ctx",
                               "weights_mib", "kv_reserved_mib", "static_llm_gpu_mib",
                               "kv_used_mib_max", "dynamic_gpu_mib_max", "peak_gpu_mib"]))
    md.append("\n## Pass rate per category\n")
    md.append(_md_table(cat_rows, ["category", *sums]))
    md.append("\n## Collection recall (share of questions needing a collection that searched it)\n")
    md.append(_md_table(col_rows, ["collection", *sums]))
    md.append("\n## Best per metric\n")
    for metric, better in [("pass_strict", max), ("routing", max), ("e2e_p50_s", min), ("gen_tps", max),
                           ("peak_gpu_mib", min), ("best_rps", max)]:
        vals = [r for r in rows if r.get(metric) is not None]
        if vals:
            b = better(vals, key=lambda r: r[metric])
            md.append(f"- {metric}: **{b['model']}** ({b[metric]})\n")
    (out / "comparison.md").write_text("".join(md), encoding="utf-8")
    if charts:
        try:
            make_charts(root, sums, rows, out)
        except Exception as e:  # charts are a convenience; tables are the record
            print(f"charts skipped: {e}")
    print((out / "comparison.md").read_text(encoding="utf-8"))
    print(f"written to {out}")
    return rows


def make_charts(root: Path, sums: dict, rows: list[dict], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"] or r["key"] for r in rows]
    short = [n.split(" (")[0] for n in names]

    def bars(metrics, labels, title, fname, ylabel, pct=False):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        w = 0.8 / len(metrics)
        for i, (m, lab) in enumerate(zip(metrics, labels)):
            vals = [(r.get(m) or 0) * (100 if pct else 1) for r in rows]
            xs = [j + i * w for j in range(len(rows))]
            ax.bar(xs, vals, w, label=lab, color=COLORS[i % len(COLORS)])
            for x, v in zip(xs, vals):
                ax.text(x, v, f"{v:.0f}" if v >= 10 else f"{v:.2g}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([j + w * (len(metrics) - 1) / 2 for j in range(len(rows))], short)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    bars(["pass_strict", "routing", "facts", "args", "multi_tool_routing"],
         ["passed (all checks)", "right tools", "expected facts", "right filters", "multi-tool routing"],
         "Accuracy and tool-calling reliability", "accuracy.png", "% of questions", pct=True)
    bars(["e2e_p50_s", "e2e_p95_s"], ["median", "95th percentile"], "Time per question",
         "latency.png", "seconds")
    bars(["in_tok_per_q", "out_tok_per_q"], ["input", "output"], "Tokens per question",
         "tokens.png", "tokens")

    # memory: static breakdown + dynamic on top
    fig, ax = plt.subplots(figsize=(8, 4.2))
    parts = [("weights", lambda s: s["memory"]["static"].get("server_log", {}).get("gpu_mib", {}).get("model", 0)),
             ("KV cache reserved", lambda s: s["memory"]["static"].get("server_log", {}).get("gpu_mib", {}).get("kv", 0)
              + s["memory"]["static"].get("server_log", {}).get("gpu_mib", {}).get("rs", 0)),
             ("compute buffers", lambda s: s["memory"]["static"].get("server_log", {}).get("gpu_mib", {}).get("compute", 0)),
             ("other static (CUDA context, embedder)", lambda s: max(0, s["memory"]["static"].get("total_static_gpu_mib", 0)
              - s["memory"]["static"].get("baseline_gpu_mib", 0)
              - sum(v for v in s["memory"]["static"].get("server_log", {}).get("gpu_mib", {}).values()))),
             ("dynamic peak over static", lambda s: max(0, s["memory"]["dynamic"].get("dynamic_gpu_mib_max") or 0))]
    bottom = [0.0] * len(rows)
    for i, (lab, fn) in enumerate(parts):
        vals = [fn(sums[r["key"]]) or 0 for r in rows]
        ax.bar(short, vals, bottom=bottom, label=lab, color=COLORS[i % len(COLORS)],
               hatch="//" if lab.startswith("dynamic") else None)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, (r, b) in enumerate(zip(rows, bottom)):
        ax.text(x, b, f"KV used max {r.get('kv_used_mib_max') or 0:.0f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(15360, color="#666", ls="--", lw=1)
    ax.text(len(rows) - 0.5, 15360, "T4 ~15 GB usable", ha="right", va="bottom", fontsize=8, color="#666")
    ax.set_ylabel("GPU memory (MiB)")
    ax.set_title("GPU memory: static (load time) vs dynamic (while answering)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "memory.png", dpi=150)
    plt.close(fig)

    # load test
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (k, s) in enumerate(sums.items()):
        lt = sorted([r for r in s["load_test"] if r.get("mode") == "first_call" and r.get("rps") is not None],
                    key=lambda r: r["concurrency"])
        if lt:
            axes[0].plot([r["concurrency"] for r in lt], [r["rps"] for r in lt], "o-", color=COLORS[i], label=short[i])
            axes[1].plot([r["concurrency"] for r in lt], [r["p95_latency_s"] for r in lt], "o-", color=COLORS[i], label=short[i])
    axes[0].set_title("Requests per second", loc="left")
    axes[1].set_title("95th percentile latency (s)", loc="left")
    for a in axes:
        a.set_xlabel("concurrent requests (server slots)")
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "load_test.png", dpi=150)
    plt.close(fig)

    # context sweep
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (k, s) in enumerate(sums.items()):
        cs = [r for r in s["context_sweep"] if not r.get("error")]
        if cs:
            axes[0].plot([r["context_tokens"] for r in cs], [r.get("ttft_s") for r in cs], "o-", color=COLORS[i], label=short[i])
            axes[1].plot([r["context_tokens"] for r in cs], [r.get("kv_used_mib") for r in cs], "o-", color=COLORS[i], label=short[i])
    axes[0].set_title("Time to first token vs prompt length (s)", loc="left")
    axes[1].set_title("KV cache used vs context (MiB)", loc="left")
    for a in axes:
        a.set_xlabel("tokens in context")
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "context.png", dpi=150)
    plt.close(fig)
