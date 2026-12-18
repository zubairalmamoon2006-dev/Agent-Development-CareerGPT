"""Optional: prepare a model's answers for CareerGPT's Gemini faithfulness judge.

Run on the laptop (needs the Gemini key in .env; spends Gemini quota):
  python -m colab_bench.bench.judge_export path/to/results/<model>/questions.jsonl out.json
  python eval/run_eval.py --judge-file out.json
"""
import json
import sys

from .common import read_jsonl


def main(src: str, dst: str):
    qs = [q for q in read_jsonl(src) if not str(q["id"]).startswith("load")]
    data = {"model": src, "questions": [{"id": q["id"], "query": q["query"], "answer": q.get("answer", ""),
                                         "tool_outputs": q.get("tool_outputs", [])} for q in qs]}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print(f"{len(qs)} answers written to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
