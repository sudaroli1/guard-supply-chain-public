#!/usr/bin/env python3
"""Precision/recall of the census classifier against a hand-labelled sample. CPU.

The census (scripts/01--02) labels every repo's family, provenance, and derivation
with the deterministic heuristics in lib/classify.py. A journal reviewer will ask:
how accurate are those labels? This script makes that a reported number instead of
a claim.

Two phases:

  # 1) draw a random sample and emit a labelling sheet (predicted labels + blanks)
  python scripts/17_provenance_eval.py sample --n 100 --seed 0

  # ... a human fills the true_* columns in out/provenance_sample.csv ...

  # 2) score the filled sheet -> precision/recall/accuracy per field
  python scripts/17_provenance_eval.py score

Outputs:
  out/provenance_sample.csv         (phase 1: to hand-label)
  out/provenance_eval_report.md     (phase 2: the reported numbers)

No GPU, no network: it re-runs the same pure classifier over the raw census
records, so the sheet shows exactly what the paper's pipeline predicted.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA, OUT = ROOT / "data", ROOT / "out"

from lib.classify import guard_family, provenance, derivation  # noqa: E402

RAW = DATA / "census_raw.jsonl"
SHEET = OUT / "provenance_sample.csv"
REPORT = OUT / "provenance_eval_report.md"

# fields we evaluate; each is (column, predict_fn)
FIELDS = ["family", "provenance", "relation"]


def _load_raw() -> list[dict]:
    if not RAW.exists():
        raise SystemExit(f"{RAW} not found; run scripts/01_census.py first")
    recs = []
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def _predict(rec: dict) -> dict:
    rel, parent = derivation(rec)
    return {
        "family": guard_family(rec) or "",
        "provenance": provenance(rec),
        "relation": rel,
        "parent": parent or "",
    }


def _base_model_str(rec: dict) -> str:
    card = rec.get("cardData") or {}
    bm = card.get("base_model")
    if isinstance(bm, list):
        return ";".join(str(x) for x in bm)
    if isinstance(bm, str):
        return bm
    # fall back to base_model: tags
    tags = [t for t in rec.get("tags", []) if isinstance(t, str) and t.startswith("base_model:")]
    return ";".join(tags)


def cmd_sample(args: argparse.Namespace) -> None:
    import pandas as pd

    recs = _load_raw()
    # only guard repos get labelled (the census is already guard-filtered, but be safe)
    recs = [r for r in recs if guard_family(r) is not None]
    df = pd.DataFrame(recs)
    n = min(args.n, len(df))
    samp = df.sample(n=n, random_state=args.seed).reset_index(drop=True)

    rows = []
    for _, r in samp.iterrows():
        rec = r.to_dict()
        pred = _predict(rec)
        tags = [t for t in rec.get("tags", []) if isinstance(t, str)]
        rows.append({
            "id": rec.get("id", rec.get("modelId", "")),
            "base_model": _base_model_str(rec),
            "tags_excerpt": ";".join(tags[:12]),
            "pred_family": pred["family"],
            "pred_provenance": pred["provenance"],
            "pred_relation": pred["relation"],
            "pred_parent": pred["parent"],
            # blanks for the human annotator
            "true_family": "",
            "true_provenance": "",
            "true_relation": "",
        })
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(SHEET, index=False)
    print(f"wrote {SHEET} with {len(out)} rows to hand-label.")
    print("Fill true_family / true_provenance / true_relation, then run:")
    print("  python scripts/17_provenance_eval.py score")
    print("\nValid values:")
    print("  provenance: official | third_party")
    print("  relation:   original | reupload | quantization | finetune | merge | adapter")


def _prf(y_true: list[str], y_pred: list[str]) -> str:
    """Per-class and macro precision/recall/F1 + accuracy, as a markdown table."""
    labels = sorted(set(y_true) | set(y_pred))
    lines = ["| class | precision | recall | F1 | support |",
             "|---|---|---|---|---|"]
    macro_p = macro_r = macro_f = 0.0
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        sup = sum(1 for t in y_true if t == c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        macro_p += prec; macro_r += rec; macro_f += f1
        lines.append(f"| {c} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {sup} |")
    k = max(len(labels), 1)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1)
    lines.append(f"| **macro** | {macro_p/k:.3f} | {macro_r/k:.3f} | {macro_f/k:.3f} | {len(y_true)} |")
    lines.append(f"\n**accuracy: {acc:.3f}** ({sum(1 for t,p in zip(y_true,y_pred) if t==p)}/{len(y_true)})")
    return "\n".join(lines)


def cmd_score(args: argparse.Namespace) -> None:
    import pandas as pd

    if not SHEET.exists():
        raise SystemExit(f"{SHEET} not found; run the 'sample' phase and hand-label it first")
    df = pd.read_csv(SHEET, dtype=str).fillna("")
    labelled = df[(df["true_provenance"].str.strip() != "")]
    if len(labelled) == 0:
        raise SystemExit("no rows have a true_provenance label yet; fill the sheet first")

    sections = [f"# Census classifier precision/recall\n",
                f"Hand-labelled sample: **{len(labelled)}** of {len(df)} rows "
                f"(rows with a true_provenance value).\n"]
    for field in FIELDS:
        tcol, pcol = f"true_{field}", f"pred_{field}"
        sub = labelled[labelled[tcol].str.strip() != ""]
        if len(sub) == 0:
            sections.append(f"## {field}\n_(no labels provided)_\n")
            continue
        yt = [s.strip() for s in sub[tcol].tolist()]
        yp = [s.strip() for s in sub[pcol].tolist()]
        sections.append(f"## {field}  (n={len(sub)})\n\n{_prf(yt, yp)}\n")

    REPORT.write_text("\n".join(sections), encoding="utf-8")
    print(f"wrote {REPORT}")
    print("\n".join(sections))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="emit a labelling sheet")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sample)
    sc = sub.add_parser("score", help="score a hand-labelled sheet")
    sc.set_defaults(func=cmd_score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
