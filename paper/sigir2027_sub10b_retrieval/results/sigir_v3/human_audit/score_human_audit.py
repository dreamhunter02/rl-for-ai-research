#!/usr/bin/env python3
"""Score completed blind Annotator A / B CSV files against human_audit_manifest.json.

Computes:
  - Inter-annotator agreement & Cohen's kappa on the shared overlap (N<=60) for both A and G
  - IPW-reweighted Human vs Primary Judge (Qwen2.5-32B) and Human vs Audit Judge (Mistral-Small-24B)
    agreement & Cohen's kappa with 10,000-draw stratified bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> dict[str, dict[str, int]]:
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            bid = row["blind_id"].strip()
            rec = {}
            if row.get("human_A", "").strip() in ("0", "1"):
                rec["A"] = int(row["human_A"])
            if row.get("human_G", "").strip() in ("0", "1"):
                rec["G"] = int(row["human_G"])
            if rec:
                out[bid] = rec
    return out


def weighted_kappa(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    w = w / np.sum(w)
    po = float(np.sum(w * (a == b)))
    p1 = float(np.sum(w * a))
    p2 = float(np.sum(w * b))
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    k = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return po, k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "human_audit_manifest.json"))
    ap.add_argument("--annotator-a", required=True)
    ap.add_argument("--annotator-b", default="")
    args = ap.parse_args()

    manifest = {m["blind_id"]: m for m in json.loads(Path(args.manifest).read_text())}
    ann_a = load_csv(Path(args.annotator_a))
    ann_b = load_csv(Path(args.annotator_b)) if args.annotator_b else {}

    report = {}
    if ann_b:
        for field in ("A", "G"):
            shared = [bid for bid in ann_a if bid in ann_b and field in ann_a[bid] and field in ann_b[bid]]
            if shared:
                xa = np.array([ann_a[b][field] for b in shared])
                xb = np.array([ann_b[b][field] for b in shared])
                po, k = weighted_kappa(xa, xb, np.ones(len(shared)))
                report[f"inter_annotator_{field}"] = {"N": len(shared), "agreement": round(po, 4), "kappa": round(k, 4)}

    for label, jfield in [("human_vs_qwen32b_A", "j1_A"), ("human_vs_mistral24b_A", "j2_A")]:
        ids = [b for b in ann_a if "A" in ann_a[b] and manifest[b]["domain"] != "contractnli"]
        if ids:
            xh = np.array([ann_a[b]["A"] for b in ids])
            xj = np.array([manifest[b][jfield] for b in ids])
            w = np.array([manifest[b]["stratum_weight"] for b in ids], dtype=float)
            po, k = weighted_kappa(xh, xj, w)
            rng = np.random.default_rng(42)
            idx = rng.integers(0, len(ids), size=(10000, len(ids)))
            ks = [weighted_kappa(xh[i], xj[i], w[i])[1] for i in idx]
            report[label] = {
                "N": len(ids),
                "ipw_agreement": round(po, 4),
                "ipw_kappa": round(k, 4),
                "kappa_ci95": [round(float(np.percentile(ks, 2.5)), 4), round(float(np.percentile(ks, 97.5)), 4)],
            }

    g_ids = [b for b in ann_a if "G" in ann_a[b]]
    if g_ids:
        xh = np.array([ann_a[b]["G"] for b in g_ids])
        xg = np.array([manifest[b]["G_hit"] for b in g_ids])
        w = np.array([manifest[b]["stratum_weight"] for b in g_ids], dtype=float)
        po, k = weighted_kappa(xh, xg, w)
        report["human_vs_auto_G"] = {"N": len(g_ids), "ipw_agreement": round(po, 4), "ipw_kappa": round(k, 4)}

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
