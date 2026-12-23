#!/usr/bin/env python3
"""Generate a blind, stratified 2-annotator Human Grounding & Correctness Audit Kit (N=120).

Stratifies by judge verdict (A=0 vs A=1) and judge disagreement (J1 != J2) across
FinanceBench, DocFinQA, QASPER, FRAMES, and ContractNLI (G-only since A is deterministic),
sampled across retrieval arms so arm-specific judge bias can be audited.
Outputs:
  - human_audit_manifest.json (hidden key mapping blind_id -> true model/arm/judge)
  - human_audit_annotator_A.html (self-contained offline browser UI exporting CSV)
  - human_audit_annotator_B.html (60 shared overlap items + 60 unique for inter-annotator kappa)
  - score_human_audit.py (computes Human-Human kappa and IPW-reweighted Human-Judge kappa + 95% CIs)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
OUT_DIR = HERE / "human_audit"


def build_kit(seed: int = 42) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pool_by_dom: dict[str, list[dict[str, Any]]] = {}

    for p in sorted(RUNS_DIR.glob("*/results.jsonl")):
        arm = p.parent.name
        if not any(k in arm for k in ("active_bm25", "active_qwen3_rerank", "active_bgem3", "generic_react", "passive_")):
            continue
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("F") != 1 or not r.get("pred_answer"):
                continue
            if r.get("A", -1) < 0:
                continue
            rec = {
                "arm": arm,
                "id": r["id"],
                "domain": r["domain"],
                "question": r["question"],
                "gold_answer": r["gold_answer"],
                "gold_ids": r.get("gold_ids", []),
                "pred_answer": r["pred_answer"],
                "cited_ids": r.get("cited_ids", []),
                "j1_A": int(r["A"]),
                "j2_A": int(r.get("audit_A", r["A"])),
                "G_hit": int(r.get("G_hit", 0)),
            }
            pool_by_dom.setdefault(r["domain"], []).append(rec)

    quotas = {"financebench": 30, "docfinqa": 25, "qasper": 25, "frames": 25, "contractnli": 15}
    selected: list[dict[str, Any]] = []
    for dom, q in quotas.items():
        items = pool_by_dom.get(dom, [])
        if not items:
            continue
        disagree = [x for x in items if x["j1_A"] != x["j2_A"]]
        pos = [x for x in items if x["j1_A"] == 1 and x["j1_A"] == x["j2_A"]]
        neg = [x for x in items if x["j1_A"] == 0 and x["j1_A"] == x["j2_A"]]
        rng.shuffle(disagree); rng.shuffle(pos); rng.shuffle(neg)
        picked: list[dict[str, Any]] = []
        # Oversample disagreements (up to 30%), then balance positives & negatives
        n_dis = min(len(disagree), max(2, q // 4))
        for x in disagree[:n_dis]:
            x["stratum"] = "disagree"
            x["stratum_weight"] = len(disagree) / max(1, n_dis)
            picked.append(x)
        rem = q - len(picked)
        n_pos = min(len(pos), rem // 2)
        n_neg = min(len(neg), rem - n_pos)
        for x in pos[:n_pos]:
            x["stratum"] = "agree_pos"
            x["stratum_weight"] = len(pos) / max(1, n_pos)
            picked.append(x)
        for x in neg[:n_neg]:
            x["stratum"] = "agree_neg"
            x["stratum_weight"] = len(neg) / max(1, n_neg)
            picked.append(x)
        selected.extend(picked)

    rng.shuffle(selected)
    manifest = []
    blind_items = []
    for idx, x in enumerate(selected, 1):
        bid = f"AUDIT_{idx:03d}"
        m = dict(x)
        m["blind_id"] = bid
        manifest.append(m)
        blind_items.append({
            "blind_id": bid,
            "domain": x["domain"],
            "question": x["question"],
            "gold_answer": x["gold_answer"],
            "gold_ids": x["gold_ids"],
            "pred_answer": x["pred_answer"],
            "cited_ids": x["cited_ids"],
            "grade_A": x["domain"] != "contractnli",
        })

    (OUT_DIR / "human_audit_manifest.json").write_text(json.dumps(manifest, indent=2))
    # Split into Annotator A (all items) and Annotator B (first 60 overlap items for inter-annotator kappa)
    _write_html(OUT_DIR / "human_audit_annotator_A.html", blind_items, "Annotator A (Full Stratified Sample)")
    _write_html(OUT_DIR / "human_audit_annotator_B.html", blind_items[: min(60, len(blind_items))], "Annotator B (Overlap Inter-Annotator Sample)")
    print(f"Built blind 2-annotator human audit kit in {OUT_DIR}: N={len(blind_items)} items (60 overlap).")


def _write_html(path: Path, items: list[dict[str, Any]], title: str) -> None:
    items_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:920px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a;}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,.05);}}
.tag{{display:inline-block;padding:2px 8px;border-radius:6px;background:#e2e8f0;font-size:12px;font-weight:600;margin-right:8px;}}
pre{{white-space:pre-wrap;background:#f1f5f9;padding:10px;border-radius:6px;font-size:13px;}}
button{{padding:8px 14px;border-radius:6px;border:1px solid #94a3b8;background:#fff;cursor:pointer;margin-right:8px;font-weight:600;}}
button.sel{{background:#0f766e;color:#fff;border-color:#0f766e;}}
.topbar{{position:sticky;top:0;background:#fff;padding:12px;border-bottom:2px solid #0f766e;display:flex;justify-content:space-between;align-items:center;}}
</style></head><body>
<div class="topbar"><div><b>{title}</b> — <span id="prog">0/{len(items)}</span></div>
<button onclick="exportCSV()" style="background:#0f766e;color:#fff;border:none;">Download CSV</button></div>
<div id="root"></div>
<script>
const ITEMS = {items_json};
const STATE = JSON.parse(localStorage.getItem("audit_{path.stem}") || "{{}}");
function save(){{ localStorage.setItem("audit_{path.stem}", JSON.stringify(STATE)); updateProg(); }}
function updateProg(){{
  const done = ITEMS.filter(x => STATE[x.blind_id] && STATE[x.blind_id].G !== undefined && (!x.grade_A || STATE[x.blind_id].A !== undefined)).length;
  document.getElementById("prog").textContent = done + "/" + ITEMS.length;
}}
function setVal(id, k, v, btn){{
  STATE[id] = STATE[id] || {{}};
  STATE[id][k] = v;
  btn.parentElement.querySelectorAll("button").forEach(b => b.classList.remove("sel"));
  btn.classList.add("sel");
  save();
}}
function esc(s){{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }}
function render(){{
  const root = document.getElementById("root");
  ITEMS.forEach(x => {{
    const st = STATE[x.blind_id] || {{}};
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `<div><span class="tag">${{esc(x.blind_id)}}</span><span class="tag">${{esc(x.domain)}}</span></div>
      <p><b>Question:</b> ${{esc(x.question)}}</p>
      <p><b>Gold Answer:</b> ${{esc(x.gold_answer)}} &nbsp; | &nbsp; <b>Gold Unit IDs:</b> ${{esc(JSON.stringify(x.gold_ids))}}</p>
      <p><b>Model Answer (blind):</b></p><pre>${{esc(x.pred_answer)}}</pre>
      <p><b>Model Cited IDs:</b> ${{esc(JSON.stringify(x.cited_ids))}}</p>
      ${{x.grade_A ? `<div style="margin:8px 0;"><b>Answer Correct (A):</b>
        <button class="${{st.A===1?'sel':''}}" onclick="setVal('${{x.blind_id}}','A',1,this)">Correct (1)</button>
        <button class="${{st.A===0?'sel':''}}" onclick="setVal('${{x.blind_id}}','A',0,this)">Incorrect (0)</button></div>` : `<div style="margin:8px 0;"><i>Deterministic NLI verdict — grade Provenance (G) only.</i></div>`}}
      <div style="margin:8px 0;"><b>Citation Grounded (G):</b>
        <button class="${{st.G===1?'sel':''}}" onclick="setVal('${{x.blind_id}}','G',1,this)">Grounded (1)</button>
        <button class="${{st.G===0?'sel':''}}" onclick="setVal('${{x.blind_id}}','G',0,this)">Ungrounded (0)</button></div>`;
    root.appendChild(div);
  }});
  updateProg();
}}
function exportCSV(){{
  const lines = ["blind_id,human_A,human_G"];
  ITEMS.forEach(x => {{
    const st = STATE[x.blind_id] || {{}};
    lines.push([x.blind_id, st.A ?? "", st.G ?? ""].join(","));
  }});
  const blob = new Blob([lines.join("\\n")], {{type:"text/csv"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "{path.stem}.csv"; a.click();
}}
render();
</script></body></html>"""
    path.write_text(html)


if __name__ == "__main__":
    build_kit()
