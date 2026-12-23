#!/usr/bin/env python3
import json
from pathlib import Path

V3 = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3")

# Check LFM2.5 ContractNLI after stripping <think>...</think>
rows = [json.loads(l) for l in open(V3 / "runs/contractnli_lfm25_gold_single/results.jsonl")]
hits = 0
closed = 0
for r in rows:
    p = r["pred_answer"]
    if "</think>" in p:
        closed += 1
        after = p.split("</think>", 1)[1].strip().lower()
        g = r["gold_answer"].strip().lower()
        if g in after[:60] or (g == "not mentioned" and "not" in after[:60]):
            hits += 1
print(f"LFM2.5 ContractNLI gold_single: closed_think={closed}/100, exact_after_think={hits}/100")
print("Sample tail:", repr(rows[0]["pred_answer"][-120:]))

rep = json.load(open(V3 / "sigir_v3_stats_report.json"))

print("\n========== 1. LOOP TAX (Gold vs Generic ReAct & IRHarness) ==========")
for ck, doms in rep["loop_tax"].items():
    print(f"\n[{ck}]")
    for dom, d in doms.items():
        ivg = d.get("irharness_vs_gold", {})
        rvg = d.get("react_vs_gold", {})
        ivr = d.get("irharness_vs_react", {})
        g_p = ivg.get("b_pct", "-")
        i_p = ivg.get("a_pct", "-")
        di = ivg.get("delta_pp", "-")
        pi = ivg.get("p", "-")
        s = f"  {dom:13s} | Gold={g_p}% -> IRH={i_p}% (d={di}pp p={pi})"
        if rvg:
            ra = rvg.get("a_pct")
            rd = rvg.get("delta_pp")
            s += f" | ReAct={ra}% (tax={rd}pp)"
        if ivr:
            s += f" | IRH-ReAct={ivr.get('delta_pp')}pp (p={ivr.get('p')})"
        print(s)

print("\n========== 2. DOC LENGTH CROSSOVER (Qwen3.5 Full-Context vs IRHarness) ==========")
for k, v in rep["doc_length_crossover"].items():
    print(
        f"  {k:18s}: N={v['N']:3d} | FC Acc={v['full_context_Acc']:5.1f}% (G={v['full_context_G_acc']:5.1f}%) "
        f"| IRH Acc={v['irharness_Acc']:5.1f}% (G={v['irharness_G_acc']:5.1f}%) | d={v['delta_Acc']:+5.1f}pp"
    )

print("\n========== 3. RETRIEVAL MATRIX (Qwen3.5 across 5 collections, N=550) ==========")
for dom, arms in rep["retrieval_matrix"]["per_domain"].items():
    print(f"\n  [{dom}]")
    for arm, r in arms.items():
        print(f"    {arm:28s}: Acc={r['Acc']:5.1f}% G-Acc={r['G_acc']:5.1f}% F={r['F']:5.1f}% E={r['E']:5.1f}%")
print("\n  [POOLED vs Active BM25 (N=550), BH-FDR F1]")
for arm, d in rep["retrieval_matrix"]["pooled_vs_bm25"].items():
    a, g, e, aud = d["Acc"], d["G_acc"], d["E"], d["Acc_audit_mistral"]
    print(
        f"    BM25 vs {arm:26s}: N={a['N']} | dAcc={a['delta_pp']:+5.2f}pp (90CI={a['ci90']}, q={a['q_fdr']}) "
        f"| dGAcc={g['delta_pp']:+5.2f}pp (90CI={g['ci90']}, q={g['q_fdr']}) | dE={e['delta_pp']:+5.2f}pp (q={e['q_fdr']}) "
        f"| Mistral_dAcc={aud['delta_pp']:+5.2f}pp"
    )

print("\n========== 3b. 2ND READER (Gemma-4-E4B) ==========")
for dom, arms in rep["second_reader_gemma4"].items():
    print(f"  [{dom}]")
    for arm, r in arms.items():
        print(f"    {arm:26s}: Acc={r['Acc']:5.1f}% G-Acc={r['G_acc']:5.1f}% F={r['F']:5.1f}% E={r['E']:5.1f}%")

print("\n========== 4. PRIMITIVE PROOFS ==========")
for k, v in rep["primitive_proofs"].items():
    print(f"  {k:36s}: {v}")

print("\n========== 4b. SPILLOVER HEATMAP ==========")
for k, v in rep["spillover_heatmap"].items():
    print(f"  {k:36s}: {v}")

print("\n========== 5. STEP A 2x2 DiD INTERACTIONS ==========")
for mtag, doms in rep["step_a_did"].items():
    if isinstance(doms, dict) and "delta_pp" in doms:
        print(f"  [{mtag}] {doms}")
        continue
    if mtag == "qwen35_qasper_control":
        print(f"  [{mtag}] Acc={doms['Acc']} | F={doms['F']}")
        continue
    print(f"\n  [{mtag}]")
    for dom, d in doms.items():
        a, f = d["Acc"], d["F"]
        print(
            f"    {dom:13s} | Acc: U={a['unmod']} C={a['ctx_only']} F={a['fin_only']} Both={a['full']} | DiD={a['did_pp']:+5.1f}pp {a['ci95']} p={a['p']} q={a.get('q_fdr')} "
            f"|| F: U={f['unmod']} C={f['ctx_only']} F={f['fin_only']} Both={f['full']} | DiD={f['did_pp']:+5.1f}pp p={f['p']} q={f.get('q_fdr')}"
        )

print("\n========== 6. DIAGNOSIS-CONFIGURED HARNESS ==========")
for mtag, doms in rep["diagnosis_configured_harness"].items():
    print(f"\n  [{mtag}]")
    for dom, d in doms.items():
        re_r, al_r, dg_r = d["generic_react"], d["always_on"], d["diag_configured"]
        vr = d["diag_vs_react_Acc"]
        va = d["diag_vs_always_Gacc"]
        print(
            f"    {dom:13s} | ReAct={re_r['Acc']:5.1f}%/{re_r['G_acc']:5.1f}% (F={re_r['F']:5.1f}%) "
            f"| Always={al_r['Acc']:5.1f}%/{al_r['G_acc']:5.1f}% (E={al_r['E']:5.1f}%) "
            f"| Diag={dg_r['Acc']:5.1f}%/{dg_r['G_acc']:5.1f}% (E={dg_r['E']:5.1f}%) "
            f"| vsReAct={vr['delta_pp']:+5.1f}pp(p={vr['p']}) | dG_vsAlways={va['delta_pp']:+5.1f}pp(p={va['p']})"
        )

print("\n========== 7. EVIDENCE-TO-FINISH WASTE TURNS ==========")
for k, v in rep["evidence_to_finish"].items():
    print(f"  {k:40s}: {v}")
