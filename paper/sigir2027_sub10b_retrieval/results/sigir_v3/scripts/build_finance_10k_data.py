#!/usr/bin/env python3
"""Build clean, self-contained local caches for:
  1. FinanceBench-150 (all 150 public questions + full page-preserving SEC PDF texts)
  2. DocFinQA-100 (exact 100 locked IDs from ood_manifest.json + full ~550k char 10-K texts)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

OUT_DIR = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/data")
PDF_DIR = OUT_DIR / "fb_pdfs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

REPO_DATA = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/repo/data")


def _clean(t: str) -> str:
    t = (t or "").replace("\x00", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def download_and_parse_fb_pdf(doc_name: str) -> tuple[str, list[str] | None, str]:
    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size < 1000:
        url = f"https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{doc_name}.pdf"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 1000:
                return doc_name, None, f"too_small:{len(data)}"
            pdf_path.write_bytes(data)
        except Exception as exc:
            return doc_name, None, f"dl_err:{exc}"

    try:
        cp = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True,
            timeout=30,
        )
        raw = cp.stdout.decode("utf-8", errors="ignore")
        # pdftotext separates PDF pages with form-feed \x0c
        pages = [_clean(p) for p in raw.split("\x0c")]
        if pages and not pages[-1]:
            pages = pages[:-1]
        if not pages:
            return doc_name, None, "empty_pages"
        return doc_name, pages, "ok"
    except Exception as exc:
        return doc_name, None, f"parse_err:{exc}"


def build_financebench_150() -> None:
    out_jsonl = OUT_DIR / "financebench_150.jsonl"
    out_docs = OUT_DIR / "financebench_docs.json"
    if out_jsonl.exists() and out_docs.exists():
        print("FinanceBench-150 cache already exists, skipping.")
        return

    rows = [json.loads(l) for l in open(REPO_DATA / "financebench_merged.jsonl")]
    # Also load split.json to mark the original N=42 locked holdout vs. expanded 108
    split_path = REPO_DATA.parent / "split.json"
    eval42_ids = set()
    if split_path.exists():
        sp = json.loads(split_path.read_text())
        for k in ("eval", "test", "holdout", "financebench_eval"):
            if isinstance(sp.get(k), list):
                for item in sp[k]:
                    if isinstance(item, str):
                        eval42_ids.add(item)
                    elif isinstance(item, dict) and item.get("financebench_id"):
                        eval42_ids.add(item["financebench_id"])

    doc_names = sorted({r["doc_name"] for r in rows})
    print(f"FinanceBench: {len(rows)} questions across {len(doc_names)} unique SEC filings. Downloading & parsing...")

    docs_map: dict[str, list[str]] = {}
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for doc_name, pages, status in ex.map(download_and_parse_fb_pdf, doc_names):
            if pages is not None:
                docs_map[doc_name] = pages
            else:
                failed.append((doc_name, status))

    print(f"Parsed {len(docs_map)}/{len(doc_names)} SEC filings. Failed: {failed[:5]}")
    out_docs.write_text(json.dumps(docs_map))

    written = 0
    with open(out_jsonl, "w") as f:
        for r in rows:
            dn = r["doc_name"]
            pages = docs_map.get(dn)
            if not pages:
                continue
            evs = r.get("evidence") or []
            gold_pages = sorted({
                int(e["evidence_page_num"]) + 1  # FB 0-indexed -> 1-indexed page numbers
                for e in evs
                if e.get("evidence_page_num") is not None
            })
            # Verify whether evidence_page_num in financebench_merged is 0-indexed or 1-indexed by text overlap
            verified_pages = []
            for e in evs:
                pnum = e.get("evidence_page_num")
                ev_txt = (e.get("evidence_text") or "")[:120].lower()
                ev_toks = set(re.findall(r"[a-z0-9]{3,}", ev_txt))
                best_p = None
                best_ov = -1
                if pnum is not None:
                    for cand in (int(pnum), int(pnum) + 1):
                        if 1 <= cand <= len(pages):
                            ptoks = set(re.findall(r"[a-z0-9]{3,}", pages[cand - 1].lower()))
                            ov = len(ev_toks & ptoks)
                            if ov > best_ov:
                                best_ov = ov
                                best_p = cand
                if best_p is not None:
                    verified_pages.append(best_p)
            gold_pages = sorted(set(verified_pages)) or [max(1, min(len(pages), p)) for p in gold_pages]
            gold_evidence_texts = [
                (e.get("evidence_text_full_page") or e.get("evidence_text") or "").strip()
                for e in evs
                if (e.get("evidence_text_full_page") or e.get("evidence_text"))
            ]
            total_chars = sum(len(p) for p in pages)
            qtype = r.get("question_type", "")
            is_numeric = qtype == "metrics-generated" or bool(re.search(r"\d", str(r.get("answer", ""))))
            item = {
                "id": r["financebench_id"],
                "domain": "financebench",
                "company": r.get("company", ""),
                "doc_name": dn,
                "question_type": qtype,
                "is_numeric": is_numeric,
                "in_orig_eval42": r["financebench_id"] in eval42_ids,
                "question": r["question"],
                "gold_answer": r["answer"],
                "gold_pages": gold_pages,
                "gold_evidence_texts": gold_evidence_texts,
                "num_pages": len(pages),
                "total_chars": total_chars,
            }
            f.write(json.dumps(item) + "\n")
            written += 1
    print(f"Wrote {written} FinanceBench items to {out_jsonl}")


def build_docfinqa_100() -> None:
    out_jsonl = OUT_DIR / "docfinqa_100.jsonl"
    if out_jsonl.exists():
        print("DocFinQA-100 cache already exists, skipping.")
        return

    manifest = json.loads((REPO_DATA / "ood/ood_manifest.json").read_text())
    target_ids = manifest["docfinqa"]["ids"]
    idx_map = {int(i.split("_")[-1]): i for i in target_ids}
    print(f"Downloading kensho/DocFinQA test.json from HuggingFace for {len(target_ids)} locked IDs...")
    raw_path = OUT_DIR / "docfinqa_test_raw.json"
    if not raw_path.exists():
        url = "https://huggingface.co/datasets/kensho/DocFinQA/resolve/main/test.json"
        subprocess.run(["curl", "-sL", "-o", str(raw_path), url], check=True)
    data = json.loads(raw_path.read_text())
    print(f"Loaded DocFinQA test.json: {len(data)} rows")

    written = 0
    with open(out_jsonl, "w") as f:
        for idx in sorted(idx_map.keys()):
            row = data[idx]
            ctx = row.get("Context", "") or row.get("context", "")
            prog = row.get("Program", "") or row.get("program", "")
            # Extract numeric operands from gold Program for chunk-level gold evidence localization
            nums = [n for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", str(prog)) if len(n.replace(".", "").replace(",", "")) >= 2]
            item = {
                "id": idx_map[idx],
                "domain": "docfinqa",
                "question": row.get("Question", "") or row.get("question", ""),
                "gold_answer": str(row.get("Answer", "") or row.get("answer", "")),
                "program": str(prog),
                "program_operands": sorted(set(nums)),
                "context": ctx,
                "total_chars": len(ctx),
                "is_numeric": True,
            }
            f.write(json.dumps(item) + "\n")
            written += 1
    print(f"Wrote {written} DocFinQA-100 items to {out_jsonl}")
    # Remove giant raw file after extracting our 100 items to keep disk tidy
    try:
        raw_path.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    build_financebench_150()
    build_docfinqa_100()
