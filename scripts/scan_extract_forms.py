#!/usr/bin/env python3
"""extract_deck 全形态扫描(M4.6 spec §8 修前基线/修后复验通用)。

语料面(真实分布):教程 98/轨迹 45/A 臂 raw/C 臂各轮 raw;
形态面(合成探针):围栏/裸闭合/裸截断/PROBE 尾行/尾缀散文。
产出:矩阵 JSON(output/extract-scan/report.json)+ stdout 摘要。
用法:.venv/bin/python scripts/scan_extract_forms.py [--out output/extract-scan]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.llm import extract_deck  # noqa: E402

PROBE_RE = re.compile(r"^\*\*\s*PROBE\s+(\d+)\s*$", re.M | re.I)


def _has_probe(t: str) -> bool:
    return bool(t and PROBE_RE.search(t))


def scan_real_faces() -> dict:
    faces = {}
    # 教程 98 + 轨迹 45(教师形态,全部裸 deck)
    def sft_assistants(path: Path, filt=None):
        out = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if filt is None or filt(r):
                out.append(r["messages"][1]["content"])
        return out

    faces["tutorial98"] = sft_assistants(REPO / "m45-corpus/sft/train.jsonl") + \
        sft_assistants(REPO / "m45-corpus/sft/heldout.jsonl")
    faces["traj45"] = sft_assistants(
        REPO / "m45-corpus/sft/train-v11.jsonl",
        filt=lambda r: r["cid"].endswith(("-traj-a", "-traj-b")))
    # A 臂 raw(GLM 围栏输出)
    faces["armA-raw"] = [json.loads(f.read_text())["content"]
                         for f in sorted((REPO / "m4-frontier/raw").glob("*.json"))]
    # C 臂各轮 raw(模型输出)
    for run in ("c0-baseline-vllm", "c1-sft-v1-ckpt30",
                "c1-sft-v11-ckpt27", "c1-sft-v11-ckpt27-rp105",
                "c1-sft-v12-ckpt18-rp105"):
        d = REPO / "data/m45" / run / "raw"
        if d.exists():
            faces[f"C-{run}"] = [json.loads(f.read_text())["content"]
                                 for f in sorted(d.glob("*.json"))
                                 if not f.name.startswith(("prompts", "swift"))]

    report = {}
    for name, texts in faces.items():
        n = len(texts)
        fenced = sum(1 for t in texts if "```" in t)
        probe_raw = sum(1 for t in texts if _has_probe(t))
        probe_kept = cut = none_cnt = 0
        for t in texts:
            deck = extract_deck(t)
            if deck is None:
                none_cnt += 1
                continue
            if _has_probe(deck):
                probe_kept += 1
            elif _has_probe(t):
                cut += 1  # raw 有 PROBE、提取后丢失=切尾事件
        report[name] = {"n": n, "fenced": fenced, "bare": n - fenced,
                        "probe_raw": probe_raw, "probe_kept_after_extract": probe_kept,
                        "probe_cut_by_extract": cut, "extract_none": none_cnt}
    return report


BASE_DECK = ("*HEADING\ndemo\n*NODE\n1,0.,0.\n*ELEMENT,TYPE=C3D8\n1,1\n"
             "*STEP\n*STATIC\n*BOUNDARY\n1,1\n*END STEP\n")


def scan_synthetic_probes() -> dict:
    probes = {
        "fenced": "intro\n```inp\n" + BASE_DECK + "```\n",
        "bare_closed": BASE_DECK,
        "bare_probe_tail": BASE_DECK + "** PROBE 9\n",          # 教师形态
        "bare_prose_tail": BASE_DECK + "\nThis closes it.\n",
        "bare_probe_then_prose": BASE_DECK + "** PROBE 9\n\nHope this helps.\n",
        "bare_truncated": "*HEADING\nx\n*NODE\n1,0.,0.\n*ELEMENT\n1,1,2",
        "bare_truncated_probe": "*HEADING\nx\n*NODE\n1,0.,0.\n** PROBE 3\n",
        "prose_with_endstep_literal": BASE_DECK + "\nprose *END STEP in text\n",
    }
    out = {}
    for name, text in probes.items():
        deck = extract_deck(text)
        out[name] = {
            "returned": deck is not None,
            "probe_survives": bool(deck and PROBE_RE.search(deck)),
            "prose_leak": bool(deck and ("closes" in deck or "helps" in deck
                                         or "prose" in deck)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/extract-scan")
    args = ap.parse_args()
    report = {"real_faces": scan_real_faces(),
              "synthetic_probes": scan_synthetic_probes()}
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{'面':22s} {'n':>4s} {'围栏':>4s} {'P(raw)':>7s} {'P(存)':>6s} {'切尾':>4s} {'None':>5s}")
    for name, r in report["real_faces"].items():
        print(f"{name:22s} {r['n']:4d} {r['fenced']:4d} {r['probe_raw']:7d} "
              f"{r['probe_kept_after_extract']:6d} {r['probe_cut_by_extract']:4d} "
              f"{r['extract_none']:5d}")
    print("\n合成形态探针:")
    for name, r in report["synthetic_probes"].items():
        print(f"  {name:28s} ret={int(r['returned'])} probe={int(r['probe_survives'])} "
              f"prose_leak={int(r['prose_leak'])}")


if __name__ == "__main__":
    main()
