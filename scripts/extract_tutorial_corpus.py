"""教程语料抽取 + R0 级结构质控（不烧 license，纯文本面）。

用法：.venv/bin/python scripts/extract_tutorial_corpus.py --source <txt>
源文件 = AbaqusAgent(LIRAM-LIN) database/raw/ 的 tutorials_details。其内容是 Abaqus 基准问题
手册的转写，不随本仓分发，请自行获取；首次运行拷入 m45-corpus/source/ 并校验 md5。
产物：m45-corpus/{decks/*.inp, cases.jsonl, qc-r0.json, MANIFEST.json}（衍生件不入库）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from corpus.extract import SOURCE_MD5, extract_tutorial_cases  # noqa: E402
from corpus.qc import structural_qc  # noqa: E402
from corpus.sft import SPLIT_RULE, split_of  # noqa: E402

OUT = REPO / "m45-corpus"
SOURCE = OUT / "source" / "AbaqusAgent_tutorials_details.txt"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True,
                    help="上游语料 txt（AbaqusAgent(LIRAM-LIN) database/raw/ 下的 tutorials_details；"
                         "拷入仓内 source/ 后使用，原文不随本仓分发）")
    args = ap.parse_args()

    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        shutil.copy2(args.source, SOURCE)
    digest = md5(SOURCE)
    if digest != SOURCE_MD5:
        sys.exit(f"md5 不符：{digest} ≠ 预期指纹 {SOURCE_MD5}（语料不是预期的那份，人工核后再继续）")

    cases = extract_tutorial_cases(SOURCE.read_text(encoding="utf-8"))
    decks = OUT / "decks"
    decks.mkdir(parents=True, exist_ok=True)

    reports, case_rows = [], []
    for case in cases:
        (decks / f"{case.cid}.inp").write_text(case.deck + "\n", encoding="utf-8")
        rep = structural_qc(case)
        reports.append(rep)
        case_rows.append({
            "cid": case.cid, "name": case.name, "domain": case.domain,
            "category": case.category, "material": case.material,
            "split": split_of(case.cid),
            "r0_pass": rep.passed,
            "description_chars": len(case.description),
            "deck_chars": len(case.deck),
        })

    hard = [r for r in reports if r.hard_fails]
    (OUT / "cases.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in case_rows),
        encoding="utf-8")
    qc = {
        "source_md5": digest,
        "total": len(reports),
        "pass": sum(1 for r in reports if r.passed),
        "hard_fail": sum(1 for r in reports if not r.passed),
        "hard_fail_detail": {r.cid: r.hard_fails for r in hard},
        "advisories": {r.cid: r.advisories for r in reports if r.advisories},
        "reports": {r.cid: {"passed": r.passed, "hard_fails": r.hard_fails,
                            "advisories": r.advisories, "stats": r.stats}
                    for r in reports},
    }
    (OUT / "qc-r0.json").write_text(json.dumps(qc, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    manifest = {
        "source": "AbaqusAgent(LIRAM-LIN) tutorials_details（上游 database/raw/）。其内容是 Abaqus 基准问题手册的转写，不随本仓分发：自行获取该文件后用 scripts/extract_tutorial_corpus.py --source 重建",
        "source_md5": digest,
        "count": len(cases),
        "split_rule": SPLIT_RULE,
        "split": {s: sum(1 for r in case_rows if r["split"] == s)
                  for s in ("train", "heldout")},
        "r0": {"pass": qc["pass"], "hard_fail": qc["hard_fail"]},
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("count", "split", "r0")}, ensure_ascii=False))
    print("hard_fail_detail:", json.dumps(qc["hard_fail_detail"], ensure_ascii=False))


if __name__ == "__main__":
    main()
