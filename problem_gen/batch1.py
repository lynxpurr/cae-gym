"""batch1：首批 24 题定义 + 批量发射（spec/deck/MANIFEST）。

用法：python -m problem_gen.batch1 --out cases/problems
切分规则（第一天起生效，写死在 MANIFEST）：sha256(id) 首字节 % 100 < 20 → heldout。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import families

STEEL = {"E": 210000.0, "nu": 0.3}
ALU = {"E": 70000.0, "nu": 0.33}

DEFINITIONS: list[dict[str, Any]] = [
    # cantilever_b31 ×8（含 M1-S1 锚点复现 c1；c8=c1 的网格加密敏感性探针）
    dict(pid="b1-c01", fn="cantilever_b31", L=100, h=10, P=-100.0, dof=2, **STEEL),
    dict(pid="b1-c02", fn="cantilever_b31", L=100, h=10, P=-200.0, dof=2, **STEEL),
    dict(pid="b1-c03", fn="cantilever_b31", L=50, h=8, P=-100.0, dof=2, **STEEL),
    dict(pid="b1-c04", fn="cantilever_b31", L=200, h=12, P=-200.0, dof=2, **STEEL),
    dict(pid="b1-c05", fn="cantilever_b31", L=150, h=10, P=-50.0, dof=2, **ALU),
    dict(pid="b1-c06", fn="cantilever_b31", L=100, h=8, P=-150.0, dof=2, **ALU),
    dict(pid="b1-c07", fn="cantilever_b31", L=150, h=12, P=100.0, dof=3, **STEEL),
    dict(pid="b1-c08", fn="cantilever_b31", L=100, h=10, P=-100.0, dof=2,
         nelem=20, **STEEL),
    # ssbeam_b31 ×6（s1=M1-S3 锚点；s4/s6 非中载）
    dict(pid="b1-s01", fn="ssbeam_b31", L=100, h=10, P=-100.0, frac=0.5, **STEEL),
    dict(pid="b1-s02", fn="ssbeam_b31", L=150, h=10, P=-150.0, frac=0.5, **STEEL),
    dict(pid="b1-s03", fn="ssbeam_b31", L=100, h=12, P=-100.0, frac=0.5, **ALU),
    dict(pid="b1-s04", fn="ssbeam_b31", L=120, h=10, P=-100.0, frac=1 / 3, **STEEL),
    dict(pid="b1-s05", fn="ssbeam_b31", L=200, h=12, P=-200.0, frac=0.5, **STEEL),
    dict(pid="b1-s06", fn="ssbeam_b31", L=180, h=10, P=-80.0, frac=1 / 3, **ALU),
    # torsion_shaft_b31 ×6（LIRAM-LIN 语料短板族，刻意加厚）
    dict(pid="b1-t01", fn="torsion_shaft_b31", L=100, d=10, T=1000.0, **STEEL),
    dict(pid="b1-t02", fn="torsion_shaft_b31", L=100, d=10, T=2000.0, **STEEL),
    dict(pid="b1-t03", fn="torsion_shaft_b31", L=150, d=16, T=5000.0, **STEEL),
    dict(pid="b1-t04", fn="torsion_shaft_b31", L=80, d=8, T=500.0, **ALU),
    dict(pid="b1-t05", fn="torsion_shaft_b31", L=120, d=10, T=-1500.0, **STEEL),
    dict(pid="b1-t06", fn="torsion_shaft_b31", L=200, d=20, T=10000.0, **STEEL),
    # tension_cps4r ×4（x1=M1-S2 锚点；x2/x3 尺寸-材料变体）
    dict(pid="b1-x01", fn="tension_cps4r", Lx=10, Ly=10, t=1.0, sigma=100.0, **STEEL),
    dict(pid="b1-x02", fn="tension_cps4r", Lx=20, Ly=10, t=1.0, sigma=100.0, **STEEL),
    dict(pid="b1-x03", fn="tension_cps4r", Lx=10, Ly=10, t=2.0, sigma=150.0, **ALU),
    dict(pid="b1-x04", fn="tension_cps4r", Lx=15, Ly=5, t=1.0, sigma=80.0, **STEEL),
]

SPLIT_RULE = "int(sha256(id).hexdigest()[:2],16) % 100 < 20 -> heldout"


def split_of(pid: str) -> str:
    return "heldout" if int(hashlib.sha256(pid.encode()).hexdigest()[:2], 16) % 100 < 20 \
        else "train"


def build_all() -> list[dict[str, Any]]:
    out = []
    for d in DEFINITIONS:
        pid, fn = d["pid"], d["fn"]
        kwargs = {k: v for k, v in d.items() if k not in ("pid", "fn")}
        out.append(getattr(families, fn)(pid, **kwargs))
    return out


def emit(out_dir: str | Path) -> dict[str, Any]:
    from cae_reward import ProblemSpec, check_spec, parse_inp  # 生成时即过 R0 自洽

    root = Path(out_dir)
    problems = []
    for item in build_all():
        pid = item["spec"]["id"]
        res = check_spec(parse_inp(text=item["deck"]),
                         ProblemSpec.from_dict(item["spec"]))
        assert res.passed, f"{pid} R0 自洽失败: {[str(v) for v in res.violations]}"
        pdir = root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "spec.json").write_text(
            json.dumps(item["spec"], indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        (pdir / "deck.inp").write_text(item["deck"], encoding="utf-8")
        problems.append({"id": pid, "family": item["family"], "split": split_of(pid)})

    manifest = {
        "batch": "batch1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_rule": SPLIT_RULE,
        "counts": {
            "total": len(problems),
            "train": sum(1 for p in problems if p["split"] == "train"),
            "heldout": sum(1 for p in problems if p["split"] == "heldout"),
            "by_family": {f: sum(1 for p in problems if p["family"] == f)
                          for f in sorted({p["family"] for p in problems})},
        },
        "problems": problems,
    }
    (root / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cases/problems")
    args = ap.parse_args()
    m = emit(args.out)
    print(json.dumps(m["counts"], ensure_ascii=False))
    for p in m["problems"]:
        print(f"  {p['id']}  {p['family']:<20} {p['split']}")
