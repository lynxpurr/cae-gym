"""batch2：M4.6 语料扩产题集 32 题（spec §2 网格预注册）。

用法：python -m problem_gen.batch2 --out cases/problems-b2
族配额：cantilever×8 / ssbeam×8 / torsion×10（加密——v1.2 残留死因
t01/t06 均在该族）/ tension×6；切分同 batch1 规则（sha256 首字节%100<20）。
网格轴与 batch1 组合零重复（轴域见 docs/training-log.md）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import families
from .batch1 import ALU, STEEL

DEFINITIONS: list[dict[str, Any]] = [
    # cantilever_b31 ×8（L 60–250 / h 6–16 / P ±50–250 / dof 2-3 / 钢铝交替）
    dict(pid="b2-c01", fn="cantilever_b31", L=60, h=6, P=-50.0, dof=2, **STEEL),
    dict(pid="b2-c02", fn="cantilever_b31", L=80, h=9, P=-120.0, dof=2, **ALU),
    dict(pid="b2-c03", fn="cantilever_b31", L=120, h=14, P=-250.0, dof=2, **STEEL),
    dict(pid="b2-c04", fn="cantilever_b31", L=250, h=16, P=-80.0, dof=2, **ALU),
    dict(pid="b2-c05", fn="cantilever_b31", L=70, h=8, P=60.0, dof=3, **STEEL),
    dict(pid="b2-c06", fn="cantilever_b31", L=150, h=6, P=-180.0, dof=2, **ALU),
    dict(pid="b2-c07", fn="cantilever_b31", L=200, h=9, P=150.0, dof=3, **STEEL),
    dict(pid="b2-c08", fn="cantilever_b31", L=100, h=16, P=-220.0, dof=2, **ALU),
    # ssbeam_b31 ×8（L 80–240 / aL∈{0.25,1/3,0.5,2/3} 节点对齐 / P 40–250）
    dict(pid="b2-s01", fn="ssbeam_b31", L=80, h=8, P=-60.0, frac=0.25, **STEEL),
    dict(pid="b2-s02", fn="ssbeam_b31", L=120, h=10, P=-180.0, frac=1/3, **ALU),
    dict(pid="b2-s03", fn="ssbeam_b31", L=240, h=12, P=-90.0, frac=0.5, **STEEL),
    dict(pid="b2-s04", fn="ssbeam_b31", L=90, h=6, P=-40.0, frac=2/3, **ALU),
    dict(pid="b2-s05", fn="ssbeam_b31", L=160, h=14, P=-250.0, frac=0.25, **STEEL),
    dict(pid="b2-s06", fn="ssbeam_b31", L=200, h=9, P=-120.0, frac=2/3, **ALU),
    dict(pid="b2-s07", fn="ssbeam_b31", L=110, h=16, P=-200.0, frac=0.5, **STEEL),
    dict(pid="b2-s08", fn="ssbeam_b31", L=180, h=8, P=-70.0, frac=0.25, **STEEL),
    # torsion_shaft_b31 ×10（L 40–200 / d 6–20 / T ±200–8000，双向）
    dict(pid="b2-t01", fn="torsion_shaft_b31", L=40, d=6, T=200.0, **STEEL),
    dict(pid="b2-t02", fn="torsion_shaft_b31", L=60, d=8, T=-400.0, **ALU),
    dict(pid="b2-t03", fn="torsion_shaft_b31", L=80, d=12, T=1500.0, **STEEL),
    dict(pid="b2-t04", fn="torsion_shaft_b31", L=100, d=6, T=-300.0, **ALU),
    dict(pid="b2-t05", fn="torsion_shaft_b31", L=120, d=16, T=4000.0, **STEEL),
    dict(pid="b2-t06", fn="torsion_shaft_b31", L=150, d=10, T=-2500.0, **STEEL),
    dict(pid="b2-t07", fn="torsion_shaft_b31", L=180, d=20, T=8000.0, **ALU),
    dict(pid="b2-t08", fn="torsion_shaft_b31", L=200, d=12, T=-6000.0, **STEEL),
    dict(pid="b2-t09", fn="torsion_shaft_b31", L=90, d=18, T=3000.0, **ALU),
    dict(pid="b2-t10", fn="torsion_shaft_b31", L=50, d=14, T=-800.0, **STEEL),
    # tension_cps4r ×6（Lx 50–200 / Ly=Lx/2 / t 2–8 / sigma 30–100）
    dict(pid="b2-x01", fn="tension_cps4r", Lx=50, Ly=25, t=2.0, sigma=50.0, **STEEL),
    dict(pid="b2-x02", fn="tension_cps4r", Lx=80, Ly=40, t=4.0, sigma=80.0, **STEEL),
    dict(pid="b2-x03", fn="tension_cps4r", Lx=100, Ly=50, t=3.0, sigma=40.0, **ALU),
    dict(pid="b2-x04", fn="tension_cps4r", Lx=120, Ly=60, t=5.0, sigma=100.0, **STEEL),
    dict(pid="b2-x05", fn="tension_cps4r", Lx=150, Ly=75, t=6.0, sigma=60.0, **ALU),
    dict(pid="b2-x06", fn="tension_cps4r", Lx=200, Ly=100, t=8.0, sigma=30.0, **STEEL),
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
        "batch": "batch2",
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
    ap.add_argument("--out", default="cases/problems-b2")
    args = ap.parse_args()
    m = emit(args.out)
    print(json.dumps(m["counts"], ensure_ascii=False))
    for p in m["problems"]:
        print(f"  {p['id']}  {p['family']:<20} {p['split']}")
