"""M5 GRPO 数据集件：messages jsonl + pid 额外列（swift 透传给 ORM 插件）。

首轮 16 题 = batch1 8 + b2-train 8，含已知坏面各 2（spec §4 预注册）：
- batch1 坏面 2 = b1-t04/b1-x04（v1.3 C1 dc 语法败 4 副取 2，s05/x03 备用）
- b2-train 坏面 2 = b2-t01（dcfix 修正过）/b2-t08（dcfix 后仍败=最硬面）
- 其余 12 = 家族均衡的通过面（组内混合出梯度）
泛化列 b2-heldout 8 题一律不进（防污染泛化判据）。
user=render_prompt(pid)（评测题面契约，含 PROBE 协议）；冒烟件 2 题
（1 通过面 + 1 dc 败面）供 1 步冒烟省 license。

用法：.venv/bin/python scripts/build_m5_grpo_dataset.py
产物：data/m5-grpo/{grpo-16.jsonl, grpo-smoke.jsonl, DATASET-GRPO.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_gym.prompts import PARAMS, render_prompt  # noqa: E402

OUT = REPO / "data" / "m5-grpo"

FIRST_RUN = [
    # (pid, 选面理由)
    ("b1-c01", "通过面（c 族）"),
    ("b1-c02", "通过面（c 族）"),
    ("b1-s01", "通过面（s 族）"),
    ("b1-s02", "通过面（s 族）"),
    ("b1-t01", "通过面（t 族）"),
    ("b1-x01", "通过面（x 族）"),
    ("b1-t04", "已知坏面：v1.3 dc 语法败（t 族）"),
    ("b1-x04", "已知坏面：v1.3 dc 语法败（x 族）"),
    ("b2-c01", "通过面（c 族）"),
    ("b2-s03", "通过面（s 族）"),
    ("b2-s04", "通过面（s 族）"),
    ("b2-t03", "通过面（t 族）"),
    ("b2-x01", "通过面（x 族）"),
    ("b2-x02", "通过面（x 族）"),
    ("b2-t01", "已知坏面：batch2 首轮 dc 败→dcfix 修正过"),
    ("b2-t08", "已知坏面：dcfix 后仍败（最硬面）"),
]
SMOKE = ["b1-c01", "b1-t04"]


def round2_pids() -> list[str]:
    """扩量轮 48 题(spec §4:首轮判据绿→全量)=batch1 全 24+b2-train
    全 24;b2-heldout 8 题仍一律不进(heldout_guard)。"""
    b1 = [p["id"] for p in json.loads(
        (REPO / "cases" / "problems" / "MANIFEST.json").read_text())["problems"]]
    b2 = [p["id"] for p in json.loads(
        (REPO / "cases" / "problems-b2" / "MANIFEST.json").read_text())["problems"]
        if p["split"] == "train"]
    assert len(b1) == 24 and len(b2) == 24, (len(b1), len(b2))
    return sorted(b1 + b2)


def _pid_list(pids) -> list[str]:
    return [p for p, _ in pids] if isinstance(pids[0], tuple) else list(pids)


def main() -> None:
    for pid, _ in FIRST_RUN:
        assert pid in PARAMS, f"{pid} 不在 PARAMS（题面契约缺）"
    r2 = round2_pids()
    for pid in r2:
        assert pid in PARAMS, f"{pid} 不在 PARAMS（题面契约缺）"
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = [("grpo-16.jsonl", FIRST_RUN), ("grpo-smoke.jsonl", SMOKE),
                ("grpo-48.jsonl", r2)]
    for name, pids in datasets:
        with (OUT / name).open("w", encoding="utf-8") as f:
            for pid in _pid_list(pids):
                f.write(json.dumps({
                    "messages": [{"role": "user",
                                  "content": render_prompt(pid, PARAMS[pid])}],
                    "pid": pid,
                }, ensure_ascii=False) + "\n")
    manifest = {
        "first_run_pids": [p for p, _ in FIRST_RUN],
        "selection": {p: r for p, r in FIRST_RUN},
        "smoke_pids": SMOKE,
        "round2_pids": r2,
        "round2_note": "扩量轮=题面修后生成(dof6 规则可见+网格 8 对齐,"
                       "2026-10-10);保守超参 lr 5e-7/beta 0.08 自 ckpt85",
        "contract": "messages(user=render_prompt)+pid 列；swift RowPreprocessor "
                    "按批透传 pid → plugins/cae_orm.py CaeDeckReward",
        "heldout_guard": "b2-heldout 8 题（含 b2-x05 真坏面）一律不进训练件",
    }
    (OUT / "DATASET-GRPO.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"first_run": len(FIRST_RUN), "smoke": len(SMOKE)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
