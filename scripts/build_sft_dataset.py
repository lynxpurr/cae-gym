"""SFT 数据集聚合：R0+R1 双质控通过的语料 → ms-swift messages jsonl。

用法：.venv/bin/python scripts/build_sft_dataset.py [v11]
产物：m45-corpus/sft/{train.jsonl, heldout.jsonl, DATASET.json}
     （v11 子命令额外产出 train-v11.jsonl + DATASET-v11.json，v1 件不动）
准入 = R0 结构质控过 AND R1 datacheck 过（教师信号只教验证过的语法）。
排除例逐条留痕于 DATASET.json（复现与审计用）。

v11（预注册，见 docs/training-log.md）：88 教程 train + 45 轨迹副
（A 臂 ok=23 ∪ B 臂 solved_round=1=22，并集=24/24 全覆盖）。
轨迹记录 user=render_prompt(pid)（同评测题面契约），assistant=deck
原文（裸 deck，与教程教师形态一致）；R0 纯函数逐副复验为硬门。

v13（见 docs/training-log.md）：v11 全量 + batch2 轨迹
（首轮+变体轮+纠错轮，train 题only）+ dcfix10 修正轨迹；语法多样
性配额四类目标注入 DATASET-v13.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from corpus.extract import extract_tutorial_cases  # noqa: E402
from corpus.sft import sft_record, write_jsonl  # noqa: E402

OUT = REPO / "m45-corpus"
RESULTS = REPO / "cases" / "problems" / "results"
PROBS = REPO / "cases" / "problems"


def build_tutorial_records() -> tuple[list[dict], list[dict], dict]:
    """v1 教程语料路径（行为不变）：返回 (train, heldout, manifest 基座)。"""
    qc0 = json.loads((OUT / "qc-r0.json").read_text())
    qc1 = json.loads((OUT / "qc-r1.json").read_text())
    cases = {c.cid: c for c in extract_tutorial_cases(
        (OUT / "source" / "AbaqusAgent_tutorials_details.txt").read_text(encoding="utf-8"))}

    records, excluded = [], {}
    for cid in sorted(cases):
        r0 = qc0["reports"].get(cid, {}).get("passed")
        r1 = qc1["results"].get(cid, {}).get("passed")
        if not r0:
            excluded[cid] = {"reason": "r0_hard_fail",
                             "detail": qc0["reports"][cid]["hard_fails"]}
        elif r1 is None:
            excluded[cid] = {"reason": "r1_not_run"}
        elif not r1:
            excluded[cid] = {"reason": "r1_datacheck_fail",
                             "detail": qc1["results"][cid]["errors"][:2]}
        else:
            records.append(sft_record(cases[cid]))

    train = [r for r in records if r["split"] == "train"]
    held = [r for r in records if r["split"] == "heldout"]
    base = {"source_md5": qc0["source_md5"],
            "admission": "r0_pass AND r1_pass",
            "train": len(train), "heldout": len(held),
            "excluded": excluded}
    return train, held, base


def build_trajectory_records() -> tuple[list[dict], dict]:
    """轨迹源 45 副（v11 spec §2）：A 臂 ok 副 + B 臂 solved_round=1 首
    轮副。user=render_prompt(pid) 同题面契约，assistant=deck 原文（裸
    deck）。R0 纯函数逐副复验=硬门（判分面自证；准入本已 R0+solve+R2
    全过，此处复验失败即数据/评分器漂移，须人工排查而非静默剔除）。"""
    from cae_gym.prompts import PARAMS, render_prompt
    from cae_reward import ProblemSpec, parse_inp
    from cae_reward.r0_physical import check_spec_physical

    a_res = json.loads((RESULTS / "m4-frontier-zeroshot-glm53.json").read_text())
    b_res = json.loads((RESULTS / "m4-pipeline-episodes-glm53.json").read_text())
    a_pids = sorted(x["id"] for x in a_res["results"]
                    if x.get("r0_passed") and x.get("solve_ok"))  # ok 字段历史缺陷修正
    b_pids = sorted(x["id"] for x in b_res["results"] if x.get("solved_round") == 1)

    records, r0_reverify, failures = [], {}, []
    for pid, tag, deck_path in (
        [(p, "traj-a", REPO / "m4-frontier" / "decks" / f"{p}.inp") for p in a_pids]
        + [(p, "traj-b", REPO / "m4-pipeline" / "decks" / p / "r01.inp") for p in b_pids]
    ):
        deck = deck_path.read_text(encoding="utf-8", errors="replace")
        spec = ProblemSpec.from_dict(
            json.loads((PROBS / pid / "spec.json").read_text()))
        r0 = check_spec_physical(deck, parse_inp(text=deck), spec)
        key = f"{pid}-{tag}"
        r0_reverify[key] = {"r0_passed": r0.passed,
                            "violations": [str(v) for v in r0.violations]}
        if not r0.passed:
            failures.append(key)
        records.append({
            "cid": key,
            "split": "train",  # 轨迹源与评测集同源，不切 heldout（spec §2）
            "messages": [
                {"role": "user", "content": render_prompt(pid, PARAMS[pid])},
                {"role": "assistant", "content": deck},
            ],
        })
    if failures:
        raise SystemExit(f"R0 复验失败 {len(failures)} 副: {failures} —— "
                         "准入与纯函数复验不一致，排查后再生成")

    union = sorted(set(a_pids) | set(b_pids))
    manifest = {
        "admission": "arm A ok=true (R0+dc+solve+R2 全过) | arm B solved_round=1; "
                     "+ R0 纯函数逐副复验硬门",
        "a_arm_pids": a_pids, "b_arm_pids": b_pids,
        "union_coverage": f"{len(union)}/24",
        "r0_reverify": r0_reverify,
        "record_form": "user=render_prompt(pid)（评测题面契约，含 PROBE 协议）；"
                       "assistant=deck 原文（裸 deck 无围栏，同教程教师形态）",
        "split_policy": "trajectory 全部 train（与评测集同源，切分无意义）",
        "results_files": ["m4-frontier-zeroshot-glm53.json",
                          "m4-pipeline-episodes-glm53.json"],
    }
    return records, manifest


def _syntax_categories(deck: str) -> list[str]:
    """§4.4 语法多样性配额四类目标注(纯文本启发式,入 manifest 供核对)。"""
    u = deck.upper()
    cats = []
    step_at = u.find("*STEP")
    end_at = u.find("*END STEP")
    cloads = [i for i in range(len(u)) if u.startswith("*CLOAD", i)]
    if step_at != -1 and cloads and any(step_at < c < (end_at if end_at != -1 else len(u))
                                        for c in cloads):
        cats.append("cload_in_step")
    nsets_def = set()
    for m in __import__("re").finditer(r"^\*NSET[\s,]+NSET=([\w\-]+)", deck,
                                       __import__("re").M | __import__("re").I):
        nsets_def.add(m.group(1).upper())
    nsets_ref = set()
    for m in __import__("re").finditer(r"NSET=([\w\-]+)", deck, __import__("re").I):
        nsets_ref.add(m.group(1).upper())
    if nsets_def and (nsets_ref - nsets_def):
        cats.append("nset_defined_before_use")
    if any(k in u for k in ("*BEAM SECTION", "*BEAM GENERAL SECTION",
                            "*SOLID SECTION", "*SECTION")):
        cats.append("section_defined")
    if "*UNIT SYSTEM" not in u:
        cats.append("no_unit_system")
    return cats


def build_v13_records() -> tuple[list[dict], dict]:
    """v13=M4.6 扩产数据面(spec §5):v11 轨迹 45 + batch2 三路 + dcfix10。

    batch2 路:首轮+变体轮(v2/v3/v4…)+batch2 纠错轮,准入=results ok=true
    且题 split=train(heldout 轨迹不入训);dcfix10 路:v1.2 rp1.05 列
    R0 过/dc 败的 10 副修正版。全部过 R0 纯函数硬门+四类目标注。"""
    import re as _re
    from cae_gym.prompts import PARAMS, render_prompt
    from cae_reward import ProblemSpec, parse_inp
    from cae_reward.r0_physical import check_spec_physical

    records, r0_reverify, quota = [], {}, {}
    cat_counter: dict[str, int] = {}

    def admit(pid: str, tag: str, deck_path: Path, probs_dir: str):
        deck = deck_path.read_text(encoding="utf-8", errors="replace")
        spec = ProblemSpec.from_dict(
            json.loads((REPO / "cases" / probs_dir / pid / "spec.json").read_text()))
        r0 = check_spec_physical(deck, parse_inp(text=deck), spec)
        key = f"{pid}-{tag}"
        r0_reverify[key] = {"r0_passed": r0.passed,
                            "violations": [str(v) for v in r0.violations]}
        if not r0.passed:
            raise SystemExit(f"v13 R0 硬门失败: {key} —— 准入与复验不一致,排查")
        for c in _syntax_categories(deck):
            cat_counter[c] = cat_counter.get(c, 0) + 1
        records.append({
            "cid": key,
            "split": "train",
            "messages": [
                {"role": "user", "content": render_prompt(pid, PARAMS[pid])},
                {"role": "assistant", "content": deck},
            ],
        })

    b2 = REPO / "cases" / "problems-b2"
    train_pids = {p["id"] for p in json.loads(
        (b2 / "MANIFEST.json").read_text())["problems"] if p["split"] == "train"}

    # batch2:首轮+变体轮(results 文件枚举)+纠错轮
    res_dir = b2 / "results"
    sources: list[tuple[str, Path, str]] = []   # (tag, results, decks_root)
    first = res_dir / "m4-b2-frontier-zeroshot-glm53.json"
    if first.exists():
        sources.append(("b2", first, REPO / "m4-b2-frontier"))
    for f in sorted(res_dir.glob("m4-b2-frontier-zeroshot-glm53-v*.json")):
        sfx = f.stem.split("-")[-1]
        sources.append((f"b2-{sfx}", f, REPO / f"m4-b2-frontier-{sfx}"))
    fx = res_dir / "dcfix-batch2-glm53.json"
    if fx.exists():
        sources.append(("b2-fx", fx, REPO / "m4-b2-frontier-dcfix" / "batch2")

        )
    for tag, res_file, decks_root in sources:
        res = json.loads(res_file.read_text())
        for x in res["results"]:
            # 准入=R0∧solve(spec §4.3 原文;b2-x04-v2 型 R0 误算/物理对
            # 的 deck 按预注册排除,R0 解析盲区另行记录)
            if x.get("r0_passed") and x.get("solve_ok") and x["id"] in train_pids:
                admit(x["id"], tag, decks_root / "decks" / f"{x['id']}.inp",
                      "problems-b2")

    # dcfix10:批 1 题的修正轨迹
    fx1 = REPO / "cases" / "problems" / "results" / "dcfix-dcfix10-glm53.json"
    if fx1.exists():
        res = json.loads(fx1.read_text())
        for x in res["results"]:
            if x.get("ok"):
                admit(x["id"], "b1-fx",
                      REPO / "m4-b2-frontier-dcfix" / "dcfix10" / "decks"
                      / f"{x['id']}.inp", "problems")

    quota = {c: cat_counter.get(c, 0) for c in
             ("cload_in_step", "nset_defined_before_use",
              "section_defined", "no_unit_system")}
    manifest = {
        "batch2_sources": [str(p.name) for _, p, _ in sources],
        "dcfix10": fx1.exists(),
        "records": len(records),
        "syntax_quota": quota,
        "quota_pass": all(v >= 2 for v in quota.values()),
        "r0_reverify": r0_reverify,
    }
    return records, manifest


def main() -> None:
    train, held, base = build_tutorial_records()
    n_train = write_jsonl(train, OUT / "sft" / "train.jsonl")
    n_held = write_jsonl(held, OUT / "sft" / "heldout.jsonl")
    base["train"], base["heldout"] = n_train, n_held
    (OUT / "sft" / "DATASET.json").write_text(
        json.dumps(base, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: base[k] for k in ("train", "heldout", "excluded")},
                     ensure_ascii=False))

    if len(sys.argv) > 1 and sys.argv[1] == "v13":
        traj, tman = build_trajectory_records()
        v13rec, v13man = build_v13_records()
        all_traj = traj + v13rec
        n_v13 = write_jsonl(train + all_traj, OUT / "sft" / "train-v13.jsonl")
        manifest = {"base": base, "trajectory_v11": tman,
                    "expansion_v13": v13man,
                    "train_v13": n_v13,
                    "composition": f"{n_train} tutorial + {len(all_traj)} "
                                   f"trajectory = {n_v13}"}
        (OUT / "sft" / "DATASET-v13.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(json.dumps({"train_v13": n_v13, "v11_traj": len(traj),
                          "v13_new": len(v13rec),
                          "syntax_quota": v13man["syntax_quota"],
                          "quota_pass": v13man["quota_pass"]},
                         ensure_ascii=False))

    if len(sys.argv) > 1 and sys.argv[1] == "v11":
        traj, tmanifest = build_trajectory_records()
        n_v11 = write_jsonl(train + traj, OUT / "sft" / "train-v11.jsonl")
        manifest = {"base": base, "trajectory": tmanifest, "train_v11": n_v11,
                    "heldout_v11": n_held,
                    "composition": f"{n_train} tutorial train + "
                                   f"{len(traj)} trajectory = {n_v11}"}
        (OUT / "sft" / "DATASET-v11.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(json.dumps({"train_v11": n_v11,
                          "trajectory": len(traj),
                          "union_coverage": tmanifest["union_coverage"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
