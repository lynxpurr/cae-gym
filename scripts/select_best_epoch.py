#!/usr/bin/env python3
"""SFT 逐 epoch 择优:三格式指标字典序;物理感知指标只打印,不参与比较。

不按 train loss 择优(防过拟合)。字典序(spec §3+v1.2 教训+M4.6 §7):
  1. 围栏块产出率   cae_gym.llm.extract_deck 非 None 的比例
  2. 首行 *HEADING 率 提取 deck 的首个非空行以 *HEADING 开头的比例
  3. 结构质控过率   corpus.qc.structural_qc 复用(硬门底线)
  --physics-heldout:另算 b2-heldout 的 R0 通过数(纯函数零 license;解码 rp1.05/2048tok
     与评测口径一致)并打印,供人工参考;它不参与上面的比较。加上它是因为三格式指标
     对物理退化全盲(8B e2 格式满分 R0 全崩实例);经过见 docs/training-log.md
并列取末 epoch(同分时更晚的 epoch 更可信=更多训练)。

用法:
  scripts/select_best_epoch.py [--run_dir output/m45-sft-v13/run-lora-e5]
  [--heldout m45-corpus/sft/heldout.jsonl] [--max_new_tokens 512]
  [--model <8B 路径>] [--template qwen3_nothinking] [--physics-heldout]

产物:run_dir 旁 select/<ckpt>.jsonl(raw infer)+ select/summary.json;
best checkpoint 路径打 stdout 末行(SELECTED=...)。
"""

from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.llm import extract_deck          # noqa: E402
from corpus.extract import TutorialCase       # noqa: E402
from corpus.qc import structural_qc           # noqa: E402

def _model_default() -> str:
    """基座模型目录：只认环境变量 MODEL，本仓不内置任何本地路径。"""
    model = os.environ.get("MODEL")
    if not model:
        sys.exit("需设环境变量 MODEL 指向本地基座模型目录（或用 --model 传入）")
    return model


def fmt_metrics(rows: list[dict]) -> tuple[float, float, float]:
    """三指标:围栏产出率 / 首行 *HEADING 率 / 结构质控过率。"""
    n = len(rows)
    if not n:
        return (0.0, 0.0, 0.0)
    fence = sum(1 for r in rows if r["deck"] is not None) / n
    heading = sum(1 for r in rows if r["first_heading"]) / n
    qc = sum(1 for r in rows if r["qc_passed"]) / n
    return (fence, heading, qc)


def score_file(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        cid = d.get("cid") or d["messages"][-2]["content"][:60]
        resp = d["response"]
        deck = extract_deck(resp)
        first_heading = False
        qc_passed = False
        if deck is not None:
            first_line = next((l for l in deck.splitlines() if l.strip()), "")
            first_heading = first_line.strip().upper().startswith("*HEADING")
            case = TutorialCase(
                idx=int(cid.split("-")[1]) if cid.startswith("tut-") else 0,
                name=cid, domain="", category="", material="",
                description="heldout", deck=deck,
            )
            qc_passed = structural_qc(case).passed
        rows.append({"cid": cid, "deck": deck, "first_heading": first_heading,
                     "qc_passed": qc_passed})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="output/m45-sft-v1/run-lora-e5")
    ap.add_argument("--heldout", default="m45-corpus/sft/heldout.jsonl")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--model", default=_model_default(),
                    help="基座路径(默认取环境变量 MODEL;v1.2 8B 必传)")
    ap.add_argument("--template", default="qwen3_nothinking",
                    help="swift 模板(8B 原始版非思考语义=qwen3)")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="透传 --enable_thinking true(默认追加 false,"
                         "对齐 8B 非思考训练渲染)")
    ap.add_argument("--physics-heldout", action="store_true",
                    help="另算 problems-b2 heldout 题面的 R0 通过数并打印,"
                         "不参与比较(rp1.05/2048tok)")
    args = ap.parse_args()

    run_dir = REPO / args.run_dir
    ckpts = sorted(run_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    if not ckpts:
        sys.exit(f"no checkpoints under {run_dir}")

    out_dir = run_dir.parent / "select"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 物理指标题源:problems-b2 heldout(轨迹不入训,题面专用)
    phys_pids: list[str] = []
    if args.physics_heldout:
        b2man = json.loads((REPO / "cases" / "problems-b2" / "MANIFEST.json").read_text())
        phys_pids = [p["id"] for p in b2man["problems"] if p["split"] == "heldout"]
        phys_prompt_file = out_dir / "physics-prompts.jsonl"
        from cae_gym.prompts import PARAMS, render_prompt
        phys_prompt_file.write_text("".join(
            json.dumps({"messages": [{"role": "user",
                                      "content": render_prompt(p, PARAMS[p])}]},
                       ensure_ascii=False) + "\n" for p in phys_pids),
            encoding="utf-8")

    def physics_count(ck: Path) -> int:
        from cae_gym.llm import extract_deck as _ed
        from cae_reward import ProblemSpec, parse_inp
        from cae_reward.r0_physical import check_spec_physical
        rfile = out_dir / f"{ck.name}-phys.jsonl"
        if not rfile.exists():
            cmd = [str(REPO / ".venv-swift/bin/swift"), "infer",
                   "--model", str(args.model),
                   "--adapters", str(ck),
                   "--template", args.template,
                   "--enable_thinking", str(args.enable_thinking).lower(),
                   "--val_dataset", str(out_dir / "physics-prompts.jsonl"),
                   "--max_new_tokens", "2048", "--temperature", "0",
                   "--repetition_penalty", "1.05",
                   "--load_data_args", "false",
                   "--result_path", str(rfile)]
            print(f"[infer-phys] {ck.name} x{len(phys_pids)} ...", flush=True)
            subprocess.run(cmd, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        n = 0
        for pid, ln in zip(phys_pids, rfile.read_text().splitlines()):
            if not ln.strip():
                continue
            deck = _ed(json.loads(ln)["response"])
            if not deck:
                continue
            spec = ProblemSpec.from_dict(json.loads(
                (REPO / "cases" / "problems-b2" / pid / "spec.json").read_text()))
            if check_spec_physical(deck, parse_inp(text=deck), spec).passed:
                n += 1
        return n

    summary = []
    for ck in ckpts:
        result = out_dir / f"{ck.name}.jsonl"
        if not result.exists():
            cmd = [str(REPO / ".venv-swift/bin/swift"), "infer",
                   "--model", str(args.model),
                   "--template", args.template,
                   "--enable_thinking", str(args.enable_thinking).lower(),
                   "--adapters", str(ck),
                   "--val_dataset", str(REPO / args.heldout),
                   "--max_new_tokens", str(args.max_new_tokens),
                   "--temperature", "0",
                   "--load_data_args", "false",
                   "--result_path", str(result)]
            print(f"[infer] {ck.name} ...", flush=True)
            subprocess.run(cmd, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = score_file(result)
        m = fmt_metrics(rows)
        phys = physics_count(ck) if phys_pids else 0
        summary.append({"ckpt": ck.name, "path": str(ck),
                        "fence_rate": m[0], "heading_rate": m[1],
                        "qc_pass_rate": m[2], "physics_r0": phys,
                        "n": len(rows)})
        print(f"  fence={m[0]:.2f} heading={m[1]:.2f} qc={m[2]:.2f} "
              f"physR0={phys}/{len(phys_pids) if phys_pids else 0} (n={len(rows)})",
              flush=True)

    # 字典序择优;并列取末 epoch(sorted 稳定,> 比较使同分保留后者)
    best = summary[0]
    for s in summary[1:]:
        if (s["fence_rate"], s["heading_rate"], s["qc_pass_rate"]) >= \
           (best["fence_rate"], best["heading_rate"], best["qc_pass_rate"]):
            best = s

    (out_dir / "summary.json").write_text(
        json.dumps({"entries": summary, "selected": best}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"SELECTED={best['path']}")


if __name__ == "__main__":
    main()
