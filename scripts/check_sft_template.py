#!/usr/bin/env python3
"""M4.5 SFT 模板对拍：2507 官方 jinja 渲染 vs swift qwen3_nothinking（文本+掩码边界）。

做法：
样本取数据集首 2+尾 2 行（v1.1 起 train 尾部=轨迹记录，覆盖新数据形态）；
ref/swift 两侧同 venv 跑（.venv-swift 内含 transformers）。跑训练前必做——
裸 encode 有空 think 块"假红"陷阱，本对拍即防它。

用法：.venv-swift/bin/python scripts/check_sft_template.py [--dataset m45-corpus/sft/train-v11.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
def _model_default() -> str:
    """基座模型目录：只认环境变量 MODEL，本仓不内置任何本地路径。"""
    model = os.environ.get("MODEL")
    if not model:
        sys.exit("需设环境变量 MODEL 指向本地基座模型目录（或用 --model 传入）")
    return model
TRAIN = REPO / "m45-corpus" / "sft" / "train.jsonl"


def _pick_rows(path: Path) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    picked = rows[:2] + rows[-2:]
    seen, uniq = set(), []
    for r in picked:  # <4 行数据集时首尾可能重叠
        if r["cid"] not in seen:
            seen.add(r["cid"])
            uniq.append(r)
    return uniq


def _ref(tok, path: Path) -> list[dict]:
    out = []
    for row in _pick_rows(path):
        msgs = row["messages"]
        prompt = tok.apply_chat_template(msgs[:1], tokenize=False,
                                         add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        assert full.startswith(prompt), "jinja 模板不连续（不应发生）"
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
        cut = next((i for i, (s, _) in enumerate(enc["offset_mapping"])
                    if s >= len(prompt)), len(enc["input_ids"]))
        out.append({"cid": row["cid"], "prompt": prompt, "full": full, "cut": cut})
    return out


def main() -> int:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=TRAIN,
                    help="对拍数据集(默认 v1 train.jsonl;v1.1 传 train-v11.jsonl)")
    ap.add_argument("--model", default=_model_default(),
                      help="基座本地路径(默认取环境变量 MODEL;模型变更时必传,如 Qwen3-8B)")
    ap.add_argument("--template", default="qwen3_nothinking",
                    help="swift 模板名(8B 原始版非思考模式官方语义=qwen3,"
                         "对拍见 v1.2 spec §2)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    refs = _ref(tok, args.dataset)

    from swift.model import get_processor
    from swift.template import get_template

    processor = get_processor(args.model)
    decode_tok = processor if hasattr(processor, "decode") else processor.tokenizer
    template = get_template(processor, max_length=8192,
                            template_type=args.template)
    template.init_processor(processor)
    template.set_mode("train")

    rows = {r["cid"]: r for r in _pick_rows(args.dataset)}
    ok_text = ok_mask = True
    detail = []
    for ref in refs:
        row = rows[ref["cid"]]
        enc = template.encode({"messages": row["messages"]})
        text = decode_tok.decode(enc["input_ids"], skip_special_tokens=False)
        if text != ref["full"]:
            ok_text = False
            i = next((k for k, (a, b) in enumerate(zip(text, ref["full"]))
                      if a != b), min(len(text), len(ref["full"])))
            detail.append(f"{ref['cid']}: 文本首差@{i} "
                          f"swift={text[max(0, i-30):i+30]!r} ref={ref['full'][max(0, i-30):i+30]!r}")
        boundary = sum(1 for v in enc["labels"] if v == -100)
        if boundary != ref["cut"]:
            ok_mask = False
            detail.append(f"{ref['cid']}: 掩码边界 swift={boundary} ref={ref['cut']}")
    print(f"文本逐字相等: {ok_text} | 掩码边界相等: {ok_mask}")
    for d in detail:
        print(f"  - {d}")
    print(f"结论：" + (f"✓ {args.template} 对拍绿，可训练" if ok_text and ok_mask
                      else "✗ 有偏差——先适配再训练（勿裸跑 sft）"))
    return 0 if ok_text and ok_mask else 1


if __name__ == "__main__":
    raise SystemExit(main())
