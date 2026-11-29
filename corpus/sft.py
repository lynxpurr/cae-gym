"""SFT 记录构造（ms-swift messages 格式）+ 确定性 held-out 切分。

切分规则与 batch1 同构：sha256(cid) % 100 < 阈值 → heldout（首日起效，
确定性，不随重跑漂移）。教程语料阈值 12（≈12%，语料内格式评测用 held-out）。
"""

from __future__ import annotations

import hashlib
import json

from .extract import TutorialCase

HELDOUT_THRESHOLD = 12
SPLIT_RULE = f"sha256(cid) % 100 < {HELDOUT_THRESHOLD}"


def split_of(cid: str) -> str:
    return "heldout" if int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 100 < HELDOUT_THRESHOLD else "train"


def sft_record(case: TutorialCase) -> dict:
    return {
        "cid": case.cid,
        "split": split_of(case.cid),
        "messages": [
            {"role": "user", "content": case.description},
            {"role": "assistant", "content": case.deck},
        ],
    }


def write_jsonl(records: list[dict], path) -> int:
    import pathlib
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)
