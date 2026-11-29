"""episode 胶囊：哈希指纹 + provenance + fail-closed 结果缓存。

动机（abaqus_agent 实录事故）：改 100N→900N 后缓存命中跑了旧 deck 还报
COMPLETED。因此缓存键必须覆盖 (spec, deck, 环境指纹) 全部三元素，且读取时
二次校验——记录内 deck/spec sha 与当前不一致一律视为 miss（fail-closed）。
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .spec import ProblemSpec


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _spec_to_dict(spec: ProblemSpec | dict[str, Any]) -> dict[str, Any]:
    # dict 路径先过 from_dict 物化默认值——保证与对象路径规范形一致
    if isinstance(spec, dict):
        spec = ProblemSpec.from_dict(spec)
    if is_dataclass(spec):
        d = asdict(spec)
        # frozenset 不可 JSON 序列化，转排序列表保证规范形稳定
        def _freeze(o: Any) -> Any:
            if isinstance(o, frozenset):
                return sorted(o)
            if isinstance(o, (set, tuple, list)):
                items = [_freeze(x) for x in o]
                if all(isinstance(x, (int, str)) for x in items) and isinstance(o, (set, tuple)):
                    return sorted(items)
                return items
            if isinstance(o, dict):
                return {k: _freeze(v) for k, v in o.items()}
            return o
        return _freeze(d)
    raise TypeError(f"不支持的 spec 类型: {type(spec)}")


def env_fingerprint(abaqus_version: str | None = None) -> dict[str, str]:
    return {
        "host": platform.node(),
        "system": platform.platform(),
        "abaqus": abaqus_version or "unknown",
    }


def deck_sha256(deck: bytes | str | Path) -> str:
    if isinstance(deck, Path):
        deck = deck.read_bytes()
    if isinstance(deck, str):
        deck = deck.encode("utf-8")
    return _sha256_bytes(deck)


def spec_sha256(spec: ProblemSpec | dict[str, Any]) -> str:
    return _sha256_bytes(_canonical_json(_spec_to_dict(spec)).encode("utf-8"))


def capsule_id(spec: ProblemSpec | dict[str, Any], deck: bytes | str | Path,
               env: dict[str, Any] | None = None) -> str:
    payload = {
        "spec_sha256": spec_sha256(spec),
        "deck_sha256": deck_sha256(deck),
        "env": env if env is not None else env_fingerprint(),
    }
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


def provenance(spec: ProblemSpec | dict[str, Any], deck: bytes | str | Path,
               env: dict[str, Any] | None = None, *,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "capsule_id": capsule_id(spec, deck, env),
        "spec_sha256": spec_sha256(spec),
        "deck_sha256": deck_sha256(deck),
        "env": env if env is not None else env_fingerprint(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extra": extra or {},
    }


class ResultCache:
    """fail-closed 结果缓存：键 = capsule_id，值必须自证 deck/spec sha。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stale_rejects = 0   # 观察 fail-closed 触发次数（防旧 deck 事故的哨兵）

    def _path(self, cid: str) -> Path:
        return self.root / f"{cid}.json"

    def get(self, cid: str, *, deck_sha256: str, spec_sha256: str) -> dict[str, Any] | None:
        p = self._path(cid)
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            self.stale_rejects += 1
            return None
        if rec.get("deck_sha256") != deck_sha256 or rec.get("spec_sha256") != spec_sha256:
            # capsule_id 相同但内容 sha 对不上 = 记录被篡改/写错，宁可重算
            self.stale_rejects += 1
            return None
        return rec

    def put(self, cid: str, record: dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("capsule_id", cid)
        tmp = self._path(cid).with_suffix(".tmp")
        tmp.write_text(_canonical_json(record), encoding="utf-8")
        tmp.replace(self._path(cid))
