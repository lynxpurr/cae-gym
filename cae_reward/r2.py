r"""R2 真值解析器：.sta 自述 + .dat 节点表 + 收敛裁决。

两条已实证的解析规格（M1 双机踩明的坑）：
1. .dat 表头是间隔字符排版（"N O D E   O U T P U T"）——按去空格归一识别节，
   不做朴素 grep；
2. "THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET ..." 说明行
   会打断朴素表格状态机——数据行按行首节点号宽松匹配
   （^\s*<节点号>\s+<浮点…>），说明行/MAXIMUM/AT NODE 行天然不误配。

裁决：.odb 存在且非空 + .sta "THE ANALYSIS HAS COMPLETED SUCCESSFULLY"
+ 请求的输出值在容差内。不读退出码。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .spec import OutputSpec

_STA_COMPLETED = "THEANALYSISHASCOMPLETEDSUCCESSFULLY"
_STA_NOT_COMPLETED = "THEANALYSISHASNOTBEENCOMPLETED"
_NODE_OUTPUT_HEADER = "NODEOUTPUT"
_FIELD_TOKEN = re.compile(r"^[A-Z]+\d+$")
_DATA_ROW = re.compile(r"^\s*(\d+)((?:\s+[-+0-9.EeDd]+)+)\s*$")


@dataclass
class StaResult:
    completed: bool
    aborted: bool = False
    raw_last: str = ""


def parse_sta(text: str) -> StaResult:
    norm = "".join(text.upper().split())
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return StaResult(
        completed=_STA_COMPLETED in norm,
        aborted=("ABORTED" in norm) or (_STA_NOT_COMPLETED in norm),
        raw_last=lines[-1] if lines else "")


def _norm_line(line: str) -> str:
    return "".join(line.upper().split())


def parse_dat_node_tables(text: str) -> dict[int, dict[str, float]]:
    """提取全部节点输出表 → {node_id: {field: value}}。

    多表合并（多步/多集合）；同节点同字段后表覆盖前表。
    """
    tables: dict[int, dict[str, float]] = {}
    fields: list[str] = []
    in_section = False

    for line in text.splitlines():
        norm = _norm_line(line)
        if norm == _NODE_OUTPUT_HEADER:
            in_section = True
            fields = []
            continue
        if not in_section:
            continue
        if norm.startswith("THEFOLLOWINGTABLE"):
            # 集合说明行：只起破坏朴素状态机的作用，跳过但保持节内
            continue
        if norm in ("",):
            continue
        stripped = line.strip()
        # 列头行：NODE FOOT- U1 U2 ...（含 NOTE 续行）
        if not _DATA_ROW.match(line) and not stripped[0].isdigit():
            tokens = [t for t in stripped.split()
                      if _FIELD_TOKEN.match(t.replace("-", ""))]
            if tokens:
                fields = tokens
            continue
        m = _DATA_ROW.match(line)
        if m and fields:
            node = int(m.group(1))
            values = [float(v.replace("D", "E").replace("d", "e"))
                      for v in m.group(2).split()]
            if len(values) == len(fields):
                row = tables.setdefault(node, {})
                row.update(zip(fields, values))
    return tables


@dataclass
class R2Result:
    passed: bool
    sta_completed: bool
    odb_ok: bool = False
    values: dict[str, dict[str, object]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def r2_verdict(odb_path: str | Path | None, sta_text: str, dat_text: str,
               outputs: list[OutputSpec] | tuple[OutputSpec, ...],
               require_odb: bool = True) -> R2Result:
    """R2 裁决。

    `require_odb=False` 供**解析律后端**使用：它不产出 .odb（也不该伪造一个），
    可信度改由 `gym.law.json` provenance 承担。默认 True 保持既有行为不变。
    """
    failures: list[str] = []
    odb_ok = not require_odb
    if require_odb:                      # 不要求 odb 时不要用存在性把 odb_ok 打回去
        odb_ok = False
        if odb_path is not None:
            p = Path(odb_path)
            odb_ok = p.exists() and p.stat().st_size > 0
        if not odb_ok:
            failures.append(f".odb 缺失或为空: {odb_path}")

    sta = parse_sta(sta_text)
    if not sta.completed:
        failures.append(f".sta 未声明完成: {sta.raw_last!r}")
    if sta.aborted:
        failures.append(".sta 声明中止/未完成")

    tables = parse_dat_node_tables(dat_text)
    values: dict[str, dict[str, object]] = {}
    for out in outputs:
        got = tables.get(out.node, {}).get(out.field.upper())
        if got is None:
            failures.append(f"输出缺失: {out.field}@N{out.node}")
            continue
        rel = (got - out.expect) / abs(out.expect) * 100.0
        values[f"{out.field}@N{out.node}"] = {
            "value": got, "expect": out.expect, "rel_err_pct": rel,
            "tolerance_pct": out.tolerance_pct,
            "within_tol": abs(rel) <= out.tolerance_pct}
        if abs(rel) > out.tolerance_pct:
            failures.append(
                f"{out.field}@N{out.node}: rel_err={rel:.3f}% > tol={out.tolerance_pct}%")

    return R2Result(passed=(not failures and sta.completed and odb_ok),
                    sta_completed=sta.completed, odb_ok=odb_ok,
                    values=values, failures=failures)
