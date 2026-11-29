"""Abaqus .inp 关键字级解析器 → 结构化中间表示（DeckIR）。

只解析 R0 规格核对所需的最小集：
集合（*NSET/*ELSET）、载荷（*CLOAD/*DLOAD）、边界（*BOUNDARY）、
材料（*MATERIAL/*ELASTIC/*DENSITY）、单元（*ELEMENT/*ELGEN 计数）、
分析步（*STEP/*STATIC.../*END STEP 闭合性）。

v0 诚实边界：*NGEN/*NFILL 只记录存在不展开节点（M1 基准 deck 全显式节点；
网格轰炸守卫按单元数计，与节点生成无关）；*ELGEN 按方向计数乘积展开；
*BEAM SECTION/*SOLID SECTION 只记录不核对截面参数。
*NSET 的 GENERATE/GEN 式按 起始-终止-步长 展开成员（M5 §2.1：集合目标
cload 的载荷合计须按成员数计总——Abaqus 语义=集合内每节点各施加）；
*NGEN/*NFILL 定义的集合名仍不展开（deck 落点悬空由 dc/R2 终裁）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .spec import BOUNDARY_PRESETS

_FLOAT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([EeDd][-+]?\d+)?$")


def _is_float(tok: str) -> bool:
    return bool(_FLOAT.match(tok.strip()))


def _to_float(tok: str) -> float:
    return float(tok.strip().replace("D", "E").replace("d", "e"))


@dataclass(frozen=True)
class KeywordLine:
    name: str                      # 大写关键字名，如 "ELEMENT"
    params: dict[str, str]         # 大写键；无 '=' 的参数存 "_p0","_p1",...


@dataclass(frozen=True)
class LoadEntry:
    kind: str                      # "cload" | "dload"
    target_raw: str                # 节点号或集合名（原样）
    dof_mags: tuple[tuple[int, float], ...] = ()   # cload
    label: Optional[str] = None    # dload 载荷标签（GRAV/P/...）
    dload_mags: tuple[float, ...] = ()             # dload


@dataclass(frozen=True)
class BoundaryEntry:
    target_raw: str
    dofs: frozenset[int]
    preset: Optional[str] = None
    magnitude: Optional[float] = None   # 非零 = 强制位移（v0 记录为异常面）


@dataclass  # 解析期间原地填充 elastic/density，不可 frozen
class MaterialEntry:
    name: Optional[str]
    elastic: Optional[tuple[float, float]]   # (E, nu)
    density: Optional[float] = None


@dataclass
class DeckIR:
    nodes: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    nsets: dict[str, frozenset[int]] = field(default_factory=dict)
    elsets: dict[str, frozenset[int]] = field(default_factory=dict)
    loads: list[LoadEntry] = field(default_factory=list)
    boundaries: list[BoundaryEntry] = field(default_factory=list)
    materials: list[MaterialEntry] = field(default_factory=list)
    element_types: set[str] = field(default_factory=set)
    explicit_elements: int = 0
    elgen_elements: int = 0
    step_count: int = 0
    endstep_count: int = 0
    procedures: list[str] = field(default_factory=list)
    generative_mesh: bool = False          # 出现 *NGEN/*NFILL/*ELGEN
    anomalies: list[str] = field(default_factory=list)

    @property
    def element_count(self) -> int:
        return self.explicit_elements + self.elgen_elements

    def resolve_nodes(self, target_raw: str) -> frozenset[int]:
        """节点号或集合名 → 节点集合；解析失败抛 KeyError（R0 层转为违规）。"""
        tok = target_raw.strip()
        if _FLOAT.match(tok) and "." not in tok and "E" not in tok.upper():
            return frozenset({int(float(tok))})
        key = tok.upper()
        if key in self.nsets:
            return self.nsets[key]
        raise KeyError(f"无法解析落点 '{target_raw}'（既非节点号也非已定义 *NSET）")


def _split_data(line: str) -> list[str]:
    return [p.strip() for p in line.split(",")]


def parse_inp(text: str | None = None, *, path: str | Path | None = None) -> DeckIR:
    if (text is None) == (path is None):
        raise ValueError("text 与 path 必须给且只给一个")
    if path is not None:
        text = Path(path).read_text(encoding="utf-8", errors="replace")

    ir = DeckIR()
    current_kw: Optional[KeywordLine] = None
    material: Optional[MaterialEntry] = None
    nset_name: Optional[str] = None
    nset_generate: bool = False
    elset_name: Optional[str] = None

    def _parse_keyword(line: str) -> KeywordLine:
        body = line.lstrip("*").strip()
        parts = [p.strip() for p in body.split(",")]
        name = parts[0].upper()
        params: dict[str, str] = {}
        for i, p in enumerate(parts[1:]):
            if not p:
                continue
            if "=" in p:
                k, v = p.split("=", 1)
                params[k.strip().upper()] = v.strip()
            else:
                params[f"_p{i}"] = p.upper()
        return KeywordLine(name=name, params=params)

    def _keyword(line: str) -> None:
        nonlocal current_kw, material, nset_name, nset_generate, elset_name
        kw = _parse_keyword(line)
        current_kw = kw
        nset_name = None
        nset_generate = False
        elset_name = None

        if kw.name == "NSET":
            nset_name = (kw.params.get("NSET") or "").upper()
            if not nset_name:
                ir.anomalies.append("*NSET 缺 NSET= 参数")
            # GENERATE/GEN 是无值旗标参数，_parse_keyword 存为 _pN→值，
            # 须按值域判（按键判恒假——GEN 式会被当字面成员误解析）
            flags = {v.upper() for v in kw.params.values()}
            if "GENERATE" in flags or "GEN" in flags:
                nset_generate = True
        elif kw.name == "ELSET":
            elset_name = (kw.params.get("ELSET") or "").upper()
            if not elset_name:
                ir.anomalies.append("*ELSET 缺 ELSET= 参数")
        elif kw.name == "MATERIAL":
            material = MaterialEntry(name=(kw.params.get("NAME") or "").upper() or None,
                                     elastic=None)
            ir.materials.append(material)
        elif kw.name == "STEP":
            ir.step_count += 1
        elif kw.name in ("END STEP", "ENDSTEP"):   # 教程语料两种拼写都见（tut-012 实录）
            ir.endstep_count += 1
        elif kw.name in ("NGEN", "NFILL", "ELGEN"):
            ir.generative_mesh = True
        elif kw.name in ("STATIC", "DYNAMIC", "MODAL DYNAMIC", "BUCKLE",
                         "FREQUENCY", "VISCO",
                         "COUPLED TEMPERATURE-DISPLACEMENT"):
            # *STATIC 等是关键字行（无数据行），在关键字分支登记
            ir.procedures.append(kw.name)

    def _data(line: str) -> None:
        nonlocal material
        kw = current_kw
        if kw is None:
            ir.anomalies.append(f"关键字块外出现数据行: {line!r}")
            return
        fields = _split_data(line)
        if not any(fields):
            return

        if kw.name == "NODE":
            tok = fields[0]
            if _is_float(tok):
                nid = int(float(tok))
                coords = tuple((_to_float(f) if _is_float(f) else 0.0)
                               for f in fields[1:4])
                while len(coords) < 3:
                    coords = coords + (0.0,)
                ir.nodes[nid] = coords  # type: ignore[assignment]
            else:
                ir.anomalies.append(f"*NODE 数据行首字段非节点号: {line!r}")
        elif kw.name == "NSET" and nset_name and nset_generate:
            # GEN 数据行 = 起始, 终止[, 步长]（步长缺省 1）
            nums = [f for f in fields if f]
            if len(nums) >= 2 and all(_is_float(f) for f in nums[:3]):
                start, end = int(float(nums[0])), int(float(nums[1]))
                step = int(float(nums[2])) if len(nums) >= 3 else 1
                if step < 1:
                    ir.anomalies.append(
                        f"*NSET {nset_name} GENERATE 步长非正: {line!r}")
                else:
                    members = set(range(start, end + 1, step))
                    ir.nsets[nset_name] = frozenset(
                        ir.nsets.get(nset_name, frozenset()) | members)
            else:
                ir.anomalies.append(
                    f"*NSET {nset_name} GENERATE 数据行无法解析: {line!r}")
        elif kw.name == "NSET" and nset_name:
            members: set[int] = set()
            for tok in fields:
                if not tok:
                    continue
                if _is_float(tok):
                    members.add(int(float(tok)))
                elif tok.upper() in ir.nsets:
                    members |= ir.nsets[tok.upper()]
                else:
                    ir.anomalies.append(f"*NSET {nset_name} 含不可解析成员 {tok!r}")
            ir.nsets[nset_name] = frozenset(ir.nsets.get(nset_name, frozenset()) | members)
        elif kw.name == "ELSET" and elset_name:
            members: set[int] = set()
            for tok in fields:
                if not tok:
                    continue
                if _is_float(tok):
                    members.add(int(float(tok)))
                elif tok.upper() in ir.elsets:
                    members |= ir.elsets[tok.upper()]
            ir.elsets[elset_name] = frozenset(ir.elsets.get(elset_name, frozenset()) | members)
        elif kw.name == "ELEMENT":
            etype = (kw.params.get("TYPE") or "").upper()
            if not etype:
                ir.anomalies.append("*ELEMENT 缺 TYPE= 参数")
            else:
                ir.element_types.add(etype)
            ir.explicit_elements += 1
        elif kw.name == "ELGEN":
            # 数据: 种子, n1[, 间距1[, 基数1]], n2[, ...]; 方向计数在第 1,4,7,… 位
            counts = [int(float(f)) for i, f in enumerate(fields[1:]) if i % 3 == 0 and f]
            gen = 1
            for c in counts:
                gen *= max(c, 1)
            ir.elgen_elements += gen
        elif kw.name == "CLOAD":
            target = fields[0]
            # 数值守卫（M5 首跑实录：模型产出算术表达式幅值 '-80.0*5.0'
            # 抛异常炸训练——坏 token 记 anomaly 走 R0 违规，与 NODE 分支
            # 同惯例；Abaqus 数据行本就不支持算术，dc 也会拒）
            if len(fields) == 3 and _is_float(fields[1]) and _is_float(fields[2]):
                ir.loads.append(LoadEntry(
                    kind="cload", target_raw=target,
                    dof_mags=((int(float(fields[1])), _to_float(fields[2])),)))
            elif len(fields) >= 4 and all(_is_float(f) for f in fields[1:]):
                d1, d2 = int(float(fields[1])), int(float(fields[2]))
                mags = [_to_float(f) for f in fields[3:]]
                if len(mags) == d2 - d1 + 1:
                    ir.loads.append(LoadEntry(
                        kind="cload", target_raw=target,
                        dof_mags=tuple((d, m) for d, m in zip(range(d1, d2 + 1), mags))))
                else:
                    ir.anomalies.append(f"*CLOAD 自由度区间与幅值数不匹配: {line!r}")
            else:
                ir.anomalies.append(f"*CLOAD 数据行无法解析: {line!r}")
        elif kw.name in ("DLOAD", "DSLOAD"):  # 面分布载荷 *DSLOAD 数据行同构（tut 语料实录）
            if len(fields) >= 3 and all(_is_float(f) for f in fields[2:]):
                ir.loads.append(LoadEntry(
                    kind=kw.name.lower(), target_raw=fields[0], label=fields[1].upper(),
                    dload_mags=tuple(_to_float(f) for f in fields[2:])))
            else:
                ir.anomalies.append(f"*{kw.name} 数据行无法解析: {line!r}")
        elif kw.name == "BOUNDARY":
            target = fields[0]
            second = fields[1] if len(fields) > 1 else ""
            if second.strip().upper() in BOUNDARY_PRESETS:
                ir.boundaries.append(BoundaryEntry(
                    target_raw=target, dofs=BOUNDARY_PRESETS[second.strip().upper()],
                    preset=second.strip().upper()))
            elif _is_float(second):
                d1 = int(float(second))
                d2 = int(float(fields[2])) if len(fields) > 2 and _is_float(fields[2]) else d1
                mag = _to_float(fields[3]) if len(fields) > 3 and _is_float(fields[3]) else None
                ir.boundaries.append(BoundaryEntry(
                    target_raw=target, dofs=frozenset(range(d1, d2 + 1)), magnitude=mag))
            else:
                ir.anomalies.append(f"*BOUNDARY 数据行无法解析: {line!r}")
        elif kw.name == "ELASTIC" and material is not None:
            if material.elastic is None and len(fields) >= 2 \
                    and all(_is_float(f) for f in fields[:2]):
                material.elastic = (_to_float(fields[0]), _to_float(fields[1]))
        elif kw.name == "DENSITY" and material is not None:
            if material.density is None and fields and _is_float(fields[0]):
                material.density = _to_float(fields[0])

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            _keyword(line)
        else:
            _data(line)

    if ir.step_count != ir.endstep_count:
        ir.anomalies.append(
            f"*STEP/*END STEP 不闭合: {ir.step_count} vs {ir.endstep_count}")
    return ir
