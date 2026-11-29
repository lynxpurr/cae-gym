"""AbaqusAgent(LIRAM-LIN) 教程语料抽取：txt 104 块 → 结构化 TutorialCase。

源文件结构（2026-10-03 存档实测 104 块，md5 7f611dfe6dca8cd23ab47286e33e681b，
取自上游 database/raw/）：
  <case_begin>
  <index> case name/domain/category/material </index>
  <file_content>
  <problem_description> … </problem_description>
  <input_file> … </input_file>
  </file_content>
  </case_end>

已知畸形（1 例）：块 89 描述开标签缺 ">"（文字完整）——lenient 恢复文本并记
advisory，不丢例。结构偏离已知容差即 fail loud（语料漂移必须显式暴露）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CASE_BEGIN = "<case_begin>"
CASE_END = "</case_end>"

SOURCE_MD5 = "7f611dfe6dca8cd23ab47286e33e681b"


@dataclass(frozen=True)
class TutorialCase:
    idx: int                                  # 1-based 块序
    name: str
    domain: str
    category: str
    material: str
    description: str
    deck: str
    advisories: tuple[str, ...] = ()          # 抽取层容差记录（不拦截）

    @property
    def cid(self) -> str:
        return f"tut-{self.idx:03d}"


def _field(block: str, key: str, idx: int) -> str:
    m = re.search(rf"^\s*case {re.escape(key)}:\s*(.+?)\s*$", block, re.M)
    if not m:
        raise ValueError(f"case #{idx}: index 缺字段 'case {key}'")
    return m.group(1).strip()


def _extract_section(block: str, idx: int, tag: str) -> tuple[str, bool]:
    """取 <tag>…</tag> 正文；返回 (正文, 是否走了 lenient 恢复)。

    lenient 分支只覆盖已知畸形：开标签行末缺 ">"（块 89 实录）。
    开标签后换行可选（块 86 实录：内容与标签同行）、闭合标签不锚定行首
    （块 82 实录：内联在正文末尾）——deck/描述正文不含标签串，
    非贪婪首闭合即正确边界。
    """
    close = "</" + tag[1:]
    strict = re.search(rf"^{re.escape(tag)}>[ \t]*\r?\n?(.*?){re.escape(close)}>",
                       block, re.S | re.M)
    if strict:
        return strict.group(1).strip(), False
    lenient = re.search(rf"^{re.escape(tag)}[ \t]*\r?\n?(.*?){re.escape(close)}>",
                        block, re.S | re.M)
    if lenient:
        return lenient.group(1).strip(), True
    raise ValueError(f"case #{idx}: 无法定位 {tag}>…</{tag}> 段")


def extract_tutorial_cases(text: str) -> list[TutorialCase]:
    blocks = text.split(CASE_BEGIN)[1:]
    cases: list[TutorialCase] = []
    for i, block in enumerate(blocks, start=1):
        if CASE_END not in block:
            raise ValueError(f"case #{i}: 块缺 {CASE_END}")
        desc, malformed = _extract_section(block, i, "<problem_description")
        deck, deck_lenient = _extract_section(block, i, "<input_file")
        if deck_lenient:
            raise ValueError(f"case #{i}: input_file 开标签畸形（未见过该变体，须人工核）")
        if not deck:
            raise ValueError(f"case #{i}: input_file 为空")
        advisories: tuple[str, ...] = ()
        if malformed:
            advisories += ("malformed_description_tag",)
        if not desc.strip():
            advisories += ("empty_description",)
        cases.append(TutorialCase(
            idx=i,
            name=_field(block, "name", i),
            domain=_field(block, "domain", i),
            category=_field(block, "category", i),
            material=_field(block, "material", i),
            description=desc, deck=deck, advisories=advisories,
        ))
    return cases
