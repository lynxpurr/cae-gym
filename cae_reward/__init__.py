"""cae_reward: 奖励真值层 R0-R2 原型（M2）。

真值链（判读一切求解结果的唯一依据，不读退出码）：
.inp 生成 → stdout "Abaqus Error" → .sta 自述 → .dat 完整性。
"""

__version__ = "0.1.0"

from .spec import ProblemSpec, LoadSpec, BoundarySpec, MeshSpec, OutputSpec, load_spec
from .inp import parse_inp, DeckIR
from .r0 import check_spec, R0Result
from .r1 import verdict_from_stdout, run_datacheck
from .r2 import parse_sta, parse_dat_node_tables, r2_verdict
from .capsule import capsule_id, provenance, ResultCache

__all__ = [
    "ProblemSpec", "LoadSpec", "BoundarySpec", "MeshSpec", "OutputSpec", "load_spec",
    "parse_inp", "DeckIR",
    "check_spec", "R0Result",
    "verdict_from_stdout", "run_datacheck",
    "parse_sta", "parse_dat_node_tables", "r2_verdict",
    "capsule_id", "provenance", "ResultCache",
]
