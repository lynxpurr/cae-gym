"""许可卫生 conftest（思路取自开源项目 abaqus_agent，未拷贝代码）。

测试进程从收集时刻起：
1. PATH 剔除一切含 abaqus/simulia/dassaultsystems 的条目；
2. 清空所有 ABA*/ABQ* 前缀环境变量；
3. 真 solver 测试默认 skip，须显式 CAE_REWARD_REAL_SOLVER=1 才运行。

配套哨兵测试 test_hygiene.py 钉死以上三条确实生效。
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

# 仓根入 sys.path：测试免安装直接 import cae_reward
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_SOLVER_PATH_HINT = re.compile(r"(dassaultsystems|simulia|abaqus|abq\d)", re.IGNORECASE)


def _strip_solver_from_path() -> None:
    parts = os.environ.get("PATH", "").split(os.pathsep)
    kept = [p for p in parts if p and not _SOLVER_PATH_HINT.search(p)]
    os.environ["PATH"] = os.pathsep.join(kept)


def _clear_solver_env() -> None:
    for key in list(os.environ):
        if key.upper().startswith(("ABA", "ABQ")):
            del os.environ[key]


# 真 solver 测试是显式 opt-in（CAE_REWARD_REAL_SOLVER=1）：它要用的求解器命令先存下来再清环境，
# 单元测试拿不到，只有 opt-in 的 real_solver 测试经 real_solver_cmd 夹具读取。
_REAL_SOLVER_CMD = os.environ.get("ABAQUS_CMD")

# 在任何测试模块导入前执行（conftest 先于测试模块被加载）
_strip_solver_from_path()
_clear_solver_env()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_solver: 需要真 Abaqus（烧 license token）；CAE_REWARD_REAL_SOLVER=1 才运行")


@pytest.fixture(autouse=True)
def _gate_real_solver(request: pytest.FixtureRequest):
    if request.node.get_closest_marker("real_solver") and \
            os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        pytest.skip("真求解测试未开启（须 CAE_REWARD_REAL_SOLVER=1；会烧 license token）")


@pytest.fixture(scope="session")
def real_solver_cmd() -> str:
    if not _REAL_SOLVER_CMD:
        pytest.skip("真求解测试需要 ABAQUS_CMD")
    return _REAL_SOLVER_CMD
