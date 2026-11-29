"""许可卫生哨兵：钉死 conftest 的三条防线确实生效。

只要本文件全绿，任何单元测试都不可能无意启动求解器烧 license token。
"""

import os
import shutil


def test_abaqus_not_on_path():
    assert shutil.which("abaqus") is None
    assert shutil.which("abq2024") is None


def test_solver_env_vars_cleared():
    leaked = [k for k in os.environ if k.upper().startswith(("ABA", "ABQ"))]
    assert leaked == []


def test_path_has_no_solver_dirs():
    suspicious = [p for p in os.environ.get("PATH", "").split(os.pathsep)
                  if p and any(h in p.lower() for h in ("simulia", "dassault", "abaqus"))]
    assert suspicious == []
