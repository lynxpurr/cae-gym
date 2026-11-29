"""S4R 壳复刻后端测试：零 license、零第三方依赖（solve_fn 注入假求解）。

守四件事（镜像 test_fem_backend.py，壳特化 = 6-dof BC/载荷 + UR 列）：
1. **解析域边界**：S4R 收；S4/CPS4/C3D8R、缺 BC、缺 *SHELL SECTION、preset、
   非零强制位移、dof 越界拒——域外一律 ShellUnsupported（回退真求解，不冒充）；
   **转动 dof（BC 4–6 / CLOAD 力矩 4–6）在域内**——壳与 2D fem 后端的本质差别；
2. **编排正确**：solve_fn 注入 → 合成 .dat 六分量表与注入场逐位一致、r2 解析器
   可读、r2_verdict 通过（U 与 UR 列都可作 OutputSpec）、provenance 齐全；
3. **诚实性**：.dat 首行 "NOT ABAQUS" + produces_odb=False + gym.shell.json；
4. **回退**：域外/未注入 solve_fn 时 `ShellOrAbaqus` 转真后端，`last_backend` 可审计。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cae_gym import FakeBackend, ShellBackend, ShellOrAbaqus, ShellUnsupported
from cae_gym.shell import parse_shell_case
from cae_reward import OutputSpec, parse_dat_node_tables, r2_verdict

PANEL_DECK = """*HEADING
shell-t01 clamped S4R panel E=210000
*NODE
1, 0., 0., 0.
2, 1., 0., 0.05
3, 1., 1., 0.
4, 0., 1., 0.02
*ELEMENT, TYPE=S4R, ELSET=EALL
1, 1, 2, 3, 4
*SHELL SECTION, ELSET=EALL, MATERIAL=MAT
0.01, 5
*MATERIAL, NAME=MAT
*ELASTIC
210000, 0.3
*NSET, NSET=NROOT
1, 4,
*BOUNDARY
NROOT, 1, 6
*STEP
*STATIC
*CLOAD
2, 3, -10.
3, 5, 2.5
*NODE PRINT, NSET=NALL
U,
*END STEP
"""

# 假求解：已知 6-dof 场（含转角），用于逐位核对编排管线
_FAKE_U = {
    1: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    2: (1.0e-5, -2.0e-6, -2.0e-4, 0.01, 0.02, 0.0),
    3: (1.5e-5, 1.0e-6, -1.8e-4, 0.012, 0.018, -0.001),
    4: (0.0, 0.0, -3.0e-6, 0.004, 0.0, 0.0),
}


def _fake_solve(case):
    assert case.elem == "S4R" and case.n_nodes == 4 and case.n_elems == 1
    assert case.thickness == 0.01
    return {nid: _FAKE_U[nid] for nid in case.nodes}


# ---------- 1. 解析域边界 ----------

def test_parse_accepts_s4r_panel_with_rotational_dofs():
    case = parse_shell_case(PANEL_DECK)
    assert case.elem == "S4R"
    assert case.n_nodes == 4 and case.n_elems == 1
    assert case.thickness == 0.01
    assert (case.E, case.nu) == (210000.0, 0.3)
    # NROOT={1,4} dof 1–6 → 两节点全 6 分量（0-based 0..5）
    assert case.bc_nodes == {1: set(range(6)), 4: set(range(6))}
    # CLOAD：节点 2 dof3=−10；节点 3 dof5=+2.5（力矩，壳域内）
    assert case.cloads[2] == (0.0, 0.0, -10.0, 0.0, 0.0, 0.0)
    assert case.cloads[3] == (0.0, 0.0, 0.0, 0.0, 2.5, 0.0)


def test_parse_element_type_whitelist():
    for bad in ("TYPE=S4", "TYPE=CPS4", "TYPE=C3D8R", "TYPE=S4R5"):
        deck = PANEL_DECK.replace("TYPE=S4R", bad)
        with pytest.raises(ShellUnsupported):
            parse_shell_case(deck)


def test_parse_rejects_missing_boundary():
    deck = PANEL_DECK.replace("*BOUNDARY\nNROOT, 1, 6\n", "")
    with pytest.raises(ShellUnsupported):
        parse_shell_case(deck)


def test_parse_rejects_missing_shell_section():
    deck = PANEL_DECK.replace("*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n0.01, 5\n", "")
    with pytest.raises(ShellUnsupported):
        parse_shell_case(deck)


def test_parse_rejects_preset_and_prescribed_displacement():
    with pytest.raises(ShellUnsupported):
        parse_shell_case(PANEL_DECK.replace("NROOT, 1, 6", "NROOT, ENCASTRE"))
    with pytest.raises(ShellUnsupported):
        parse_shell_case(PANEL_DECK.replace("NROOT, 1, 6", "NROOT, 1, 1, 0.5"))


def test_parse_rejects_dof_out_of_range():
    with pytest.raises(ShellUnsupported):
        parse_shell_case(PANEL_DECK.replace("NROOT, 1, 6", "NROOT, 1, 7"))
    with pytest.raises(ShellUnsupported):
        parse_shell_case(PANEL_DECK.replace("2, 3, -10.", "2, 7, -10."))


# ---------- 2. 编排正确（solve_fn 注入） ----------

def test_solve_synthesizes_r2_compatible_dat(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    be = ShellBackend(solve_fn=_fake_solve)
    sta, dat, odb_path = be.solve(deck_path, tmp_path)

    # 六分量表与注入场逐位一致，r2 解析器可读（U 与 UR 列）
    tab = parse_dat_node_tables(dat)
    assert set(tab) == set(_FAKE_U)
    for nid, vec in _FAKE_U.items():
        for key, val in zip(("U1", "U2", "U3", "UR1", "UR2", "UR3"), vec):
            assert tab[nid][key] == pytest.approx(val, rel=1e-12, abs=0.0)
    outputs = (OutputSpec(field="U3", node=2, expect=_FAKE_U[2][2],
                          tolerance_pct=1e-4),
               OutputSpec(field="UR1", node=3, expect=_FAKE_U[3][3],
                          tolerance_pct=1e-4))
    res = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat,
                     outputs=outputs, require_odb=False)
    assert res.passed, res.failures
    # 反面：默认仍要求 odb——shell 后端不得在不声明的情况下冒充真求解
    strict = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat,
                        outputs=outputs)
    assert not strict.passed


def test_solve_provenance_and_honesty(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    be = ShellBackend(solve_fn=_fake_solve)
    _sta, dat, odb_path = be.solve(deck_path, tmp_path)

    assert dat.splitlines()[0].startswith(
        "** SOLVED BY S4R REPLICA") and "NOT ABAQUS" in dat.splitlines()[0]
    assert ShellBackend.produces_odb is False
    assert odb_path.name == "gym.odb" and not odb_path.exists()
    prov = json.loads((tmp_path / "gym.shell.json").read_text())
    assert prov["backend"] == "shell"
    assert prov["family"] == "shell-s4r"
    assert prov["elem"] == "S4R" and prov["thickness"] == 0.01
    assert prov["n_nodes"] == 4 and prov["n_elems"] == 1
    assert len(prov["deck_sha256"]) == 64
    assert "NOT an Abaqus result" in prov["note"]


def test_datacheck_accepts_domain_deck(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    assert ShellBackend(solve_fn=_fake_solve).datacheck(deck_path, tmp_path).passed


# ---------- 3. 未注入 solve_fn → 回退 ----------

def test_solve_without_solve_fn_raises(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    with pytest.raises(ShellUnsupported):
        ShellBackend().solve(deck_path, tmp_path)
    # datacheck 不需要 solve_fn——域内照常放行
    assert ShellBackend().datacheck(deck_path, tmp_path).passed


# ---------- 4. 回退组合 ----------

def test_combo_state_exists_before_first_call():
    """首次调用前 last_backend 已初始化为 None，produces_odb 可读且为 True。

    回退改成惰性时，这一行初始化曾被挤成死代码，属性要到第一次 datacheck/solve 之后才存在。
    """
    combo = ShellOrAbaqus()
    assert combo.last_backend is None
    assert combo.produces_odb is True


def test_combo_failed_fallback_keeps_last_backend(tmp_path: Path):
    """没有 Abaqus 时回退目标构造失败：last_backend 不得写成 "abaqus"（Abaqus 并没有运行）。"""
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    combo = ShellOrAbaqus()
    assert combo.datacheck(deck_path, tmp_path).passed
    before = combo.last_backend
    with pytest.raises(RuntimeError):
        combo.solve(deck_path, tmp_path)
    assert combo.last_backend == before


def test_shell_or_abaqus_domain_in(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    fake = FakeBackend()
    combo = ShellOrAbaqus(abaqus=fake, shell=ShellBackend(solve_fn=_fake_solve))
    combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "shell"
    assert combo.produces_odb is False          # shell 分支：无 .odb
    combo.last_backend = "abaqus"
    assert combo.produces_odb is True           # abaqus 分支：有 .odb


def test_shell_or_abaqus_domain_out_falls_back(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK.replace("TYPE=S4R", "TYPE=S4"))
    fake = FakeBackend()
    combo = ShellOrAbaqus(abaqus=fake, shell=ShellBackend(solve_fn=_fake_solve))
    combo.datacheck(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"
    combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"


def test_shell_or_abaqus_no_solve_fn_falls_back(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PANEL_DECK)
    combo = ShellOrAbaqus(abaqus=FakeBackend(), shell=ShellBackend())  # 未注入
    combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"
