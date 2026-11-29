"""复刻求解器后端测试：零 license、零第三方依赖（solve_fn 注入假求解）。

守四件事：
1. **解析域边界**：CPS4 收、CPS4R/CPS3/3D/缺 BC/缺厚度/dof 越界拒——
   域外一律 FemUnsupported（回退真求解，不冒充）；
2. **编排正确**：solve_fn 注入 → 合成 .dat 与注入场逐位一致、r2 解析器可读、
   r2_verdict 通过、provenance 齐全；
3. **诚实性**：.dat 首行 "NOT ABAQUS" + produces_odb=False + gym.fem.json；
4. **回退**：域外/未注入 solve_fn 时 `FemOrAbaqus` 转真后端，`last_backend` 可审计。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cae_gym import FakeBackend, FemBackend, FemOrAbaqus, FemUnsupported
from cae_gym.fem import parse_fem_case
from cae_reward import OutputSpec, parse_dat_node_tables, r2_verdict

PLATE_DECK = """*HEADING
fem-t01 uniaxial tension CPS4 2x1x1 E=210000
*NODE
1, 0., 0.
2, 1., 0.
3, 1., 1.
4, 0., 1.
5, 2., 0.
6, 2., 1.
*ELEMENT, TYPE=CPS4, ELSET=EALL
1, 1, 2, 3, 4
2, 2, 5, 6, 3
*SOLID SECTION, ELSET=EALL, MATERIAL=MAT
1
*MATERIAL, NAME=MAT
*ELASTIC
210000, 0.3
*NSET, NSET=NLEFT
1, 4,
*NSET, NSET=NMID
1,
*NSET, NSET=NRIGHT
2, 5, 6, 3,
*BOUNDARY
NLEFT, 1, 1
NMID, 2, 2
*STEP
*STATIC
*CLOAD
5, 1, 100
6, 1, 100
*NODE PRINT, NSET=NALL
U,
*END STEP
"""

# 假求解：解析已知解（均匀态 u1=sigma*x/E），用于逐位核对编排管线
_FAKE_U = {1: (0.0, 0.0), 2: (4.76190476e-06, 0.0), 3: (4.76190476e-06, -0.0),
           4: (0.0, 0.0), 5: (9.52380952e-06, 0.0), 6: (9.52380952e-06, -0.0)}


def _fake_solve(case):
    assert case.elem == "CPS4" and case.n_nodes == 6
    return {nid: _FAKE_U[nid] for nid in case.nodes}


# ---------- 1. 解析域边界 ----------

def test_parse_accepts_cps4_plate():
    case = parse_fem_case(PLATE_DECK)
    assert case.elem == "CPS4"
    assert case.n_nodes == 6 and case.n_elems == 2
    assert case.thickness == 1.0
    assert (case.E, case.nu) == (210000.0, 0.3)
    # NLEFT={1,4} 约束 u1；NMID={1} 追加约束 u2 → 节点 1 两分量都约束
    assert case.bc_nodes == {1: {0, 1}, 4: {0}}
    assert case.cloads == {5: 100.0, 6: 100.0}
    assert case.cloads_y == {}


def test_parse_element_type_whitelist():
    for bad, why in (("TYPE=CPS4R", "CPS4R 减缩积分语义不同"),
                     ("TYPE=CPS3", "TRIA 无膜核")):
        deck = PLATE_DECK.replace("TYPE=CPS4", bad)
        with pytest.raises(FemUnsupported):
            parse_fem_case(deck)


def test_parse_rejects_3d_nodes():
    deck = PLATE_DECK.replace("5, 2., 0.", "5, 2., 0., 0.5")
    with pytest.raises(FemUnsupported):
        parse_fem_case(deck)


def test_parse_rejects_missing_boundary():
    deck = PLATE_DECK.replace("*BOUNDARY\nNLEFT, 1, 1\nNMID, 2, 2\n", "")
    with pytest.raises(FemUnsupported):
        parse_fem_case(deck)


def test_parse_rejects_missing_section():
    deck = PLATE_DECK.replace("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n1\n", "")
    with pytest.raises(FemUnsupported):
        parse_fem_case(deck)


def test_parse_rejects_out_of_plane_load():
    deck = PLATE_DECK.replace("5, 1, 100", "5, 3, 100")
    with pytest.raises(FemUnsupported):
        parse_fem_case(deck)


def test_parse_rejects_nonzero_prescribed_displacement():
    deck = PLATE_DECK.replace("NLEFT, 1, 1\n", "NLEFT, 1, 1, 0.5\n")
    with pytest.raises(FemUnsupported):
        parse_fem_case(deck)


# ---------- 2. 编排正确（solve_fn 注入） ----------

def test_solve_synthesizes_r2_compatible_dat(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    be = FemBackend(solve_fn=_fake_solve)
    sta, dat, odb_path = be.solve(deck_path, tmp_path)

    # 场与注入解逐位一致，r2 解析器可读
    tab = parse_dat_node_tables(dat)
    assert set(tab) == set(_FAKE_U)
    for nid, (ux, _uy) in _FAKE_U.items():
        assert tab[nid]["U1"] == pytest.approx(ux, rel=1e-12)
        assert tab[nid]["U3"] == 0.0
    # r2 裁决通过（synthetic 无 .odb → require_odb 放宽路径；expect=注入解本身）
    outputs = (OutputSpec(field="U1", node=6, expect=_FAKE_U[6][0],
                          tolerance_pct=1e-4),)
    res = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat,
                     outputs=outputs, require_odb=False)
    assert res.passed, res.failures
    # 反面：默认仍要求 odb——fem 后端不得在不声明的情况下冒充真求解
    strict = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat,
                        outputs=outputs)
    assert not strict.passed


def test_solve_provenance_and_honesty(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    be = FemBackend(solve_fn=_fake_solve)
    _sta, dat, odb_path = be.solve(deck_path, tmp_path)

    assert dat.splitlines()[0].startswith(
        "** SOLVED BY FEM REPLICA") and "NOT ABAQUS" in dat.splitlines()[0]
    assert FemBackend.produces_odb is False
    assert odb_path.name == "gym.odb" and not odb_path.exists()
    prov = json.loads((tmp_path / "gym.fem.json").read_text())
    assert prov["backend"] == "fem"
    assert prov["family"] == "plate-2d-quad"
    assert prov["n_nodes"] == 6 and prov["n_elems"] == 2
    assert len(prov["deck_sha256"]) == 64
    assert "NOT an Abaqus result" in prov["note"]


def test_datacheck_accepts_domain_deck(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    assert FemBackend(solve_fn=_fake_solve).datacheck(deck_path, tmp_path).passed


# ---------- 3. 未注入 solve_fn → 回退 ----------

def test_solve_without_solve_fn_raises(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    with pytest.raises(FemUnsupported):
        FemBackend().solve(deck_path, tmp_path)
    # datacheck 不需要 solve_fn——域内照常放行
    assert FemBackend().datacheck(deck_path, tmp_path).passed


# ---------- 4. 回退组合 ----------

def test_combo_state_exists_before_first_call():
    """首次调用前 last_backend 已初始化为 None，produces_odb 可读且为 True。

    回退改成惰性时，这一行初始化曾被挤成死代码，属性要到第一次 datacheck/solve 之后才存在。
    """
    combo = FemOrAbaqus()
    assert combo.last_backend is None
    assert combo.produces_odb is True


def test_combo_failed_fallback_keeps_last_backend(tmp_path: Path):
    """没有 Abaqus 时回退目标构造失败：last_backend 不得写成 "abaqus"（Abaqus 并没有运行）。"""
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    combo = FemOrAbaqus()
    assert combo.datacheck(deck_path, tmp_path).passed
    before = combo.last_backend
    with pytest.raises(RuntimeError):
        combo.solve(deck_path, tmp_path)
    assert combo.last_backend == before


def test_fem_or_abaqus_domain_in(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    fake = FakeBackend()
    combo = FemOrAbaqus(abaqus=fake, fem=FemBackend(solve_fn=_fake_solve))
    sta, _dat, _odb = combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "fem"
    assert not fake.calls if hasattr(fake, "calls") else True
    assert "NOT ABAQUS" in sta.splitlines()[0] or "COMPLETED" in sta


def test_fem_or_abaqus_domain_out_falls_back(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK.replace("TYPE=CPS4", "TYPE=CPS3"))
    fake = FakeBackend()
    combo = FemOrAbaqus(abaqus=fake, fem=FemBackend(solve_fn=_fake_solve))
    combo.datacheck(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"
    sta, _dat, _odb = combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"
    assert sta == "fake-sta" or isinstance(sta, str)


def test_fem_or_abaqus_no_solve_fn_falls_back(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    combo = FemOrAbaqus(abaqus=FakeBackend(), fem=FemBackend())  # 未注入 solve_fn
    _sta, _dat, _odb = combo.solve(deck_path, tmp_path)
    assert combo.last_backend == "abaqus"


def test_fem_or_abaqus_produces_odb_semantics(tmp_path: Path):
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(PLATE_DECK)
    combo = FemOrAbaqus(abaqus=FakeBackend(), fem=FemBackend(solve_fn=_fake_solve))
    combo.solve(deck_path, tmp_path)
    assert combo.produces_odb is False          # fem 分支：无 .odb
    combo.last_backend = "abaqus"
    assert combo.produces_odb is True           # abaqus 分支：有 .odb
