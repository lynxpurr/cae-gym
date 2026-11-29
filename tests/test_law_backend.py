"""解析律后端测试：零 license、零第三方依赖。

守三件事：
1. **实现与解析公式一致**（同源公式 → 相对误差应到机器精度）；
2. **诚实性**：合成 .dat 必须自带 "NOT ABAQUS" 横幅 + gym.law.json provenance；
3. **回退**：族不可识别时 `LawOrAbaqus` 必须转真后端，且 `last_backend` 可审计。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cae_gym import FakeBackend, LawBackend, LawOrAbaqus, LawUnsupported
from cae_gym.law import parse_law_case
from cae_reward import ProblemSpec, parse_dat_node_tables, r2_verdict
from problem_gen import families

FIELD_OF_DOF = {1: "U1", 2: "U2", 3: "U3", 4: "UR1", 5: "UR2", 6: "UR3"}


def _item(family: str) -> dict:
    if family == "cantilever":
        return families.cantilever_b31("t-c01", L=100, h=10, E=210000, nu=0.3,
                                       P=-100.0, dof=2)
    if family == "ssbeam":
        return families.ssbeam_b31("t-s01", L=120, h=10, E=210000, nu=0.3,
                                   P=-120.0, frac=0.5)
    if family == "torsion":
        return families.torsion_shaft_b31("t-t01", L=100, d=10, E=210000, nu=0.3,
                                          T=1000.0)
    if family == "tension":
        return families.tension_cps4r("t-x01", Lx=10, Ly=10, t=1.0, sigma=100.0,
                                      E=210000, nu=0.3)
    raise AssertionError(family)


def _solve(item: dict, tmp_path: Path):
    deck = item["deck"]
    deck_path = tmp_path / "deck.inp"
    deck_path.write_text(deck)
    backend = LawBackend()
    return backend, deck_path, backend.solve(deck_path, tmp_path)


# ---------- 1. 实现 ≡ 解析公式 ----------

@pytest.mark.parametrize("family", ["cantilever", "ssbeam", "torsion", "tension"])
def test_scalar_matches_analytic(family, tmp_path):
    item = _item(family)
    _, _, (sta, dat, odb) = _solve(item, tmp_path)

    spec = item["spec"]
    load = spec["loads"][0]
    out = spec["outputs"][0]
    field = FIELD_OF_DOF[int(load["dof"])]
    tables = parse_dat_node_tables(dat)
    got = tables[int(load["target"]["node"])][field]
    rel = abs(got - out["expect"]) / abs(out["expect"])
    # 律与 problem_gen.analytic 同源 → 应到机器精度
    assert rel < 1e-6, f"{family}: {field}={got!r} vs expect={out['expect']!r} ({rel:.2e})"
    assert "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in " ".join(sta.split())


@pytest.mark.parametrize("family", ["cantilever", "ssbeam", "torsion", "tension"])
def test_all_six_fields_present(family, tmp_path):
    """R2 按字段名取数；缺任一列会让下游静默判缺失。"""
    item = _item(family)
    _, _, (_, dat, _) = _solve(item, tmp_path)
    tables = parse_dat_node_tables(dat)
    node = sorted(tables)[0]
    assert set(tables[node]) == {"U1", "U2", "U3", "UR1", "UR2", "UR3"}


# ---------- 2. 诚实性 ----------

def test_provenance_banner_and_sidecar(tmp_path):
    item = _item("cantilever")
    _, _, (_, dat, _) = _solve(item, tmp_path)
    assert dat.splitlines()[0].startswith("** SOLVED BY ANALYTIC LAW")
    assert "NOT ABAQUS" in dat.splitlines()[0]
    meta = json.loads((tmp_path / "gym.law.json").read_text())
    assert meta["backend"] == "law"
    assert meta["family"] == "cantilever_b31"
    assert len(meta["deck_sha256"]) == 64


def test_r2_passes_but_backend_is_law(tmp_path):
    """R2 只读 .sta/.dat 结构——所以必须靠 sidecar 区分来源。"""
    item = _item("cantilever")
    _, _, (sta, dat, _) = _solve(item, tmp_path)
    spec = ProblemSpec.from_dict(item["spec"])
    # 律后端不产 .odb；R2 需显式放宽（env 通过 solver.produces_odb 传这个开关）
    res = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat,
                     outputs=spec.outputs, require_odb=False)
    assert res.passed, res.failures
    # 反面：默认仍要求 odb —— 律后端不得在不声明的情况下冒充真求解
    strict = r2_verdict(odb_path=None, sta_text=sta, dat_text=dat, outputs=spec.outputs)
    assert not strict.passed
    assert json.loads((tmp_path / "gym.law.json").read_text())["backend"] == "law"


# ---------- 3. 识别与回退 ----------

def test_unsupported_family_is_rejected(tmp_path):
    item = _item("cantilever")
    bad = item["deck"].replace("TYPE=B31", "TYPE=C3D8R")
    path = tmp_path / "bad.inp"
    path.write_text(bad)
    with pytest.raises(LawUnsupported):
        parse_law_case(bad)
    verdict = LawBackend().datacheck(path, tmp_path)
    assert not verdict.passed


CIRC_BENDING_DECK = """*HEADING
circular section but bending load (unsupported)
*NODE
1, 0, 0, 0
2, 10, 0, 0
*ELEMENT, TYPE=B31, ELSET=BEAM
1, 1, 2
*MATERIAL, NAME=MAT
*ELASTIC
210000, 0.3
*BEAM SECTION, ELSET=BEAM, MATERIAL=MAT, SECTION=CIRC
5
0., 0., 1.
*NSET, NSET=BASE
1,
*BOUNDARY
1, ENCASTRE
*STEP
*STATIC
*CLOAD
2, 2, 100.
*NODE PRINT, NSET=BASE
U,
*END STEP
"""


def test_circular_section_requires_torsion():
    """圆截面梁只做了扭转解；弯曲载荷必须拒识而非给出错误答案。"""
    with pytest.raises(LawUnsupported, match="扭转"):
        parse_law_case(CIRC_BENDING_DECK)


def test_fallback_backend_switches_to_abaqus(tmp_path):
    """族不可识别 → 必须转真后端，且 last_backend 可审计。"""
    fake = FakeBackend()
    combo = LawOrAbaqus(abaqus=fake)
    bad = tmp_path / "bad.inp"
    bad.write_text(_item("cantilever")["deck"].replace("TYPE=B31", "TYPE=C3D8R"))

    combo.datacheck(bad, tmp_path)
    assert combo.last_backend == "abaqus"
    sta, dat, _ = combo.solve(bad, tmp_path)
    assert combo.last_backend == "abaqus"
    assert "SOLVED BY ANALYTIC LAW" not in dat     # 走的是 FakeBackend 的回放


def test_fallback_backend_keeps_law_for_supported(tmp_path):
    combo = LawOrAbaqus(abaqus=FakeBackend())
    item = _item("ssbeam")
    path = tmp_path / "deck.inp"
    path.write_text(item["deck"])
    verdict = combo.datacheck(path, tmp_path)
    assert verdict.passed and combo.last_backend == "law"
    _, dat, _ = combo.solve(path, tmp_path)
    assert "SOLVED BY ANALYTIC LAW" in dat


def test_combo_state_exists_before_first_call():
    """首次调用前 last_backend 已初始化为 None，produces_odb 可读且为 True。

    回退改成惰性时，这一行初始化曾被挤成死代码，属性要到第一次 datacheck/solve 之后才存在。
    """
    combo = LawOrAbaqus()
    assert combo.last_backend is None
    assert combo.produces_odb is True


def test_combo_failed_fallback_keeps_last_backend(tmp_path: Path):
    """没有 Abaqus 时回退目标构造失败：last_backend 不得写成 "abaqus"（Abaqus 并没有运行）。"""
    deck_path = tmp_path / "bad.inp"
    deck_path.write_text(CIRC_BENDING_DECK)          # 律识别不了的族：datacheck 与 solve 都走回退
    combo = LawOrAbaqus()
    with pytest.raises(RuntimeError):
        combo.datacheck(deck_path, tmp_path)
    assert combo.last_backend is None
    with pytest.raises(RuntimeError):
        combo.solve(deck_path, tmp_path)
    assert combo.last_backend is None


# ---------- 4. 环境级集成 ----------

@pytest.mark.parametrize("pid", ["b1-c01", "b1-s01", "b1-t01", "b1-x01"])
def test_caeenv_end_to_end_via_law(pid):
    """CaeEnv 全回路：R0 → datacheck → solve → R2 全过，且 backend 可审计。"""
    from cae_gym import CaeEnv
    from cae_reward import ProblemSpec
    repo = Path(__file__).resolve().parents[1]
    spec = ProblemSpec.from_dict(
        json.loads((repo / "cases" / "problems" / pid / "spec.json").read_text()))
    deck = (repo / "cases" / "problems" / pid / "deck.inp").read_text()
    solver = LawOrAbaqus(abaqus=FakeBackend())
    result = CaeEnv(spec, backend=solver).step(deck)
    assert result.done, result.feedback
    assert solver.last_backend == "law"
    assert result.info["rel_err_pct"] < 1e-3
