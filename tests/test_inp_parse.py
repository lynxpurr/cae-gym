"""DeckIR 解析器：冒烟三 deck 真实结构逐项断言。"""

from pathlib import Path

import pytest

from cae_reward import parse_inp

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "cases" / "m1-smoke"


@pytest.fixture(scope="module")
def s1():
    return parse_inp(path=CASES / "m1-s1-cantilever-b31.inp")


@pytest.fixture(scope="module")
def s2():
    return parse_inp(path=CASES / "m1-s2-tension-cps4r.inp")


@pytest.fixture(scope="module")
def s3():
    return parse_inp(path=CASES / "m1-s3-ssbeam-b31.inp")


def test_no_anomalies(s1, s2, s3):
    for ir in (s1, s2, s3):
        assert ir.anomalies == []


def test_nsets(s1, s3):
    assert s1.nsets["BASE"] == frozenset({1})
    assert s1.nsets["TIP"] == frozenset({11})
    assert s3.nsets["MID"] == frozenset({11})


def test_nset_generate_expanded():
    """*NSET GENERATE/GEN 式成员展开（M5 §2.1；GEN 缩写为教程语料实录形态，
    如 *NSET,NSET=ZFIX,GEN）。数据行 = 起始, 终止[, 步长]，步长缺省 1。"""
    ir = parse_inp(text="*NSET, NSET=A, GENERATE\n1, 5\n")
    assert ir.nsets["A"] == frozenset({1, 2, 3, 4, 5})
    assert ir.anomalies == []
    ir = parse_inp(text="*NSET,NSET=B,GEN\n2, 10, 2\n")
    assert ir.nsets["B"] == frozenset({2, 4, 6, 8, 10})
    assert ir.anomalies == []
    # 多数据行并入同一集合
    ir = parse_inp(text="*NSET,NSET=C,GEN\n1, 3\n10, 12\n")
    assert ir.nsets["C"] == frozenset({1, 2, 3, 10, 11, 12})
    # 非数值/步长非正 → 解析异常，不炸
    ir = parse_inp(text="*NSET,NSET=D,GEN\n1, x\n")
    assert ir.anomalies and not ir.nsets.get("D")
    ir = parse_inp(text="*NSET,NSET=E,GEN\n5, 9, 0\n")
    assert ir.anomalies and not ir.nsets.get("E")


def test_loads(s1, s2):
    assert len(s1.loads) == 1
    cload = s1.loads[0]
    assert cload.kind == "cload" and cload.target_raw == "11"
    assert cload.dof_mags == ((2, -100.0),)
    assert s1.resolve_nodes(cload.target_raw) == frozenset({11})
    # 集合落点解析：TIP 集合与节点 11 同一目标
    assert s1.resolve_nodes("TIP") == s1.resolve_nodes("11")

    assert len(s2.loads) == 2
    assert all(e.kind == "cload" for e in s2.loads)
    assert s2.loads[0].dof_mags == ((1, 500.0),)
    assert s2.loads[1].dof_mags == ((1, 500.0),)


def test_boundaries_preset_and_ranges(s1, s2, s3):
    assert len(s1.boundaries) == 1
    b = s1.boundaries[0]
    assert b.preset == "ENCASTRE" and b.dofs == frozenset({1, 2, 3, 4, 5, 6})
    assert s1.resolve_nodes(b.target_raw) == frozenset({1})

    # S2: "1, 1, 1" / "1, 2, 2" 区间写法
    assert [(sorted(x.dofs), x.target_raw) for x in s2.boundaries] == \
        [([1], "1"), ([2], "1"), ([1], "4")]
    # S3: "1, 1, 2" 三字段区间
    assert [(sorted(x.dofs), x.target_raw) for x in s3.boundaries] == \
        [([1, 2], "1"), ([2], "21")]


def test_materials(s1):
    assert len(s1.materials) == 1
    m = s1.materials[0]
    assert m.name == "STEEL"
    assert m.elastic == (210000.0, 0.3)


def test_elements_and_steps(s1, s2, s3):
    assert s1.element_types == {"B31"} and s1.element_count == 10
    assert s2.element_types == {"CPS4R"} and s2.element_count == 1
    assert s3.element_types == {"B31"} and s3.element_count == 20
    for ir in (s1, s2, s3):
        assert ir.step_count == 1 and ir.endstep_count == 1
        assert ir.procedures == ["STATIC"]
        assert not ir.generative_mesh


def test_elgen_expansion_counts():
    deck = """*ELEMENT, TYPE=B31, ELSET=BEAM
1, 1, 2
*ELGEN, ELSET=BEAM
1, 10, 1, 2, 5, 1,
*STEP
*STATIC
*END STEP
"""
    ir = parse_inp(text=deck)
    # 方向计数在 ELGEN 数据行第 1、4 位：10 * 5 = 50 生成 + 1 显式
    assert ir.elgen_elements == 50
    assert ir.element_count == 51
    assert ir.generative_mesh


def test_step_unclosed_is_anomaly():
    ir = parse_inp(text="*STEP\n*STATIC\n")
    assert any("*STEP/*END STEP 不闭合" in a for a in ir.anomalies)


def test_cload_arithmetic_magnitude_is_anomaly():
    """M5 首跑实录:模型产出算术表达式幅值('-80.0*5.0',Abaqus 数据行
    不支持算术)——记 anomaly 不抛异常(解析器异常曾炸训练批)。"""
    ir = parse_inp(text="*CLOAD\n2, 1, -80.0*5.0\n")
    assert any("*CLOAD 数据行无法解析" in a for a in ir.anomalies)
    assert ir.loads == []
    ir = parse_inp(text="*CLOAD\n2, x, 100.\n")   # dof 非数值同拦
    assert any("*CLOAD 数据行无法解析" in a for a in ir.anomalies)
