"""cae_gym 骨架测试：奖励纯函数 + FakeBackend 零 license 全回路 + 守卫。"""

import json
from pathlib import Path

import pytest

from cae_gym import (CaeEnv, FakeBackend, RewardConfig, episode_reward,
                     run_episode, score_round)
from cae_gym.llm import extract_deck
from cae_gym.prompts import render_feedback, render_prompt_for_spec
from cae_reward import ProblemSpec, parse_inp
from cae_reward.r0_physical import check_spec_physical

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"


def _spec(pid="b1-c01") -> ProblemSpec:
    return ProblemSpec.from_dict(json.loads((PROBS / pid / "spec.json").read_text()))


def _deck(pid="b1-c01") -> str:
    return (PROBS / pid / "deck.inp").read_text()


# ---------- 奖励纯函数 ----------

def test_reward_full_pass_round1():
    r0 = check_spec_physical(_deck(), parse_inp(text=_deck()), _spec())
    assert r0.passed

    class _R2:
        passed = True
        sta_completed = True
        values = {"x": 1}
        failures = []

    s = score_round(r0, True, _R2())
    assert s.total == pytest.approx(1.0)
    assert s.layers == {"r0": 1.0, "r1": 1.0, "r2": 1.0}
    assert episode_reward([s], solved_round=1) == pytest.approx(1.0)


def test_reward_zero_load_hard_gate():
    """R0 拦截（零载荷）→ 不给求解机会，只有 R0 部分分且 terminal。"""
    bad = _deck().replace("*CLOAD\n501, 2, -100", "").replace("*CLOAD\n11, 2, -100", "")
    r0 = check_spec_physical(bad, parse_inp(text=bad), _spec())
    assert not r0.passed
    s = score_round(r0, None, None)
    assert s.terminal and s.layers["r1"] == 0.0 and s.layers["r2"] == 0.0
    assert 0 < s.total < 0.2          # 只有 R0 部分分（w=0.2 乘通过比例）


def test_reward_round_decay_and_unsolved():
    cfg = RewardConfig(round_decay=0.9)
    r0 = check_spec_physical(_deck(), parse_inp(text=_deck()), _spec())

    class _R2Fail:
        passed = False
        sta_completed = False
        values = {}
        failures = ["x"]

    fail = score_round(r0, True, _R2Fail(), cfg)
    ok = score_round(r0, True, type("R", (), {"passed": True, "sta_completed": True,
                                              "values": {"x": 1}, "failures": []})(), cfg)
    # 第 2 轮才解出：终奖 = 单轮满分 × 0.9
    assert episode_reward([fail, ok], solved_round=2, cfg=cfg) == pytest.approx(0.9)
    # 未解出：最大轮分 × 0.5
    assert episode_reward([fail, fail], solved_round=None, cfg=cfg) == \
        pytest.approx(fail.total * 0.5)


# ---------- env（FakeBackend，零 license） ----------

def test_env_r0_gate_skips_solver():
    env = CaeEnv(_spec(), backend=FakeBackend())
    env.reset()
    bad = _deck().replace("11, 2, -100", "11, 2, -10")   # 幅值篡改
    res = env.step(bad)
    assert res.info["stage"] == "r0" and not res.done
    assert "loads_total_mismatch" in res.feedback or "R0" in res.feedback


def test_env_fake_full_pass_and_feedback_content():
    env = CaeEnv(_spec(), backend=FakeBackend(solve_ok_cases={"*CLOAD"}))
    obs = env.reset()
    assert "Abaqus 2024 input file" in obs and "PROBE" in obs
    res = env.step(_deck())
    assert res.done and res.info["stage"] == "solve"
    assert res.score.total == pytest.approx(1.0)


def test_env_dc_failure_feedback():
    env = CaeEnv(_spec(), backend=FakeBackend(dc_ok_cases={"__never__"}))
    env.reset()
    res = env.step(_deck())
    assert res.info["stage"] == "datacheck" and not res.done
    assert "datacheck FAILED" in res.feedback


def test_env_parse_crash_becomes_r0_fail(monkeypatch):
    """解析器抛异常的 deck→stage=r0 违规,不炸 episode(M5 首跑实录:
    算术幅值 '-80.0*5.0' 曾炸训练批;judge_one 同惯例宽拦补齐 env 侧)。"""
    import cae_gym.env as env_mod

    def boom(text):
        raise ValueError("could not convert string to float: '-80.0*5.0'")

    monkeypatch.setattr(env_mod, "parse_inp", boom)
    env = CaeEnv(_spec(), backend=FakeBackend())
    env.reset()
    res = env.step(_deck())
    assert res.info["stage"] == "r0" and not res.done
    assert "deck_parse_error" in res.feedback


# ---------- 证据钩子（M5 §2.3：solve 工件 tempdir 清理前留档） ----------

def test_evidence_hook_keeps_solve_artifacts(tmp_path):
    """evidence_dir 注入时，solve 轮工件拷入 rNN/（FakeBackend 契约=只落
    gym.odb：存在什么拷什么，缺 sta/dat 不炸）；R0 败轮不进 tempdir，
    无证据目录。"""
    ev = tmp_path / "evidence"
    env = CaeEnv(_spec(), backend=FakeBackend(solve_ok_cases={"*CLOAD"}),
                 evidence_dir=ev)
    env.reset()
    bad = _deck().replace("11, 2, -100", "11, 2, -10")   # r01: R0 败
    env.step(bad)
    res = env.step(_deck())                               # r02: solve 过
    assert res.done
    assert (ev / "r02" / "gym.odb").read_bytes() == b"fake-odb"
    assert not (ev / "r01").exists()


def test_evidence_hook_no_artifacts_no_dir(tmp_path):
    """dc 败轮且后端无工件落盘 → 不建空目录；默认（不注入）零落盘。"""
    ev = tmp_path / "evidence"
    env = CaeEnv(_spec(), backend=FakeBackend(dc_ok_cases={"__never__"}),
                 evidence_dir=ev)
    env.reset()
    env.step(_deck())
    assert not ev.exists()
    env2 = CaeEnv(_spec(), backend=FakeBackend(solve_ok_cases={"*CLOAD"}))
    env2.reset()
    env2.step(_deck())                     # 默认无 evidence_dir，不落盘
    assert not ev.exists()


def test_judge_keep_evidence_helper(tmp_path):
    """judge 侧助手：evidence/<pid>/ 只拷存在的工件；None=关。"""
    import importlib.util
    spec_m = importlib.util.spec_from_file_location(
        "judge_decks", REPO / "scripts" / "judge_decks.py")
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    wdp = tmp_path / "wd"
    wdp.mkdir()
    (wdp / "m45.sta").write_text("sta")
    (wdp / "m45.odb").write_bytes(b"odb")
    ev = tmp_path / "ev"
    mod._keep_evidence(wdp, ev, "b1-c01")
    assert (ev / "b1-c01" / "m45.sta").read_text() == "sta"
    assert (ev / "b1-c01" / "m45.odb").read_bytes() == b"odb"
    assert not (ev / "b1-c01" / "m45.dat").exists()
    mod._keep_evidence(wdp, None, "b1-c01")   # 关：no-op 不炸


def test_ssbeam_prompt_dof6_rule_visible():
    """M5 ③→C 处置:外部模型复核的结构性发现=dof6 禁区系题面不可见规则
    (ssbeam prompt 只说 translations fixed,R0 对 dof6 一票否决;b2-s06
    惩戒线触发撞的就是这条)。修后题面必须显式声明 DOF 6 FREE;网格
    下限对齐 spec min_elements=8(原题面说 12=声明不一致)。"""
    from cae_gym.prompts import PARAMS, render_prompt
    pid = next(p for p, d in PARAMS.items() if d["fn"] == "ssbeam_b31")
    text = render_prompt(pid, PARAMS[pid])
    assert "DOF 6" in text and "FREE" in text
    assert "at least 8 elements" in text


# ---------- episode（策略脚本 + FakeBackend） ----------

def test_episode_echo_policy_two_rounds():
    """剧本策略：第 1 轮交坏 deck（R0 拒），第 2 轮交参考 deck——两轮收敛。"""
    bad = _deck().replace("11, 2, -100", "11, 2, -10")
    decks = iter([bad, _deck()])
    env = CaeEnv(_spec(), backend=FakeBackend(solve_ok_cases={"*CLOAD"}))
    traj = run_episode(lambda obs: next(decks), _spec(), env=env, max_rounds=5)
    assert traj.solved_round == 2 and len(traj.rounds) == 2
    assert traj.rounds[0].stage == "r0" and traj.rounds[1].stage == "solve"
    assert traj.reward == pytest.approx(1.0 * 0.9)


def test_episode_generation_error_consumes_round():
    def boom(obs):
        raise RuntimeError("api down")

    env = CaeEnv(_spec(), backend=FakeBackend())
    traj = run_episode(boom, _spec(), env=env, max_rounds=2)
    assert traj.solved_round is None
    assert all(r.stage == "generation" for r in traj.rounds)
    assert traj.reward == 0.0


def test_episode_max_rounds_respected():
    bad = _deck().replace("11, 2, -100", "11, 2, -10")
    env = CaeEnv(_spec(), backend=FakeBackend())
    traj = run_episode(lambda obs: bad, _spec(), env=env, max_rounds=3)
    assert traj.solved_round is None and len(traj.rounds) == 3


def test_feedback_renderer_mentions_r0_not_solver():
    bad = _deck().replace("11, 2, -100", "11, 2, -10")
    r0 = check_spec_physical(bad, parse_inp(text=bad), _spec())
    fb = render_feedback(r0=r0)
    assert "NOT solved" in fb and "loads_total_mismatch" in fb


# ---------- R2 数值化反馈（B 臂波次 t04/t05 盲改死循环的修复） ----------

def test_feedback_numeric_on_r2_failure():
    from cae_gym.prompts import render_feedback

    class _R2:
        passed = False
        sta_completed = True
        values = {"U2@N11": {"value": -0.5, "expect": -0.19,
                             "rel_err_pct": -162.7, "tolerance_pct": 3.0}}
        failures = ["U2@N11: rel_err=-162.700% > tol=3.000%"]

    fb = render_feedback(r2=_R2())
    assert "measured -0.5" in fb and "expected -0.19" in fb
    assert "162.70% smaller" in fb          # 方向+幅度（rel<0 = 实测偏小）
    assert "tolerance 3.00%" in fb
    assert "MINIMAL change" in fb           # 锚定指令仍在


def test_r2_values_carry_tolerance_pct(tmp_path):
    from cae_reward import OutputSpec, r2_verdict

    dat = ("N O D E   O U T P U T\n"
           "   THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET TIP\n"
           "       NODE FOOT-  U1             U2\n"
           "            NOTE\n"
           "        11      3.96E-19 -1.9180000E-01\n")
    odb = tmp_path / "fake.odb"
    odb.write_bytes(b"x")
    out = OutputSpec(field="U2", node=11, expect=-0.1918, tolerance_pct=2.5)
    res = r2_verdict(odb, "THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n", dat, [out])
    assert res.passed
    v = res.values["U2@N11"]
    assert v["tolerance_pct"] == 2.5 and abs(v["rel_err_pct"]) < 0.01


class TestExtractDeckBare:
    """裸 deck fallback(SFT 教师形态)——M4.5 C 臂暴露的正则回归防护。"""

    DECK = "*HEADING\nbar\n*NODE\n1,0.,0.\n*ELEMENT,TYPE=C3D8\n1,1\n*STEP\n*STATIC\n*END STEP\n"

    def test_bare_deck_extracted(self):
        assert extract_deck(self.DECK) is not None
        assert "*NODE" in extract_deck(self.DECK)

    def test_bare_deck_with_trailing_prose_stops_at_endstep(self):
        out = extract_deck(self.DECK + "\nThis closes the analysis.\n")
        assert out is not None and "closes" not in out

    def test_unclosed_bare_deck_captured_to_end(self):
        truncated = "*HEADING\nbar\n*NODE\n1,0.,0."
        assert extract_deck(truncated) is not None

    def test_fenced_path_unchanged(self):
        fenced = "intro\n```inp\n*HEADING\nx\n*NODE\n1,0.,0.\n```\n"
        assert extract_deck(fenced) is not None
        assert extract_deck(fenced).startswith("*HEADING")

    def test_non_deck_text_rejected(self):
        assert extract_deck("just prose, no deck here") is None

    # 第二节点交叉验证指出的两条残余边界(2026-10-07):
    # 病态输入下 fallback 会吞散文/R0 下游拦截,此处钉死当前行为防无声漂移。
    def test_edge_prose_containing_endstep_literal(self):
        out = extract_deck(self.DECK + "\nprose mentioning *END STEP in text\n")
        assert out is not None  # 锚到散文里的 *END STEP 行,R0 下游拦

    def test_edge_truncated_with_trailing_prose(self):
        out = extract_deck("*HEADING\nbar\n*NODE\n1,0.,0.\ntruncated prose")
        assert out is not None  # 无闭合步分支吃满含散文,R0 下游拦

    # M4.6 全形态修(spec §8,形态语义版)新增钉死:教师 PROBE 尾行存活。
    # 修前基线(scan_extract_forms):轨迹源 45/45、rp1.05 列 20/24 被切。
    def test_probe_tail_survives_after_endstep(self):
        out = extract_deck(self.DECK + "** PROBE 9\n")
        assert out is not None and out.rstrip().endswith("** PROBE 9")

    def test_probe_survives_with_prose_after_it(self):
        out = extract_deck(self.DECK + "** PROBE 9\n\nHope this helps.\n")
        assert "** PROBE 9" in out and "helps" not in out

    def test_prose_immediately_after_endstep_dropped(self):
        out = extract_deck(self.DECK + "\nfinal answer above\n** PROBE 9\n")
        assert "final answer" not in out  # 散文起点起整段弃(含其后内容)

    def test_extract_rejects_heading_without_nodes(self):
        assert extract_deck("*HEADING\nnothing here\n") is None
