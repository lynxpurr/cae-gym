"""R1 datacheck 门：stdout/日志裁决（不读退出码），固定夹具驱动。"""

from pathlib import Path

from cae_reward import verdict_from_stdout

FIX = Path(__file__).resolve().parent / "fixtures"


def test_clean_datacheck_passes():
    log = (FIX / "dc_ok.log").read_text()
    v = verdict_from_stdout(log)
    assert v.completed and v.passed and v.errors == []


def test_abaqus_error_sentence_fails_even_if_completed_marker_present():
    """真值链第一优先级：stdout 出现 "Abaqus Error" 即失败——即便其后
    还有 COMPLETED 字样（拒命令行/半途而废都可能出现混杂输出）。"""
    log = (FIX / "dc_ok.log").read_text() + \
        "\nAbaqus Error: The following file is not readable: deck.inp\n"
    v = verdict_from_stdout(log)
    assert not v.passed
    assert any("Abaqus Error" in e for e in v.errors)


def test_exit_code_zero_with_error_still_fails():
    """钉死"不读退出码"：裁决函数根本不接触退出码——
    构造一个"若信退出码必过"的日志，断言按真值链语义仍拒。"""
    deceptive = "Abaqus JOB fake COMPLETED\n***ERROR: in keyword *ELEMENT, file deck.inp\n"
    v = verdict_from_stdout(deceptive, dat_text="***ERROR: zero pivot\n")
    assert not v.passed and v.errors


def test_no_completed_marker_fails():
    """超时/半途输出（无 COMPLETED 标记）→ 不通过（没检查≠通过）。"""
    v = verdict_from_stdout("Begin Analysis Input File Processor\n(nothing else)")
    assert not v.passed and not v.completed


def test_dat_error_lines_collected():
    v = verdict_from_stdout("Abaqus JOB x COMPLETED",
                            dat_text="line1\n  ***ERROR: NODE SET TIP IS NOT DEFINED\n")
    assert not v.passed
    assert any("TIP" in e for e in v.errors)
