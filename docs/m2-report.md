# M2 验收报告：奖励真值层 R0–R2 原型（2026-10-06，host-a）

交付物：`cae_reward` 包（stdlib-only，零运行时依赖）+ pytest 套件。

| 子件 | 内容 | 状态 |
|---|---|---|
| M2.0 骨架 | pyproject + 许可卫生 conftest（PATH 剔除 abaqus + 清 ABA*/ABQ* 变量 + real_solver 门控） | ✅ 哨兵测试钉死 |
| M2.1 规格 schema | `spec.py` 最小集（载荷/边界/材料/网格界/期望输出），mm-N-MPa 校验，与 M3 共用；三题实例在 `cases/m1-smoke/specs/` | ✅ |
| M2.2 R0 | `inp.py` 关键字级解析器（集合/载荷/边界/材料/单元计数/步闭合性，*ELGEN 乘积展开）+ `r0.py` 规格核对（纯函数） | ✅ |
| M2.3 对抗单测 | 12 个反例钉死：零载荷/偷改边界×3（多固支自由度、两端固支、拆支座）/幅值篡改/规格外私载荷/关键词堆砌/网格轰炸/材料篡改/单元类型偷换/dof 错配 | ✅ |
| M2.4 R1 | `verdict_from_stdout`：stdout "Abaqus Error" 句 + COMPLETED 标记 + .dat ***ERROR；**不读退出码**（夹具钉死"rc=0 但有错必拒"） | ✅ |
| M2.5 R2 | `.sta` "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" + `.dat` 节点表解析（间隔字符表头归一识别；"THE FOLLOWING TABLE…" 说明行不打断——按行首节点号宽松匹配）+ 容差裁决 | ✅ 真实 M1 产物夹具 |
| M2.6 episode 胶囊 | sha256(spec+deck+环境指纹)；缓存 fail-closed（记录内 sha 二次校验 + stale_rejects 哨兵）——防"改 100N→900N 后吃旧 deck 缓存"实录事故 | ✅ |

## 验证证据

- 单元测试：**49 passed, 1 skipped**（skip = real_solver 门控），0.07s，零 license 消耗
- 真求解证据跑（`CAE_REWARD_REAL_SOLVER=1` opt-in，烧 1 次 checkout）：
  `datacheck 3.65s → solve → R2 PASS，u2@tip = -0.1918207，rel = -0.706%`（±3% 内；
  与 M1 host-a.json 同源值 -0.19182073 吻合）——真值链首次全程序化走通
- 夹具来源：M1 冒烟题的真实求解产物（.dat 只截节点表段，许可证头不入仓）

## v0 诚实边界（M3+ 收紧项）

- *NGEN/*NFILL 只标记存在不展开节点（M1 基准 deck 全显式；节点经由载荷/边界落点解析间接核对）
- *DLOAD 只按幅值粗匹配，载荷标签（GRAV/P/BPASS…）暂不核对
- 截面参数（*BEAM SECTION/*SOLID SECTION）只记录不核对；单位制由 spec 声明，不从 deck 推断
- R0 返回门 + 逐项证据；加权评分（w0–w4）留给 M5 奖励整形层

## 用法

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install pytest   # 唯一 dev 依赖
.venv/bin/python -m pytest -q                     # 单元套件（永不烧 license）
CAE_REWARD_REAL_SOLVER=1 .venv/bin/python -m pytest tests/test_real_solver.py -q -s
```
