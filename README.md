# cae-gym

**求解器即奖励模型（Solver as Reward Model）**：把"推理期脚手架（LLM 生成 .inp → 求解器报错 → 纠错）"通过 RLVR 蒸馏进模型权重——训练产出不是"更会写 .inp"，而是"**更不需要被扶着写 .inp**"。完整技术方案见 [docs/design.md](docs/design.md)。这是一个验证性质的小项目，用来检验这条思路，不是工程落地方案（见下文「定位与边界」）。

本仓包含：

- **分层奖励真值链**：一份 `.inp` 依次过规格核对、datacheck、求解、精度四道判据，每道都由规则、求解器或物理事实判定，不靠模型自评；
- **环境 `CaeEnv`**：单题、多轮纠错的 episode，求解后端可注入；
- **零 license 后端**：解析律与复刻后端，没有 Abaqus 也能把回路跑通；
- **题集与评测记录**：三个题集，以及基线评测和各轮训练评测产出的全部 deck 与判分结果。

## 结果一览

batch1 是 24 道参数化的静力问题（悬臂梁、简支梁、圆轴扭转、平面应力拉伸），每题带解析真值。下表每行的逐题记录都在仓里，可以用自己的 Abaqus 重新判分。

| 模型与方法 | batch1 24 题 | batch2 heldout 8 题 |
|---|---|---|
| 前沿模型 glm-5.3，单轮 zero-shot | **22/24 = 91.7%**（注 1） | 8/8 |
| 前沿模型 glm-5.3 + 多轮纠错回路 | 首跑 20/24；重跑 **22/24 = 91.7%**（注 2） | — |
| Qwen3-4B 裸跑 | 0/23（注 3） | — |
| Qwen3-4B + SFT（四轮里最好的 v1.3） | **20/24 = 83.3%** | 6/8 |
| Qwen3-4B + SFT + GRPO（三轮；r1 的 ckpt32 与 r3 的 ckpt96 并列最好） | **22/24 = 91.7%** | 4/8（r1 与 r3 相同） |

1. 前沿模型单轮：`cases/problems/results/m4-frontier-zeroshot-glm53.json`。24 份 deck 里 b1-t01、b1-t06 没过 datacheck（都是 `*BEAM SECTION` 圆截面关键字的写法错误），其余 22 份求解并落在容差内。b1-x02 曾被早期评分器的载荷多重集核对误杀，评分器修正后放行。早期文档把这一行记成"修订口径 23/24 = 95.8%"，与存档不符；更正见 [docs/training-log.md](docs/training-log.md) 与 [docs/m4-baseline-plan.md](docs/m4-baseline-plan.md) 的更正注。
2. 多轮纠错回路没有带来增量：两次评测里首轮未解的题（4 题、2 题）没有一道被后续轮次救回。
3. 裸跑：24 题里 23 题提取出了 deck，全部停在 R0。
4. 微调后的最好成绩与前沿模型的单轮成绩持平，都是 22/24。在轨迹从未进入训练集的 batch2 heldout 上，前沿模型 8/8，微调后最高 6/8。这里的结论照实公开：4B 微调到最好也没有超过前沿模型；多轮纠错对前沿模型没有增量。换用 8B 的那一轮成绩反而更差，但那一轮同时改了模型、精度和推理后端三个变量，不能据此断定"更大的模型更差"（见 training-log 3.3）。
5. 逐题记录可以复核。`python scripts/recheck_r0.py` 用本仓当前的 R0 评分器重判仓里已公开的 deck，与评测记录逐题对比（零 license）。2026-11-28 的复核结果是：534 份里 532 份与记录一致，连违规代码都一致；翻转的 2 份都是评分器修正之后由判负变为通过——b1-x02（即注 1）和 batch2 变体轮的 b2-x04。datacheck、求解、R2 三层的复核需要 Abaqus。

batch2 heldout 这 8 题的轨迹从未进入训练集，这一列是泛化观察，不是判据。逐轮的数据、超参、预设判据与判读见 [docs/training-log.md](docs/training-log.md)。

### 版本锚 `eval-frozen-4`

`eval-frozen-4` 是打在本仓初次公开提交上的 git tag，钉住本仓发布的题集与评分器。上表和 training-log 里的成绩是开发期间用当时的评分器判定的，每一轮所用的评分器版本在 training-log 里注明。这个锚点有两层含义：

- **评分器**：从公开这一刻起，对 `cae_reward/` 判分语义的任何修改，都按 [docs/m45-eval-protocol.md](docs/m45-eval-protocol.md) 的三步式迁移打下一个锚点；已发布的成绩不因此翻案。
- **题集**：heldout 子集随本仓公开，不再是"没见过的题"。锚点之后在同一批题上得到的数字，不能与本仓已发布的数字直接比较；要比较，就换一批新的未见题。

## 架构

```
题集（problem_gen：四个参数化族，每题带解析真值）
      ↓ 题面：几何 / 材料 / 边界 / 载荷 / 测量点（不含期望值）
策略模型（任何能产出文本的模型）
      ↓ .inp 文本——动作空间就是文本
CaeEnv.step()：R0 规格核对 → datacheck → 求解 → R2 精度裁决
      ↓ 逐层反馈 + 分层得分
GRPO 更新（ms-swift，奖励插件见 plugins/cae_orm.py）
```

内回路是 `.inp` 文本加求解器直跑，不经过 CAE 建模内核。依据见 [docs/design.md](docs/design.md) 与 [docs/m1-report.md](docs/m1-report.md)；为什么这样做见下一节。

## 定位与边界

本仓是一个验证性质的小项目，用来检验"求解器即奖励"这条框架思路；它不是一套工程落地方案。

- **为什么直接写 `.inp`**：动作是纯文本，求解器直接判对错，不需要真求解器的复刻后端也做得出来。这是把回路跑通的最短路径。设计文档里写过"`.inp` 或工具调用序列"两种动作形式，本仓只实现了前一种。
- **它走不到哪里**：题集只有四个参数化族的简单静力问题，参考 deck 是不到 80 行的关键字文本，节点和单元逐个列出。真实的工程模型要经几何、装配、网格划分、接触和多步分析，让模型直接写这类输入文件不现实。
- **工程上更务实的路径**：让 agent 调用求解器的原生脚本接口去建模、划网格、提交作业、读结果。本仓没有走这条路径；分层奖励的判据（规格核对 → datacheck → 求解 → 精度）原则上可以搬过去，相关的验证另行开展。

## 分层奖励（R0 是把生成物当文本的意外红利：规格核对不需要求解）

| 层 | 判据 | 成本 | 挡住什么 |
|---|---|---|---|
| R0 规格符合 | 解析 `.inp` 文本，核对载荷（总力向量）、边界、材料、单元类型与规模；几何只给忠告，不作门禁 | 近零 | 零载荷平凡收敛、偷改边界（最危险的钻空子） |
| R1 语法 | datacheck / 关键字解析 | 秒级 | 格式错误 |
| R2 求解 | `.odb` 生成 + `.sta` 收敛（**不读退出码**） | 秒到分钟 | 不收敛、数值发散 |
| R3 精度 | 场量与真值在容差内比对 | 需要求解 | 收敛但物理错 |
| R4 质量 | 单元数合理、运行时长、无病态网格 | 近零 | 网格轰炸 |

## 真值链（判读一切求解结果的唯一依据）

`.inp` 是否生成 → stdout 里的 "Abaqus Error" → `.sta` 里求解器自己的结论 → `.dat` 的完整性警告。
Abaqus 拒绝命令行、分析中止都可能返回退出码 0，所以**不读退出码**；前处理失败时也会留下只有模型数据的 `.odb`。Abaqus 输出的头部带有一行许可信息（含持有者名称），不要把它拷进会公开的文件。

## 求解后端（可注入）

`CaeEnv(backend=...)` 接受任何满足 `SolverBackend` 协议的对象：

| 后端 | 是否烧 license | 用途 |
|---|---|---|
| `AbaqusBackend`（默认，需设 `ABAQUS_CMD`） | 是 | 唯一的真求解；产出 `.odb` |
| `FakeBackend` | 否 | 测试回放 |
| **`LawBackend`** | **否** | **4 个参数化族的闭式解**（B31 弯曲、简支、扭转，CPS4R 拉伸） |
| **`LawOrAbaqus`** | 视情况 | 律能识别就走律，否则自动回退真求解 |
| **`FemBackend`** | **否** | **2D quad（CPS4）板的复刻求解器**：经 `solve_fn` 注入仓外求解核（numpy 留在仓外）；本仓不含求解核，未注入时回退 Abaqus |
| **`FemOrAbaqus`** | 视情况 | 适用域内走 fem，否则自动回退真求解 |
| **`ShellBackend`** | **否** | **S4R 线性壳的复刻求解器（6 自由度）**：经 `solve_fn` 注入仓外求解核（numpy/scipy 留在仓外）；本仓不含求解核，未注入时回退 Abaqus |
| **`ShellOrAbaqus`** | 视情况 | 适用域内走 shell，否则自动回退真求解 |

精度（对照 92 个 Abaqus 真解）：全场 relL2 **max 0.342%**，位移分量 ≤0.232%，
UR1 精确，**UR3 最差 6.35%，所以转角不作 oracle**；单 deck **0.41 ms**，约为真求解的 1/25000。

诚实性：律路径不产 `.odb`（声明 `produces_odb = False`，R2 据此走 `require_odb=False`），
合成 `.dat` 首行带 `** SOLVED BY ANALYTIC LAW ... NOT ABAQUS **`，另落
`gym.law.json`（backend / family / deck_sha256）。**R2 通过不等于 Abaqus 通过。**

Fem 与 Shell 两个后端在仓内只有编排：求解核须由使用者注入。下面的对拍数字来自仓外的求解核，本仓不附带，无法在此复现。装了 Abaqus 时，未注入求解核或在适用域外都会自动走 Abaqus；这时 datacheck 仍由复刻层自检（不烧 license），solve 才回退。没装 Abaqus 又没注入求解核，solve 会报缺 `ABAQUS_CMD`。

`FemBackend` 同协议同约束（`gym.fem.json`，`produces_odb=False`，`NOT ABAQUS` 横幅）：
适用域是 CPS4 全积分 2D quad（对拍实证与 Abaqus **同网格同单元数学，精确复刻 0.000%**，
单 deck 约 0.4 s）；CPS4R、CPS3、3D、转角、非齐次位移一律回退。BC 缺失（刚体模式未约束）
在解析层直接拒，这是删除边界的奖励攻击面。求解经 `solve_fn` 注入，本仓零第三方依赖。

`ShellBackend` 同协议同约束（`gym.shell.json`，`produces_odb=False`，`NOT ABAQUS` 横幅）：
适用域是 **S4R 线性静力壳（6 自由度）**。对拍实证：同网格全场
6 自由度 11/11 ≤0.95%（门 2.5%）。它与 2D fem 后端的本质差别是**转动自由度在适用域内**
（边界条件与力矩可用自由度 4–6），合成 `.dat` 为六分量表（U1–U3 + UR1–UR3）。S4、其它单元、
preset、非零强制位移一律回退。求解经 `solve_fn` 注入，本仓零第三方依赖。

## 安装

需要 Python ≥ 3.10。运行时零第三方依赖；`dev` 这个 extra 只带 pytest。

```bash
git clone https://github.com/lynxpurr/cae-gym && cd cae-gym
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -m "not real_solver"                      # 全绿；真求解测试默认不跑
cd .. && python -c "import cae_gym, cae_reward, problem_gen" && cd -   # 在仓目录之外确认装好了
```

最后一行特意在仓目录之外执行：在仓目录里，当前目录的导入会掩盖打包错误。

## 快速跑（零 license）

交上一份参考 deck，让环境走完 R0 → datacheck → 求解 → R2 全链。解析律后端用闭式解，不需要 Abaqus。在仓根目录执行：

```bash
python - <<'PY'
import json
from pathlib import Path
from cae_gym import CaeEnv, LawOrAbaqus
from cae_reward import ProblemSpec

d = Path("cases/problems/b1-c01")
spec = ProblemSpec.from_dict(json.loads((d / "spec.json").read_text()))
env = CaeEnv(spec, backend=LawOrAbaqus())
prompt = env.reset()                              # 给模型的题面，不含期望值
result = env.step((d / "deck.inp").read_text())   # 交上参考 deck
print(result.done, result.score.total, result.score.layers, env.backend.last_backend)
PY
```

输出 `True 1.0 {'r0': 1.0, 'r1': 1.0, 'r2': 1.0} law`。把 deck 改坏一处再交上去，`result.feedback` 就是逐层的失败反馈。

题集可以用公开代码原样重新生成。下面两段比较共 112 个文件，应当没有任何输出：

```bash
python -m problem_gen.batch1 --out /tmp/cae-gym-b1
for d in /tmp/cae-gym-b1/*/; do diff -rq "$d" "cases/problems/$(basename "$d")"; done
python -m problem_gen.batch2 --out /tmp/cae-gym-b2
for d in /tmp/cae-gym-b2/*/; do diff -rq "$d" "cases/problems-b2/$(basename "$d")"; done
```

## 接入自己的 Abaqus

真求解走你自己的 Abaqus 安装、占你自己的 license；本仓不附带 Abaqus 的任何部分。两个环境变量，缺一不可：

```bash
export ABAQUS_CMD=/path/to/abaqus     # 本仓不提供默认安装路径
export CAE_REWARD_REAL_SOLVER=1       # 显式开关：不设时真求解不会发生（判分与验证脚本连 --help 都拒绝）
```

`CAE_REWARD_REAL_SOLVER=1` 的意思是"我知道下面每一步都会占 license"。pytest 进程会在收集时清掉所有 `ABA*` 环境变量并把 Abaqus 从 PATH 里拿走，真求解测试只有在这个开关打开时才运行。

```bash
pytest -m real_solver                 # 2 个端到端测试，共 5 次 Abaqus 调用
python scripts/verify_problems.py     # 用真求解验证 batch1 参考题的 deck（每题一次 datacheck、一次求解）
# 对一批已生成的 deck 判分（不推理，只求解）。decks/<pid>.inp 与题集的 <pid>/spec.json 对齐
CAE_REWARD_REAL_SOLVER=1 python scripts/judge_decks.py \
    --decks m4-frontier/decks --out rejudge.json --machine my-node
```

默认后端就是 `AbaqusBackend`，所以 `CaeEnv(spec)` 不传 `backend` 即走真求解。结果 schema 见 [docs/m45-results-schema.md](docs/m45-results-schema.md)。

## 用自己的模型评测

`cae_gym.llm` 走 OpenAI 兼容的 chat completions 接口：端点可用 `CAE_LLM_API_URL` 覆盖，密钥读 `ZHIPU_API_KEY`，默认模型名写在 `cae_gym/llm.py` 里（换模型就改它，或用自己的脚本调用 `CaeEnv`）。

```bash
python scripts/run_frontier_zeroshot.py --limit 3    # 单轮：先跑前 3 题冒烟
python scripts/run_pipeline_episodes.py --limit 3    # 多轮纠错
```

两个脚本的第二段（datacheck、求解、R2）需要上一节的两个环境变量，每题每轮都会占 license。单轮脚本在不设 `CAE_REWARD_REAL_SOLVER` 时只跑第一段（调用模型、提取 deck、R0 核对）；多轮脚本每一轮都要求解，不设开关就拒绝运行。

两条命令都会把产物写回仓里，并覆盖同名文件：deck 写到 `m4-frontier/decks/`、`m4-pipeline/decks/`，结果记录写到 `cases/problems/results/` 下的同名 JSON。在克隆里跑过后，`git status` 能看到被改动的文件，`git restore .` 可以恢复；单轮脚本也可以用 `--run-suffix <后缀>` 把产物写到带后缀的目录与文件名。两个脚本的退出码只说明命令跑完了，成败看结果文件。

## 训练

训练用 ms-swift，LoRA 微调，单卡 16 GB 显存即可跑 SFT。

- **SFT**：`scripts/run_m45_sft_v*.sh`。环境变量 `MODEL` 指向本地的基座模型目录。数据由 `scripts/build_sft_dataset.py` 从教程语料和评测轨迹里构建（准入条件是 R0 与 datacheck 都通过）。
- **GRPO**：`scripts/run_m5_grpo_*.sh` 加奖励插件 `plugins/cae_orm.py`。奖励是事先写定的四档阶梯（0 / 0.2 / 0.5 / 1.0），直接对应裁决链停在哪一层。每个 rollout 都要真求解，所以需要 Abaqus 和 `CAE_REWARD_REAL_SOLVER=1`。

训练出的 adapter 不随本仓发布；后续轮次的脚本从上一轮的 adapter 续训，路径见各脚本头部。各轮的数据构成、超参、预设判据与结果见 [docs/training-log.md](docs/training-log.md)。

## 复现

| 想复现什么 | 需要 |
|---|---|
| 测试、解析律后端的 episode、题集重新生成 | 只要 Python ≥ 3.10 |
| 真求解测试、参考 deck 验证、对已公开的 deck 重新判分 | Abaqus 与 license（`ABAQUS_CMD`、`CAE_REWARD_REAL_SOLVER=1`） |
| 基线评测（前沿模型产出的 deck） | 一个能写 `.inp` 的模型；判分另需 Abaqus |
| SFT / GRPO 的训练结果 | GPU、ms-swift、基座模型；GRPO 另需 Abaqus。adapter 未发布，只能重训 |

评测协议要求判分在第二台主机上独立复跑并对账，规则见 [docs/m45-eval-protocol.md](docs/m45-eval-protocol.md)。本仓已发布的成绩来自 Abaqus 2024 与特定的 license 环境。

训练与评测记录里的框架版本（如 vLLM 0.31.0）是当时的实验记录，不是推荐版本：截至 2026-11-28，vLLM 0.31.0 已有 10 个公开披露的安全漏洞，其中 2 个高危，修复版本是 0.32.0。本包自身零依赖；要复现记录里的数字，请在隔离环境里安装这些版本，其余情况用新版本。

## 题集

| 题集 | 题数 | 切分 | 说明 |
|---|---|---|---|
| `cases/m1-smoke/` | 3 | — | 环境验收用的冒烟题，带解析真值 |
| `cases/problems/`（batch1） | 24 | 20 train / 4 heldout | 四个参数化族；切分规则 `sha256(id) % 100 < 20 → heldout` |
| `cases/problems-b2/`（batch2） | 32 | 24 train / 8 heldout | 同四个族，网格轴与 batch1 的组合零重复；heldout 用作泛化观察 |

题面只给物理描述与测量点，不给期望值和容差。各族的解析口径、实测误差与已知的诚实边界见 [cases/problems/README.md](cases/problems/README.md)。batch1 的全部参考 deck 都用真求解验证过（`cases/problems/results/batch1-verification.json`，24/24）。batch2 的参考 deck 没有留真求解验证记录，`scripts/verify_problems.py` 也只覆盖 batch1。

## 教程语料：不随本仓分发

`m45-corpus/` 涉及的教程语料是 Abaqus 基准问题手册的转写，属于第三方内容；上游仓库声明的 MIT 许可不覆盖语料本身。本仓不分发它的任何部分（原文、deck、索引、质控证据、SFT 数据），只提供：

- `corpus/`：抽取、质控与 SFT 数据构造的代码；
- `scripts/extract_tutorial_corpus.py --source <txt>`：从你自行获取的源文件重建 deck 与索引；
- `m45-corpus/MANIFEST.json`：源文件的 md5 指纹，用来确认拿到的是同一份。

重建产物全部被 `.gitignore` 忽略，不要提交。

## 仓内布局

```
cae_gym/        环境、episode、分层奖励、各求解后端、LLM 策略封装
cae_reward/     R0 规格核对（文本 + 物理）、R1 datacheck 判读、R2 真值链、问题规格 schema、结果胶囊
problem_gen/    题集生成器：解析公式、四个参数化族、batch1 / batch2 定义
corpus/         教程语料的抽取、质控与 SFT 数据构造代码
plugins/        GRPO 奖励插件（swift AsyncORM）
cases/          题集，以及基线评测的判分结果
data/m45/       小模型各轮评测的 deck、manifest 与判分结果
data/m5-grpo/   GRPO 数据集文件
m4-*/           基线评测（前沿模型单轮、多轮纠错）产出的 deck
m45-corpus/     教程语料的 MANIFEST 指纹
scripts/        评测、判分、数据构建与训练启动脚本
tests/          单元测试与真求解测试
docs/           技术方案、各阶段报告、评测口径、训练记录
```

## 文档

- 技术方案与落地校准：[docs/design.md](docs/design.md)
- 环境验收、奖励真值层：[docs/m1-report.md](docs/m1-report.md)、[docs/m2-report.md](docs/m2-report.md)
- 基线评测协议与结果：[docs/m4-baseline-plan.md](docs/m4-baseline-plan.md)
- 小模型评测口径与结果 schema：[docs/m45-eval-protocol.md](docs/m45-eval-protocol.md)、[docs/m45-results-schema.md](docs/m45-results-schema.md)
- SFT 与 GRPO 逐轮记录：[docs/training-log.md](docs/training-log.md)
- 对某一轮结果的外部模型独立评审：[docs/m5-ckpt32-review-kimi-k3.md](docs/m5-ckpt32-review-kimi-k3.md)
- 概念问答：[docs/concepts-qa.md](docs/concepts-qa.md)

## 约定

- 单位制 mm-N-MPa 一致，deck 与真值表同口径。
- 测试不得无意烧 license token：pytest 层会清掉求解器相关的环境变量与 PATH，真求解测试必须显式开启。这个模式取自开源项目 abaqus_agent，未拷贝代码。
- 求解产物（`.odb`、`.sta`、`.dat`、`.msg`、`.com`、`.prt`、`.lck`）不入 git，见 `.gitignore`。

## 许可、商标与致谢

Apache-2.0，见 [LICENSE](LICENSE)。cae-gym 是独立项目，与 Dassault Systèmes 没有关联，也未获其背书或赞助。"Abaqus" 和 "SIMULIA" 是 Dassault Systèmes 及其子公司的商标。本仓不含任何 Dassault Systèmes 软件。致谢与完整的商标声明见 [NOTICE](NOTICE)。本仓借鉴了开源项目 abaqus_agent（AGPL-3.0）的两个思路（测试隔离、结果胶囊），没有拷贝它的代码，详见 NOTICE。本仓不分发任何第三方数据。
