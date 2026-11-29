# M4.5 评测口径（C 臂：小模型 SFT 前后）

> 供第二评测节点（host-b）与 host-a 用同一把尺；配套 schema 见
> [m45-results-schema.md](m45-results-schema.md)。
> 判分入口：`scripts/judge_decks.py`（对已生成 deck 批量 R0–R2，双机同入口）。

## 评测对象

| 臂 | 模型 | 说明 |
|---|---|---|
| C1（主报） | Qwen3-4B-Instruct-2507 + SFT LoRA | **SFT-only 基线列**（M4.5 产出），兼 M5 GRPO 冷启动 checkpoint 验收 |
| C0（对照，**必跑**——口径见 docs/training-log.md；首跑实证其价值：两臂同分但死法不同，协议遵从基线在 C0 侧 23/23） | Qwen3-4B-Instruct-2507 裸跑 | SFT 增益 = C1 − C0（格式列/物理列分开报，总分相同也会掩盖单向退化） |

基座与升档判据：Qwen3-4B LoRA；SFT 后 R0–R2 明显
低于预期 → 换 Qwen3-7B QLoRA（配置层可逆）。

## 题集与题面（与 A/B 臂同构，唯一变量=模型）

- 题集：batch1 全部 24 题（train/heldout 分列报告；SFT 语料是外部教程
  语料，与 batch1 无重叠，zero-shot 无污染问题——**此声明仅对 v1 成立**；
  v1.1 起轨迹源并入（并集=batch1 全覆盖 24/24），C1' 读数定位改为
  冷启动件就绪度（轨迹内化），非泛化）
- **泛化观察列（M4.6 起，2026-10-08）**：batch2 heldout 8 题
  （cases/problems-b2，轨迹零入训）——判分传 `--probs
  cases/problems-b2`；定位=轨迹泛化第一手信号（非同题记忆证据），
  非判据列，报告分列；首次读数 6/8（C1-v1.3）
- 题面契约：物理描述（几何/材料/边界/载荷/网格下界/测量点），**不含**
  期望值与容差；deck 末尾 `** PROBE <n>` 注释声明测量节点
- 单轮 zero-shot，无 few-shot、无纠错回路（多轮小模型 = M5 议题）

## 推理参数

- temperature=0（贪心；与 A/B 的 0.6 不同——C 臂要可复现基线，不比采样
  鲁棒性；差异在报告里显式标注）
- max_new_tokens=16384；本地推理（swift infer 或 vLLM），记录
  framework+版本+seed+adapter checkpoint 标识
- 产出 deck 提取：`cae_gym.llm.extract_deck`（与 A 臂同入口；**双路径**
  ——围栏块优先，裸 deck fallback。首跑实证：C0 走围栏路径、C1（SFT
  后）走裸 deck 教师形态主路径，两路径均已被真值链检验；fallback 正则
  的 MULTILINE `$` 陷阱已修复并加回归。**M4.6 全形态修（2026-10-08）**：
  裸 deck 路径改形态语义——闭合 deck=最后 `*END STEP` 行尾+其后仅
  注释/空白尾块保留（教师 `** PROBE` 尾行存活，修前轨迹源 45/45 被切）、
  尾缀散文自首非注释行整段弃；逐形态回归钉死；全语料面切尾归零）

## 判分与指标（R0–R2 真值链，与 RL 训练同一台秤）

> **判分入口修复声明（2026-10-08，M4.6 发现④）**：judge_decks.py
> solve 段曾以相对路径传 deck（cwd=临时目录→abaqus file-not-found
> 秒退→.sta 空）——历波仅 t01/t05 到达过该段故长期隐形，host-b 侧
> 绝对路径幸免（即上轮交叉差异根因）。修复=judge_one 内
> `deck.resolve()`；评分器本体零改动，冻结面不变；双机同步
> 该修复。教训：评测链每段都要有"到达验证"，低通过率期
> 的基础设施 bug 不可见。

漏斗：deck 提取 → R0-physical（总力向量门 v0.3）→ datacheck → solve →
R2（探针节点值 vs 解析真值容差）。指标：

1. 端到端成功率（solve+R2 过）与 train/heldout 分列
2. 逐关通过数（漏斗形态——小模型预期死在上游，分布本身是发现）
3. R0 违规码分布、探针声明率
4. rel_err 分布（过关者）

## 双机分工（交叉验证口径）

1. **host-a**：本地推理产出 24 副 deck → `judge_decks.py` 判分 → 结果 A
2. deck + manifest 同步到第二评测节点（`data/m45/<run-id>/`）
3. **host-b**：收到同步件后用同一 `judge_decks.py --machine host-b` 独立
   复跑 R0–R2（host-b 侧 Abaqus）→ 结果 B
4. 对账：逐题 stage 判定一致性；过关者 rel_err 双机差（M1-C 已证双机
   数值 6–7 位一致，评测判定应完全一致；不一致=评分器或环境漂移，先查后报）
   **首跑实录（2026-10-07，host-b）**：对账做到 violation 码集逐题全等
   （比 stage 一致深一层——"怎么败的"也一致）；judge 面冻结以判分文件
   diff 零差异验证；全败于 R0 纯
   函数段时判分 license 零消耗（仅预检冒烟 1 checkout）——预算口径
   按漏斗位置估，勿按题数上限预扣。

## 冻结与变更纪律

- 题集 batch1 + 评分器（v0.3 + R2 数值化）= 评测期冻结面；冻结期
  评分器任何改动 → 双机全量重跑
- 推理框架/模板变更（swift 升级等）→ C1 重跑；记录在 run manifest
- **M5 追记（2026-10-08，GRPO 开跑前的处置，见 docs/training-log.md）**：R0 载荷合计
  NSET 集合目标展开修复落地（tag `eval-frozen-2`，判分面 diff 范围=
  `git diff eval-frozen-1..eval-frozen-2 -- cae_reward/`）；处置=
  历史列判定性维持不重判（decks 已判定性维持），新判定面自
  eval-frozen-2 起；全语料 R0 复验零翻转（build v13 硬门，
  train_v13=268 重建逐字节同）
- **评分器变更迁移三步式**（第二评测节点复核建议）：此后
  一切评分器语义变更按此姿势迁移：①新冻结锚 tag（eval-frozen-N+1）
  +判分面 diff 范围声明（限定 cae_reward/ 等判分文件）；②历史列
  判定性维持不重判（已判定 decks 不因评分器演进而翻案，报告口径
  注明锚版本）；③全语料零翻转扫描（build 硬门复跑，重建产物
  逐字节同）——三步齐=迁移完成，双机以新锚对齐
- **公开版版本锚 `eval-frozen-4`**：打在本仓初次公开提交上的 tag，钉住本仓发布的题集与评分器。上文的 `eval-frozen-1`..`3` 属于内部开发历史，不随本仓分发；各轮成绩由当时的评分器判定，所用锚点在 [training-log.md](training-log.md) 里逐轮注明。heldout 子集随本仓公开后不再是未见题：此后在同一批题上得到的数字，不与本仓已发布的数字直接比较。
