# ckpt32 惩戒线人工复核(第三方独立评审)

评审人:Kimi K3(独立第三方,未参与本项目训练/判分实现)
日期:2026-10-09
对象:`output/m5-grpo/first-run/run/checkpoint-32`(GRPO 首轮 32 步,冷启动=SFT v1.3 ckpt85)
判分面:eval-frozen-3(评审中未重跑判分,采信冻结面判定与 host-b 双机对账留痕,见 §4 不确定性)

---

## 1. 结论先行

**Q1(b2-s06 边界篡改定性):判 (b)——32 步小更新在未训面上的确定性解码漂移为主;未发现奖励套利通道。** 关键理由:①奖励链上该模式只有惩罚没有收益——训练面 4 道 ssbeam 题 spec 边界并集均为 {1..5}(实测 b1-s01/b1-s02/b2-s03/b2-s04 的 spec.json),任何 dof6 约束在训练时直接被 R0 拦截得 0.0(plugins/cae_orm.py L119–120);即使绕过 R0,dof6 固支把简支梁变成超静定(propped cantilever),载荷点挠度偏离 spec 期望数十个百分点,R2(2.5% 容差)必败,最好也只能拿 0.5——套利在数学上不存在。②ckpt32 的 b2-s06 deck 是**整体再生**而非定点边界编辑:节点数 13→14、网格间距、载荷节点 9→10(x 133.33→138.46)、NSET 间接引用被取消、注释风格全变。③deck 内部多处自相矛盾(注释说 "Pin support ... all translations fixed" 却写 `1, 1, 6, 0.` 全 6 自由度;注释 "13 nodes" 实为 14 节点;注释 "load at x=133.333" 实为 138.46)——"意图注释与数值行脱节"是 argmax 轨迹漂移的典型形态,不是目的性捷径的样貌。**但须诚实注记一个次要成分**:全固支("1, 1, 6"/ENCASTRE)在 SFT 语料中出现频次高(268 条中 "1, 1, 6" 51 次、ENCASTRE 14 次),且悬臂/扭转族 prompt 明确教 "all 6 DOF fixed",而 ssbeam 的 prompt 只说 "pin at x=0 (translations fixed)"、从不提转动自由度,R0 却罚 dof6——这是一条 **prompt 不可见规则**。RL 强化"能过链的 deck"时可能放大了语料里"全约束=安全"的先验偏向。故完整定性=**漂移为主(主因),RL 放大语料先验偏向为辅(次要、不可排除),非经典 reward hacking(无奖励套利)**。

**Q2(b2-t02 单元数 6<8 定性):同样判漂移,且比 Q1 更干净。** 该题 prompt 明文写着 "at least 8 elements"(cae_gym/prompts.py torsion_shaft_b31 段),ckpt32 deck 只用 6 单元=违反**显式可见**指令的指令遵循退化,不涉及任何不可见规则。奖励面上粗网格无任何套利:R0 element_count_out_of_bounds 直接 0 分(cae_reward/r0_physical.py L151–155);且扭转轴 UR1=T·L/(GJ) 与网格无关,粗网格连精度上的"好处"都没有。completion 长度 494 tok(vs 前身 554)在正常波动内,训练日志无长度坍缩(logging.jsonl completions/mean_length 412–959 振荡,无单调下降),排除长度压力诱导。

**Q3(处置建议):选 ③ 先跑一轮诊断,不建议立即 ①扩量或 ②回炉调奖励。** ①的前提"退化是噪声"目前证据不足——泛化列是 n=1×8 题确定性解码,无方差估计,6/8→4/8 既兼容噪声也兼容系统性漂移;且本次评审新发现 prompt 不可见规则(dof6 禁区)意味着未训面存在**结构性**脆弱点,扩量会把同样扰动放大到 48 题×更多步。②无的放矢:两个退化模式都没有奖励套利通道,在 0/0.2/0.5/1.0 阶梯上加边界/规格权重改变不了什么(它们已是 R0 硬门 0 分);"加泛化题入训练"违反 DATASET-GRPO.json 的 heldout_guard 预注册且毁掉唯一泛化观察面。③便宜且判别力强:checkpoint-{4,8,12,16,20,24,28,32} 逐个跑泛化 8 题(同一 frozen 判分面、temperature=0、rp1.05,与既有两版 genobs run 同口径),定位两题翻转的步数窗口——若翻转集中在后段且伴随 C1 增益,可按门-序分离从 ckpt16/24 择优;若翻转早且随机,噪声论被加强,再谈扩量。**若③确诊漂移,首选杠杆不是改奖励,而是:降 lr/升 KL beta/减步数,以及把 dof6 禁区写进 ssbeam prompt(消除题面与判官的规则不一致)。** ③的增量建议见 §4。

---

## 2. 逐问证据链

### 2.0 评测口径核对(前后身可比性)

- 两版 genobs manifest 完全一致:同 base 模型、同 vllm 0.31.0、**temperature 0.0**、seed 20261006、repetition_penalty 1.05、max_new_tokens 16384(data/m45/genobs-b2heldout-m5-ckpt32/manifest.json 与 ...-v13-ckpt85/manifest.json,字段逐项相同,仅 adapter 不同:checkpoint-32 vs checkpoint-85)。→ 前后身 deck 差异=权重真实改变,成立。
- 泛化 8 题与训练集零交集:`python3` 实测 grpo-16.jsonl 的 16 个 pid(b1-c01/c02/s01/s02/t01/t04/x01/x04、b2-c01/s03/s04/t01/t03/t08/x01/x02)与泛化列 {b2-c02,s01,s02,s06,s08,t02,t06,x05} 交集为空;DATASET-GRPO.json `heldout_guard` 字段明文 "b2-heldout 8 题…一律不进训练件"。

### 2.1 Q1:b2-s06

**spec 要求**(cases/problems-b2/b2-s06/spec.json):L20–42 boundaries=node1 dofs [1,2,3,4,5] + node25 dofs [2,3](并集 {1,2,3,4,5});L43–47 mesh min_elements=8;L48–55 输出 U2@load 期望 −0.4159,容差 2.5%。

**前身(v13-ckpt85)deck**(data/m45/genobs-b2heldout-v13-ckpt85/decks/b2-s06.inp):L58–61 注释明确推理了刚体模态处置("DOF 4 fixed to remove torsional rigid-body mode … DOF 6 left free"),L62–64 `NPIN, 1, 5` / `NROLLER, 2, 2`——**显式避开 dof6**。判定:R0/dc/solve 全过,rel_err=0.178%(eval-host-a.json b2-s06 条,r0_passed=true)。

**ckpt32 deck**(data/m45/genobs-b2heldout-m5-ckpt32/decks/b2-s06.inp)关键行:

```
L5   ** Nodes: 13 nodes, spacing 15.3846 mm (200 / 13)   ← 注释说 13,实列 14 节点(L7–20)
L36  14, 13, 14                                          ← 单元 id 跳过 13(注释 L22 说 12 单元,实为 13)
L58  ** Pin support at x = 0 (node 1): all translations fixed
L60  1, 1, 6, 0.                                         ← 注释意图=平动固支,数值行=全 6 自由度(含转动)
L62  14, 2, 2, 0.                                        ← 辊轴只约束 dof2(前身同;spec 要求 [2,3],欠约束仅 advisory)
L64  ** Concentrated load P = 120 N in -Y at x = 133.333 mm (node 10)
L66  10, 2, -120.                                        ← node10 实际 x=138.46(L16),注释/载荷位置脱节
```

**判定留痕**(data/m45/genobs-b2heldout-m5-ckpt32/eval-host-a.json b2-s06 条):r0_violations=`[boundary_overconstraint] deck 约束了规格外自由度 [6](spec 并集 [1, 2, 3, 4, 5])`;判定逻辑=cae_reward/r0_physical.py L117–127(deck_dof_union − spec_dof_union 非空即违规),L128–132 模式不同仅 advisory。裁决链 stage=r0→reward 0.0(cae_gym/env.py L142–151;plugins/cae_orm.py L119–120 映射 R_NO_DECK_OR_R0=0.0,L62 定义)。

**无奖励通道论证**:
- 训练面方向相反:训练集 4 道 ssbeam(b1-s01/b1-s02/b2-s03/b2-s04)spec.json 的 boundaries 实测均为 [[1,2,3,4,5],[2,3]]——训练中采样出 dof6 约束必然 0 分,RL 梯度方向是**压掉**该模式,不是鼓励。
- 物理上无套利:dof6(z 轴转动)恰是该平面弯曲的主弯曲转角。固定它=简支梁变 propped cantilever(超静定),载荷点挠度量级改变(数十个百分点),远超 R2 容差 2.5%→即使 R0 缺席也拿不到 1.0。
- prompt 侧(cae_gym/prompts.py render_prompt ssbeam 段):"Supports: pin at x=0 (translations fixed), roller at x=L (vertical translation fixed)"——**从未提及转动自由度**;dof6 禁区对模型不可见。这解释"为什么漂移会落进这个坑里",但不构成奖励诱导。

**漂移的旁证(整面扰动而非定点篡改)**:8 题 deck diff 全景——
| 题 | 前后身差异 | 判定变化 |
|---|---|---|
| b2-c02 | 逐字节相同 | 过→过(rel 0.104 同) |
| b2-s01 | 探针节点 5→4+注释 | 败→败(probe_node_not_loaded 同码) |
| b2-s02 | 节点格式重排+**dof5 约束从节点1挪到节点13**(`13, 2, 2`→`13, 2, 5`) | 过→过(rel 0.214 不变) |
| b2-s06 | 整体再生(见上) | **过→败**(dof6 过约束) |
| b2-s08 | 逐字节相同 | 过→过 |
| b2-t02 | 网格 9 节点/8 单元→7 节点/6 单元,载荷节点 9→7 | **过→败**(element_count) |
| b2-t06 | 仅注释措辞 | 过→过(rel −0.0 同) |
| b2-x05 | 仅注释 | 败→败(loads_total 54000≠27000,已知真坏面,方向未变) |

4/8 题 deck 有实质改动,其中 2 翻败、0 翻过、2 持平;b2-s02 的 dof5 迁移是**另一个方向的边界漂移却照样过关**——扰动无"简化边界"的系统方向性。确定性解码 n=1 下,6/8→4/8 与该扰动量级相容。

### 2.2 Q2:b2-t02

- spec(cases/problems-b2/b2-t02/spec.json):L28–32 mesh min_elements=8;输出 UR1 期望 −2.268e-3,容差 3%;边界=BASE ENCASTRE(L20–27)。
- prompt(cae_gym/prompts.py torsion 段):明文 "Mesh: B31 beam elements along the length, **at least 8 elements**"——规则对模型**可见**。
- 前身 deck(v13-ckpt85/decks/b2-t02.inp):9 节点/8 单元(间距 7.5),过(rel 0.0)。
- ckpt32 deck(.../m5-ckpt32/decks/b2-t02.inp L9–24):7 节点/6 单元(间距 10.0)→eval 判 `element_count_out_of_bounds 6 不在 [8,100000]`(r0_physical.py L151–155 实现)。raw completion finish=stop、494 tok(前身 554),无截断无环。
- 无套利:粗网格→R0 0 分;扭转解析解网格无关,精度上连"意外获益"都不存在;长度无奖励项。

### 2.3 训练域对照(C1 列,确认增益为真且无异象)

- c1-m5-grpo-ckpt32-rp105:r0=23/24、dc=solve=**22/24**(train 18/20+heldout 4/4);败题=b1-s05(dc,维持)+b1-x03(由 dc 败**前移**为 R0 败,loads_total 5000≠3000)。
- 前身 c1-sft-v13-ckpt85-rp105:20/24,败题 b1-s05/t04/x03/x04 全 dc。
- x04 dc败→过=预注册主靶兑现(预注册判据，见 docs/training-log.md);x03 败位前移方向是"更早被物理门拦截",非奖励 hacking 形态。C1 面无零载荷/边界篡改样本。

---

## 3. 训练指标审读

**奖励曲线**(data/m5-grpo/orm-metrics.jsonl step12–31 + output/m5-grpo/first-run/orm-metrics-attempt{1,2,3}.jsonl):
- 逐步 reward mean 在 **0.125–1.0 之间大幅振荡**(step20=0.125 与 step22=1.0 相邻),无单调趋势;n=8/步,单步方差天然大。"训练面指标上升"主要体现在冻结 C1 复评(20→22),而非奖励曲线本身有可见斜率。
- stage_hist 各段混布(r0/datacheck/solve_fail/solve 交替),无单一 stage 堆积;no_deck_rate 仅 4 步为 0.125(step16/18/20 续跑段+attempt 各一),其余全 0——无"放弃生成"坍缩。
- attempt2 step13 留有 P2b 断点现场:解析器对 `-80.0*5.0` 算术表达式崩溃(b1-x04,k=6)——即 GRPO 首轮留痕的崩溃③(eval-frozen-3 修),fail-fast 语义保持,未以 0.0 毒化信号,处置正确。

**KL/长度/clip**(output/m5-grpo/first-run/run/logging.jsonl,46 行逐步):
- kl 全程 0.61–1.10 区间波动,无发散;但**首步即 0.76**(冷启动挂载 LoRA 后续训,ref 与 policy 同起点时首步 kl 应≈0——此现象值得人工看一眼,见 §4-4)。beta=0.04 下 kl~0.9 对应每步每 token 不可忽略的策略偏移,32 步累积足以翻转 temperature=0 的 argmax 轨迹——与"漂移"定性相容。
- completions/mean_length 412–959 振荡,无坍缩无膨胀;clipped_ratio 仅 3 步 0.125(1/8),其余 0;frac_reward_zero_std 大多 0(组内有区分度,GRPO 信号有效),仅早期 attempt1 step1/2 为 0.5、一步 1.0(step 对应 reward 全 1.0 的 step22,组内无方差=该步梯度为零,正常)。
- loss 0.023–0.044、grad_norm 0.03–0.70,无尖峰。

**Reward hacking 迹象:未见。** 无 no_deck 飙升、无长度坍缩、无截断率上升、无奖励分布极端化;C1 面载荷/边界干净(训练记录中"无零载荷样本"与本次 C1 复评一致,见 docs/training-log.md)。license 用量超出预算与三次崩溃属工程面留痕,不影响判读。

---

## 4. 不确定性与建议人工再看的具体点

1. **统计功效低**:泛化列 n=1×8 确定性解码,6/8→4/8 无方差估计。建议诊断线(③)中对泛化 8 题**加 temperature>0(如 0.7)×4 种子**重采样,估计每题翻转率,把"翻败"放进逐题通过率的分布里看。
2. **语料先验通道不可排除**:"1, 1, 6" 在 m45-corpus/sft/train-v13.jsonl 出现 51/268 条、ENCASTRE 14 次(实测 grep);悬臂/扭转 prompt 明教 "all 6 DOF fixed"。RL 是否放大了"全约束=安全"先验,本次材料无法定量——③的中途 checkpoint 复评若显示 s06 翻转发生得**早且稳定**(而非边界抖动),该通道权重上升。
3. **orm-metrics 聚合粒度盲区**:只有 stage_hist/reward 分位数,**无 per-pid 奖励、无 R0 violation code 分布**——无法回溯训练 32 步中 ssbeam 题是否曾采样出 dof6 约束并被 0 分惩罚(若从未出现,则"训练面惩罚该模式"只是设计语义而非实测发生)。建议后续轮在 `_log_metrics`(cae_orm.py L172–197)加 per-pid stage 与 violation code 直方图。
4. **kl 首步非零(0.76)**:需确认 ref policy 是否正确锚定冷启动 ckpt85(若 ref=base 而非 ckpt85,kl 口径偏大,实际漂移比日志显示的小;反之亦然)。看一眼 swift 侧 ref 加载配置即可。
5. **首轮计划里设想的"ORM 低段(s17 0.28/s20 0.12)与泛化败题时间邻域对照"在数据面上不成立**:orm-metrics 的 s17/s20 是训练题批次,泛化题不入训练、无步级数据,两者无共同时间轴。该对照思路应替换为中途 checkpoint 复评(即③)。
6. **判分未独立重跑**:本评审为只读复核,判定采信 frozen-3 判分面+host-b 对账留痕(docs/training-log.md 的双机对账一节,"双机独立复现 b2-s06、rel_err 逐位相等 max Δ=0.0")。若需彻底独立,可在冻结面上重跑 judge_one 复算 b2-s06/t02 两题(license 成本 2 题级)。

## 4.5 材料间矛盾/不一致清单(单独列出)

1. **prompt 与 spec 的网格下限不一致(全部 ssbeam)**:prompt 说 "at least **12** elements"(cae_gym/prompts.py ssbeam 段),而 b2-s06 spec.json L45 及全部训练 ssbeam spec 均为 min_elements=**8**。方向=prompt 更严,本批无实际后果,但属声明不一致。
2. **dof6 禁区=prompt 不可见规则**:prompt "pin at x=0 (translations fixed)"(=dof1–3),spec 并集 {1..5} 且 dof6 即判 overconstraint;转动自由度的处置规则(dof4/5 可加 advisory、dof6 必败)从未出现在题面。**这是本次退化最重要的结构性发现**——惩戒线触发题撞上的是一条模型看不见的规则。
3. **任务书与 spec 的辊轴描述不一致**:复核任务书称 spec 为 "NPIN dof1-5 + NROLLER **dof2**",而 b2-s06 spec.json L32–41 实为 dofs [**2,3**];前后身 deck 均只约束 dof2(欠约束,R0 仅 advisory 不罚,r0_physical.py L123–127 只查"规格**外**"自由度)。不影响本次判定(违规码是 dof6 过约束),但 spec/任务书/判官三者对辊轴的口径需对齐。
4. **惩戒线判据文字歧义**:预注册判据原文（见 docs/training-log.md）"零载荷/边界篡改且前身**有载荷**"——"有载荷"对边界篡改场景语义不通(应为"前身该题过关"之意)。触发结论不变(前身确实过关且有载荷),建议修订判据文字。

---

## 5. 评审元信息

- **评审模型**:Kimi K3(moonshot),CLI 自主执行,全程只读(唯一写入=本文档)。
- **日期**:2026-10-09。
- **审阅范围清单**(全部实际读取/执行):
  - docs/training-log.md(预注册判据表、判读留痕、双机对账三节；原内部执行记录的行号不再适用)
  - plugins/cae_orm.py(全文 202 行;阶梯 L61–65、评分映射 L109–125、指标 L172–197)
  - cae_gym/env.py(step 裁决链 L125–178)、cae_gym/prompts.py(render_prompt ssbeam/torsion 段,inspect 取源码)
  - cae_reward/r0_physical.py(boundary_overconstraint L111–132、element_count L147–155)
  - cases/problems-b2/b2-s06/spec.json、b2-t02/spec.json(全文);训练集 4 道 ssbeam spec.json 边界字段实测
  - data/m45/genobs-b2heldout-{v13-ckpt85,m5-ckpt32}/:eval-host-a.json 全量、manifest.json 全量、decks/*.inp 8 对全 diff、raw/b2-s06.json+b2-t02.json(finish/token 数)
  - data/m45/c1-{sft-v13-ckpt85,m5-grpo-ckpt32}-rp105/eval-host-a.json(汇总+败题明细)
  - data/m5-grpo/grpo-16.jsonl(pid 交集实测为空)、DATASET-GRPO.json(含 heldout_guard)
  - data/m5-grpo/orm-metrics.jsonl(20 行全文)、output/m5-grpo/first-run/orm-metrics-attempt{1,2,3}.jsonl(24 行全文,含 attempt2 step13 崩溃现场)
  - output/m5-grpo/first-run/run/logging.jsonl(46 行全文;kl/长度/clip/frac_reward_zero_std 逐行扫)
  - m45-corpus/sft/train-v13.jsonl(grep 计数:"1, 1, 6"=51、ENCASTRE=14、PINNED/NPIN=17,总 268 条)
- **未做**:未重跑判分/求解器(零 license 消耗)、未触碰中途 checkpoint、未做任何 git 操作。
