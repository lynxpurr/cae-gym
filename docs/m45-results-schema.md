# M4.5 评测结果 schema

> 评测口径见 [m45-eval-protocol.md](m45-eval-protocol.md)。
> 双机产出走同一 schema（`scripts/judge_decks.py` 保证字段面），
> 使交叉对账可脚本化。承 A 臂 `m4-frontier-zeroshot-glm53.json` 同构扩展。

## run 目录布局（`data/m45/<run-id>/`）

```
<run-id>/
  manifest.json      # 见下；run 标识/模型/adapter/参数/语料版本
  decks/<pid>.inp    # 模型产出的 24 副 deck（判分输入，双机共享件）
  eval-host-a.json   # 本机判分结果（schema 见下）
  eval-host-b.json   # host-b 独立复跑结果（同 schema）
```

## manifest.json

```json
{
  "run_id": "c1-sft-lora-v0",
  "arm": "C1",
  "model": "Qwen3-4B-Instruct-2507",
  "adapter": "output/m45-sft-lora/checkpoint-<n>",
  "sft_dataset": {"source_md5": "7f611d…", "train": 90, "heldout": 10,
                   "admission": "r0_pass AND r1_pass"},
  "framework": "ms-swift 4.5.x",
  "temperature": 0, "max_new_tokens": 16384, "seed": 20261006,
  "date": "2026-10-XX", "author_machine": "host-a"
}
```

首跑实例参照（vllm 推理栈）：`framework: "vllm 0.31.0
(py3.13.12)"`——字段记**推理框架**及版本（swift infer 或 vllm 均合法，
如实记）；另可加 `model_path`（本地权重路径）、`problems`/
`decks_extracted`/`infer_wall_s` 等执行统计。

## eval-<machine>.json

顶层（承 A 臂字段 + 双机段）：

| 字段 | 类型 | 说明 |
|---|---|---|
| run_id / model / machine | str | 与 manifest 对齐；machine=host-a/host-b |
| total / r0_passed / dc_passed / solve_passed | int | 漏斗计数 |
| by_split | obj | train/heldout 各 {pass,total} |
| results | list | 逐题行（下表） |

逐题行：

| 字段 | 类型 | 说明 |
|---|---|---|
| id / family / split | str | 题号/族/切分（batch1 MANIFEST 对齐） |
| stage | str | 走到的最后关卡（r0/dc/solve） |
| r0_passed / r0_violations / advisory | — | R0-physical 判定与违规码 |
| probe_node / probe_source | int/str | 探针声明 |
| dc_ok / dc_errors | — | datacheck 判定（真值链，不读退出码） |
| solve_ok / r2_failures / rel_err_pct | — | solve+R2；rel_err 对首输出 |
| judge_wall_s | float | dc+solve 墙钟（双机耗时对比用） |
| ok | bool | 端到端成功 |

## 对账产物（host-a 侧归拢，随 eval 入 run 目录）

`crosscheck.json`：逐题 stage 一致性矩阵 + 不一致清单 + 过关题
rel_err 双机差值表。判定一致性 24/24 且 max|Δrel_err| < 1e-6 为
交叉验证通过（M1-C 逐字节先例的评测版判据）。
