# batch1 问题集（M3 第一波）

模板参数化生成器 `problem_gen/`（analytic 公式 + 四族 builder + batch1 定义）。
发射：`python -m problem_gen.batch1 --out cases/problems`（生成时逐题过 R0 自洽，
fail loud）。真求解全批验证：`CAE_REWARD_REAL_SOLVER=1 python scripts/verify_problems.py`
（判读走真值链，不读退出码）。

## 布局与切分

- `<pid>/spec.json` + `<pid>/deck.inp`：问题规格（M3 schema v0）与参考 deck
- `MANIFEST.json`：切分规则 `sha256(id)%100<20 → heldout`（第一天起生效，确定性）
  ——batch1 切得 20 train / 4 heldout（16.7%，随批次增长收敛 20%）
- `results/batch1-verification.json`：全批真求解证据

## 四族 24 题

| 族 | 数 | 解析口径 | 实测 rel_err（验证跑） |
|---|---|---|---|
| cantilever_b31 | 8 | Timoshenko δ=PL³/3EI+PL/GAs（As=A/1.2）；含 c08=c01 网格加密探针（10→20 单元，0.074%→0.030%） | 0.02–0.13% |
| ssbeam_b31 | 6 | Pa²b²/3EIL+Pab/LGAs（中载退化 M1-S3 已锚定）；含非中载 frac=1/3 | 0.06–0.23% |
| torsion_shaft_b31 | 6 | θ=TL/GJ，J=πd⁴/32（LIRAM-LIN 语料短板族，刻意加厚） | ≈0% |
| tension_cps4r | 4 | U1=σLx/E；U2=−νσLy/E（Poisson 横缩） | ≈0% |

锚点题与 M1 对表：b1-c01↔M1-S1（−0.19196 修正）、b1-s01↔M1-S3、b1-x01↔M1-S2。

## 实证复盘（写进生成器的教训）

1. **平面梁必须显式约束出面自由度**：仅约束 dof 1/2 时，中载题带 3 条
   NUMERICAL SINGULARITY 警告侥幸完成、非中载题（b1-s04 首验）零主元中止——
   deck 不得依赖求解器运气。已改教科书式平面理想化（左端 1–5、右端 2–3，
   dof 6 面内转动保持自由），守卫测试 `test_ssbeam_out_of_plane_constrained` 钉死。
2. **载荷必须落在节点上**：nelem 取 12 的倍数保证 frac∈{1/2,1/3,1/4} 对齐
   （首验 b1-s06 因 nelem=16 时 x=60 非节点，实际加载 x=56.25 → 6.6% 偏差）。

## batch1 诚实边界

方形截面 only（RECT 非对称 n1 方向歧义待定向验证）；全显式网格（生成式
*NGEN/*ELGEN 属 M3 本体）；扭转只到圆轴实心截面；held-out 比例 16.7%（24 题小样本）。
