# M1 冒烟三题（解析真值）

单位 mm-N-MPa。运行：`abaqus job=<name> datacheck interactive` 后 `abaqus job=<name> interactive`；
判读：`.sta` 末段 COMPLETED + `.dat` 节点位移表（按 `AT NODE` 块解析）。

| deck | 真值 | 判据 |
|---|---|---|
| m1-s1-cantilever-b31.inp | U2@tip = −0.190476（B31 剪切 +0.8% → ≈ −0.1920） | ±3% |
| m1-s2-tension-cps4r.inp | U1 = 4.7619e-3；U2@n3 = −1.4286e-3（单元级精确） | ±1% |
| m1-s3-ssbeam-b31.inp | U2@mid = −0.011905（剪切 +3% → ≈ −0.01228） | ±5% |

结果快照：`results/host-a.json`（首机全过）。原始求解产物不入本仓。
