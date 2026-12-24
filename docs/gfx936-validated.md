# gfx936 局部优化：DeepSeek-V4.1 Flash W4A8

配套 `sglang-das` 的 `test/manual/dsv4/gfx936_mage_env.sh`。所有路径显式启用，
不启用整步 CUDA 后端，不改变 AMD mHC Boundary、DeepEP、W4A8 MoE 和 Shared 两次 GEMM。

|方向|启用条件与行为|
|---|---|
|[Gate](gfx936-mega-gate.md)|`SGLANG_NVIDIA_MEGAKERNEL_GFX936_GATE=1`，使用原 DAS 路由检查及 LightOp 回退。`SGLANG_MAGE_GFX936_PACKED6=1` 只为无物理映射的 M=6 使用预排布 Gate 和 wave64 Top6。|
|Wo6|`SGLANG_MAGE_GFX936_WO6=AB`，目标 Verify M=6。A 合并 inverse RoPE 与分组 INT8 量化，B 合并 WoA 输出缩放、BF16 舍入和 WoB 输入量化。原生 WoB GEMM 及通信不变。未打包时使用 `SGLANG_MAGE_GFX936_WO6_RANK=27`。|
|WoA 预排布|`SGLANG_MAGE_GFX936_WO6_PACK=1`，使用 9d22 而非 rank 27。算法与设备、库版本有关，应在目标环境复核。|
|单份权重|另加 `SGLANG_MAGE_GFX936_WO6_SINGLE=1`。加载期间允许临时分片，最终参数与缓存共用存储，40 层只多约 35 MiB padding，不再保留第二份约 1.28 GiB 的打包权重。仅用于冻结权重，关闭权重缓存；重载后重新准备并捕图。|
|Shared6|`SGLANG_MAGE_GFX936_SHARED6=1`，连续 BF16 `[6,4608]`、limit=10、非 SP 且下投影可消费预量化输入。仅融合 clamp、SiLU 乘法及动态量化。|

## F19 多 M 扩展

改用 DAS `test/manual/dsv4/gfx936_f19.sh`，在单份预排布权重基础上启用
`SGLANG_MAGE_GFX936_VERIFY_MULTI=1`、`SGLANG_HCU_DSV41_NATIVE_MODE=serial`。
DSPARK block 5 的每卡 BS=1/2/4/8/16 分别对应 Verify M=6/12/24/48/96。
Wo6 与 Shared6 共用这五档，WoA 前三档使用 `9d22`，后两档使用 `7922`。
算法复测见 DAS `test/manual/dsv4/tune_gfx936_wo6.py`。仅在对称的 Verify 图中
切换 Native；非哈希目标层由 `gfx936_gate_scores` 和 `gfx936_top6_native_stage`
产生路由与 IPC 数据，再由 Humming 消费。不是把整个 MoE 融成一个 kernel。

## 与 R16 INT8 Service 共存

在基线和 F19 两组均保留 `SGLANG_DSV41_INT8_SERVICE_OPT=1`。仅目标 Verify
在 AB、PACK=1、SINGLE=1 且 WoB 支持量化输入时优先走 Wo6；否则使用 Service。
Wo6 的输入 pitch 是 4096，Service 根据 M 选择，二者只共享 stride=4325376 的
权重，不共享激活缓冲或 GEMM 描述符。`MAGE_WO6_PLAN` 的 `alias=True` 表示
计划直接引用已加载的参数。配套 DAS `check_gfx936_plans.py` 检查八卡计划。
Draft、LM Head 和 Markov Head 不应关掉 Service。R16 全 32 档捕图还需开启
`SGLANG_HCU_DSV41_NATIVE_R16_GRAPHS=1`，非特化档位只用原生 Native。

## 实验来源与复核

以下是分支提取前的实验记录，不是整理后提交的复跑成绩。8×BW151 gfx936、80 CU，
DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8，TP/DP/EP 8，DSPARK block 5，
8 并发固定 512→128、贪心忽略 EOS，每组独立起服一次，2 轮预热 + 10 轮 HTTP
输出吞吐中位数，含 prefill。不同批次不要相减归因。

- 静态比例 0.80：LightOp 828.81，Gate-only 833.77，Packed6 + rank 27 + AB
  876.52，另加 9d22 预排布 883.69 tok/s。后一项相对 AB 提升 0.82%。
- 静态比例 0.78，GPU 2–5 有既有显存占用：单份 9d22 为 916.98，另加 Shared6
  为 919.58 tok/s（+0.28%，范围重叠）。GSM8K 分别为 98/100 和 99/100。
  Shared 激活核时下降 22.57%。WoB DOT6 降低核时但未稳定改善服务吞吐，
  WoA DOT6 切换 NT 布局后吞吐下降，均未纳入。没有合并 FX、实验性 mHC、W4A8 替换。

在目标机器先运行 DAS `test/manual/dsv4` 下的 `check_gfx936_gate.py`、
`check_gfx936_wo6.py`、`check_gfx936_shared6.py`。每张目标 Verify 图应有 40 对
`gfx936_gate_scores_packed6` / `gfx936_gate_top6_packed6`，40 组
`_wo6_inverse_quant` → `Ailk ... MT128x32x128` → `_wo6_scale_quant` → 原生 WoB，
开启 Shared6 时有 40 次 `_shared6_clamp_quant`。不以环境变量或注册日志代替命中检查。
