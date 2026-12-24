# gfx936：DeepSeek-V4.1 BF16 Mega Gate

**默认关闭的算子级实现，已在 BW151（gfx936 / 80 CU）上完成 DTK 编译、反汇编和 LightOp 对拍。**
它只接管符合下列条件的 MoE Gate（无重映射或静态置换），不是 gfx936 整步执行器。单卡实测与输入范围见下文；不要据此放宽 SM103 SPEC。

## 接入边界

```text
DeepSeek MoE → TopK.forward_hcu_mega_gate（保留 DAS 路由与 mask 校验）
  ├─ 无专家重映射 → hcu_bf16_logical_mega_gate → hcu_gate.logical_mega_gate
  ├─ 静态置换 + 新版 LightOp → hcu_bf16_static_mega_gate → hcu_gate.static_mega_gate
  └─ 静态置换 + 旧版 LightOp → hcu_bf16_mega_gate → 原 LightOp + DAS remap
前两个入口：未注册或不支持 → 各自原 LightOp；命中 → gfx936_gate_scores → gfx936_gate_top6
```

仅限 gfx936 / 80 CU、连续同设备 BF16 `X[M,5120]` 与 `W[384,5120]`（16 B 对齐）、
FP32 `bias[384]`（32 B 对齐）、BOOL `mask[M]`、Top-6，M 为 6 到 48 的 6 的倍数，或 96。
DAS 的 DeepEP、DeepGEMM、LightOp 及路由检查不变。动态 EPLB、Hash 和共享专家不在范围内。

- **无专家重映射**：仅当 `expert_location_dispatch_info is None` 且未启用 remapping。
  使用 FP32 累加结果直接打分并返回 FP32 logits；传空指针，输出逻辑 ID，不构造恒等映射。
  LightOp 需支持 `return_logits`、`renormalize`、`apply_scale`，不要求 `logits_dtype`。
- **静态置换**：要求 LightOp 支持 `logits_dtype`。DAS 在捕获前校验并缓存
  INT64 `physical_map[384]`。打分前将 logits 舍入到 BF16，输出物理 ID。

未命中时不启动插件 kernel；编译或启动错误直接上报，不在已经提交工作后重算。

### 直接运行（不加载 DAS，不依赖 LightOp）

在插件根目录 `source /opt/dtk/env.sh`，使用 HIP PyTorch，设置 `PYTHONPATH=$PWD` 或安装插件。

```python
import torch
from sgl_nvidia_mega.deepseek_v41.gfx936.mega_gate import static_mega_gate

x = torch.randn(6, 5120, device="cuda", dtype=torch.bfloat16)
w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16) * 0.03
b = torch.zeros(384, device="cuda", dtype=torch.float32)
mask = torch.ones(6, device="cuda", dtype=torch.bool)
physical = torch.arange(384, device="cuda", dtype=torch.int64)
weights, ids, logits = static_mega_gate(x, w, b, 6, True, 1.5, True, mask, physical)
```

调用者保证 `physical` 是合法置换；直接 API 只检查张量元信息，不做 D2H 校验。返回顺序是
DAS 的 FP32 权重、INT64 物理 ID、FP32 logits，**不同于** LightOp 公开 API 的 ID 在前。
首次调用在输入设备上 JIT 并缓存两个函数，须在 graph capture 之前进行。每次调用分配独立
`scores`，最大 `96*384*4 = 147456` 字节；两次启动使用同一条 PyTorch 当前流，无全局计数器。

### DAS 启用方式

在 `sgl-nvidia-mage` 与 `sglang-das` 的共同父目录，给原有 DSV4.1 启动命令增加下列环境变量：

```bash
export PYTHONPATH="$PWD/sglang-das/python:$PWD/sgl-nvidia-mage:${PYTHONPATH:-}"
export SGLANG_PLUGINS=nvidia_megakernel  # 另有插件时加入原有逗号列表
export SGLANG_USE_LIGHTOP=1
export SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE=1
export SGLANG_NVIDIA_MEGAKERNEL_GFX936_GATE=1
```

这是 gate-only 注册模式，**不要加 `--enable-nvidia-megakernel`**。命中后每设备首次加载打印
`Loaded gfx936 Mega Gate`。只看到插件注册日志不表示命中。取消最后一个变量并重启
即可回到原注册模式与 LightOp 基线。启动前先完成下方实机测试。

在逻辑路由 M=6 上另设 `SGLANG_MAGE_GFX936_PACKED6=1`，加载后预排布冻结的 Gate 权重，使用 64 线程 Top6。只在地址和版本有效时读取缓存，其他 M 或静态映射保留普通路径。重载后重新准备权重并捕图。

## 从 LightOp 到 gfx936 的设计选择

参考 LightOp `b20918931e8f201b39e8577030f5cae3777d2214`，路径均相对该仓库。

| 参考源码 | 本实现与原因 |
| --- | --- |
| `csrc/include/hcu_mmac.h`、`csrc/include/moe_gate_utils.cuh` | 使用 `__builtin_amdgcn_mmac_f32_16x16x16bf16`，输入两个 4×short，FP32×4 累加。目标 ISA 为 `v_mmac_f32_16x16x16_bf16`，不是把 NVIDIA `mma.sync.m16n8k16` 改名。 |
| `csrc/kernels/moe_gate/bf16_mega_gate_hcu.cu` | 4 个 wave64；`lane%16` 对应专家行，`group=lane/16`。K 从 `wave*32+group*8` 开始，步长 128，每轮 16 B 加载，先 W 后 X 两次 MMAC；第 j 个结果对应 `group+4*j` 号 token。LDS 2 KiB 按 `(w0+w2)+(w1+w3)` 合并，尾行补零并参加所有 barrier。 |
| `csrc/mqa_logits/bf16/ops.hpp` | 可参考首条 `s_nop 0; v_mmac_...` 的独立零累加器与 `buffer_load_dwordx4`。本版只使用 builtin 与对齐向量加载；真实指令和依赖等待以反汇编为准。没有引入 gfx938 专用 MLS、`_lit_lts` 或 CUDA cluster。 |
| `csrc/include/moe_gate_utils.cuh::topk_row` | 仅静态路由先将 logits 以最近偶数舍入到 BF16；两条路径都以 FP32 算 `sqrt(softplus(x))`，阈值 20。每 32 lane 处理一行，每 lane 12 个候选；用 64 位键反复取最大，代替参考的四元素排序网络。排名加 bias，NaN 按 +Inf、同分取小逻辑 ID；权重不加 bias，按 rank 顺序求和，和大于零时才归一化，按需缩放，仅静态路由最后映射物理 ID。padding 输出 `(-1, 0)`。 |

| M | BM × BN | GEMM 线程数 | Top-6 网格 |
| --- | --- | --- | --- |
| 6、12 | 4 × 16 | 256 | M/2 个 wave64 |
| 18、24 | 8 × 16 | 256 | 同上 |
| 30、36、42、48、96 | 16 × 16 | 256 | 同上 |

LightOp 后四档用 512 线程，后四个 wave 不做 GEMM，参与最后完成 CTA 的 Top-K。本版拆成两次
启动，生产者只保留四个 wave。代价是第二次启动和中间分数读写，Top-6 网格也很小。
若回到单 kernel，必须实现生产者发布数据、设备域 acquire/release 计数、消费者同步、
逐 stream 状态与安全重置；不能用 `__syncthreads()` 代替跨 CTA 的可见性协议。

## 验证与继续移植

在插件根目录运行（CPU 测试使用 Python 3.10+；实机对拍另需上述 LightOp 与 pytest）：

```bash
python ../sglang-das/test/manual/dsv4/check_gfx936_gate.py "$PWD"
# 下列命令只在已分配的 gfx936 / 80 CU 计算节点执行
source /opt/dtk/env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HIP_VISIBLE_DEVICES=0  # 换成已确认空闲的设备
export SGLANG_CACHE_DIR=$(mktemp -d)
T=test/kernels/test_deepseek_v41_gfx936_gate.py
python -m pytest -q "$T"
python "$T" --bench --stress 32 --samples paired.json
python "$T" --bench --weights 8 --samples rotating.json

# DTK 26.10 的 hipcc --genco 缓存是 Clang offload bundle，不能直接按 ELF 读取。
for obj in "$SGLANG_CACHE_DIR"/sgl_nvidia_mega/gfx936_mega_gate-*.hsaco; do
  /opt/dtk/llvm/bin/clang-offload-bundler --type=o --input="$obj" --list
  /opt/dtk/llvm/bin/clang-offload-bundler --type=o --unbundle --input="$obj" \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx936 --output="$obj.elf"
  /opt/dtk/llvm/bin/llvm-readelf -n "$obj.elf" > "$obj.metadata"
  /opt/dtk/aillvm/bin/llvm-objdump -d --mcpu=gfx936 "$obj.elf" > "$obj.isa"
  grep -E 'v_mmac|load_dwordx4|ds_(read|write)|s_barrier|scratch_' "$obj.isa"
done
```

## 2026-12-22 静态映射单卡实测（加入逻辑 ID 分支前）

BW151，gfx936 / 80 CU，DTK 26.10，HIP 7.2.26365，PyTorch 2.13.0，Python 3.12。
对照为容器已安装的 `lightop 0.6.0+dtk2610.torch2130.2612102122.gd1890b`，
不是以设计参考源码 `b2091893` 重新构建的 wheel。DAS 加载的是本次同步的 Python 源码。

- pytest 12/12 通过：8 种 M 的 eager 与修改输入、mask 后的 graph 回放，以及 4 种归一化与缩放组合下的并列、NaN/Inf bias、静态映射和全 padding。
- 8 种 M × 4 种模式 × 32 次随机回放 = 1,024 组。每次原地更新 X、W、bias、mask 和物理映射。ID 不同数为 0，logits、权重最大绝对误差均为 0。验收容差为 ID 和 logits 数值相同、权重 `rtol=1e-5, atol=2e-6`。
- DAS 实际加载插件、调用 `hcu_bf16_static_mega_gate`，8 个支持的 M 均进入插件，M=7 回退 LightOp。eager 和回放均与基线一致。没有启动完整模型或多卡 DeepEP。

反汇编对象是 JIT 实际加载的 bundle（SHA-256 `92bc91e835961b990f9c6ba66996e5854b45cd1cdb5799fb7ffeee88d6a92932`）
中提取的 gfx936 ELF。下表为静态资源和指令位置数，不是动态执行计数。

| 符号 | Wave | VGPR / SGPR | LDS | Private / Spill | 指令证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| `gfx936_gate_scores` | 64 | 23 / 22 | 2048 B | 0 / 0 | 2 处 `global_load_dwordx4`，`s_waitcnt vmcnt(0)` 后 2 条 `v_mmac_f32_16x16x16_bf16`，各 2 处 `ds_write_b128` 和 `ds_read_b128`，3 处 `s_barrier` |
| `gfx936_gate_top6` | 64 | 42 / 18 | 0 B | 0 / 0 | 66 处 `ds_bpermute_b32` |

### Graph 回放延迟

**M=30/36/42/48 时，两阶段插件在两种回放下都更快。** 单权重延迟下降 6.38%–7.59%，
轮换 8 组权重时下降 3.44%–4.36%。M=6/12/18 原 LightOp 更快。M=24 在轮换时只差
0.046 μs，暂不据此切换。这里没有修改线上分流策略：显式开启插件仍覆盖所有 8 个 M。

下表单位为 μs/次 Gate，变化 = 插件中位数 / LightOp 中位数 − 1，负值表示插件更快。
胜数表示同一对里插件计时更短的次数。

| M | 单组 LightOp | 单组插件 | 变化 | 胜数 | 轮换 LightOp | 轮换插件 | 变化 | 胜数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 22.218 | 22.679 | +2.07% | 0/80 | 28.066 | 28.401 | +1.19% | 0/20 |
| 12 | 22.128 | 22.246 | +0.53% | 1/80 | 28.195 | 28.477 | +1.00% | 0/20 |
| 18 | 23.807 | 23.922 | +0.49% | 11/80 | 29.195 | 29.253 | +0.20% | 0/20 |
| 24 | 23.518 | 23.275 | -1.03% | 80/80 | 29.408 | 29.362 | -0.16% | 19/20 |
| 30 | 28.736 | 26.694 | -7.11% | 80/80 | 32.348 | 30.939 | -4.36% | 20/20 |
| 36 | 28.090 | 25.957 | -7.59% | 80/80 | 32.046 | 30.945 | -3.44% | 20/20 |
| 42 | 28.537 | 26.717 | -6.38% | 80/80 | 32.330 | 31.128 | -3.72% | 20/20 |
| 48 | 28.905 | 26.850 | -7.11% | 80/80 | 32.795 | 31.382 | -4.31% | 20/20 |

- 每个 M 各预热 50 次，再用 HIP events 测 20 对，每对交替 AB/BA 顺序，每条路径连续回放 300 次。单组权重按 4 个独立进程合并为 80 对；轮换权重测 1 个进程 20 对。取每路径所有组的单次调用均时的中位数，不含 JIT、分配与 graph 捕获。
- 单组图每次调用一个 Gate（权重 3.75 MiB）；轮换图顺序调用 8 个 Gate（不同地址，权重共 30 MiB，设备报告 L2 为 8 MiB），用单次回放耗时除以 8。同一图中重复使用 X、bias、mask 和映射，因此这不是冷缓存测试，也不是完整解码延迟。
- 首选验证 M=30/36/42/48 的按形状分流，保留其他 M 的现有 LightOp。后续如需提速，先分析 MMAC 前 `s_waitcnt vmcnt(0)` 与加载重叠、Top-6 的跨 lane 交换成本；不能仅凭静态指令数归因。是否融合成单 kernel 需同口径实测。
