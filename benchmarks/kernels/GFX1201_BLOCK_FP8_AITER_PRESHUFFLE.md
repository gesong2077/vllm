# gfx1201 精确 128x128 block-FP8 B-preshuffle 设计记录

## 结论

AITER 当前已经有精确 blockscale 的 B-preshuffle 算子：
`gemm_a8w8_blockscale_bpreshuffle`。它不是 per-token/per-channel 的
`gemm_a8w8_bpreshuffle`，数学语义与 Qwen checkpoint 的 128x128 权重量化及
1x128 激活量化一致。权重 scale 仍使用 `[ceil(N/128), ceil(K/128)]`，无需
重新量化或改变 scale。

该方向值得做独立可行性测试，但尚不能接入生产调度。当前生产 Triton 在主
shape 大约 200--206 TFLOP/s/卡，230 TFLOP/s 需要再提升约 12%--15%。
230 TFLOP/s 是 R9700 dense FP8 峰值 383 TFLOP/s 的约 60%，硬件上并非不合理；
但只有 preshuffle 同时减少 WMMA 前的 B 重排、LDS/VALU 指令和 VGPR 压力时才有
希望达到。仅改善显存连续性不足以解释这一级提升，因为大 M GEMM 并非显存带宽
受限。

## gfx1201 代表 shape 实测（本轮拒绝）

在 GPU1、M=4608/N=17408/K=5120、warmup=10、iterations=30、repeats=3 下，
复用现有 CK-Tile tune module 的 kernel 0，并显式设置 `preshuffleB=true`：

- 生产 Triton：200.13 TFLOP/s；
- AITER prepared-AQ：74.60 TFLOP/s；
- AITER current-e2e：74.52 TFLOP/s；
- 一次性 B pack：1.078 ms；动态 AQ layout：0.01304 ms；
- sample mismatch ratio：97.998%，max absolute error：1.421875。

因此现有 gfx1201 K=16 kernel 0 同时未通过数值正确性和性能门槛，本轮明确禁止
接入生产。专用 preshuffle tune module 的候选已从 16 个缩到 6 个，但 CK-Tile
JIT 在 530.4 秒后仍没有生成首个最终 `.o`；按资源上限停止并清理进程，未生成
tuned CSV。原始 JSON 保存在
`/tmp/gfx1201-block-fp8-preshuffle-prebuilt-k0.json`。

## 已核对的数据布局

- vLLM checkpoint/运行时权重是逻辑 `[N,K]`、K 连续；scale 是
  `[N/128,K/128]`。
- AITER `shuffle_weight(weight, layout=(16,16))` 保持 `[N,K]`、dtype 与
  `nbytes` 不变，只改变物理字节顺序。对 1-byte FP8，其基本物理块为 16x32，
  排列可写成 `[N/16,K/32,2,16,16]`（K-half、N-lane、K-inner）。逻辑元素
  `(n,k)` 的 packed offset 是
  `(((n//16*(K//32)+k//32)*2+(k%32)//16)*16+n%16)*16+k%16`；后续给
  skinny decode 增加 packed reader 时可直接复用这个映射。
- AITER CK-Tile 的 blockscale 定义仍是 A=1x128、B=128x128，因此这种 16x32
  指令级预打乱不会跨越或合并量化块，保持原模型语义。
- 模型文件中的 weight scale 是 BF16，而动态 activation scale 是 FP32。现有
  AITER vLLM wrapper 会在调用时将两者统一为 FP32；生产候选应在加载时一次性将
  weight scale 转成 FP32，避免每次调用转换。scale 额外空间相对 FP8 权重极小。
- 当前 AITER preshuffle 接口还要求 activation scale 使用特殊物理布局。gfx1201
  的四 wave CK-Tile 路径随后又在 C++ wrapper 中做一次 contiguous 转换。正式接入
  前应让 gfx1201 wrapper 直接接受量化器现有的 row-major scale，并删除这两次
  相互抵消的转换；不能只改 caller 或 wrapper 其中一侧，否则会静默算错。

## 不常驻双份权重的生命周期

vLLM 已有可复用模式：per-token AITER kernel 在
`process_weights_after_loading()` 中 preshuffle，然后用 `replace_parameter()` 替换
原参数。精确 blockscale 路径也可以这样做：

1. checkpoint 先按当前流程加载、normalize/pad；
2. 在加载阶段创建同尺寸 packed tensor；
3. 用 packed tensor 替换 `layer.weight`，释放原 GPU parameter；
4. 运行期只保留 packed 版本。转换时有一次短暂峰值，稳态没有双份权重。

ROCm 默认 `VLLM_ROCM_FP8_PADDING=1`，所以当前 weight 虽然逻辑 shape 仍是
`[N,K]`，leading stride 通常是 `K+256` bytes。AITER `shuffle_weight().view()`
不能直接处理这个带空洞的 stride；加载时必须先 canonicalize，或写一个能直接从
strided source 生成 packed destination 的转换 kernel。benchmark 默认给 Triton
baseline 保留该 padding，并把 `contiguous + shuffle` 都计入一次性加载转换时间。
按五类 TP2 投影的层数统计，这些 256-byte row gaps 合计约 556 MiB/卡；packed
contiguous 权重替换 padded canonical 权重后，稳态显存反而会减少这部分空间。

但是，当前 RDNA4 skinny decode kernel 和 Triton fallback 都只认识 canonical
`[N,K]` 字节布局。若现在替换参数，M=1--8 decode 会读错权重。因此生产切换的
前置条件是：

- AITER preshuffle 覆盖所有需要的 M，或 skinny decode 增加同一 packed layout
  的读取路径；
- 所有 prefill/decode shape 都通过数值和性能门槛；
- 之后才能整体替换参数。不能采用“prefill packed、decode canonical”而又声称
  没有常驻双份权重。

## AITER gfx1201 现状与阻塞

- 普通与 preshuffle blockscale 的 CK-Tile 入口共享实例代码；工作树已有 gfx12
  原生 FP8 WMMA 16x16x16 的候选。这是正确方向。
- preshuffle 的独立 CK 实现是 XDL/MFMA 模板，不适合 gfx1201；本轮只应调
  `libtype=cktile`。
- public dispatcher 在没有 gfx1201 tuned CSV 行时会回退 CK，而不是 CK-Tile，
  所以 benchmark 必须拒绝未调优 fallback。
- vLLM 的通用 `is_aiter_found_and_supported()` 目前仍只允许 MI3xx，因此现有
  `AiterFp8BlockScaledMMKernel` 在 gfx1201 不会被自动选中。正式接入应增加仅针对
  exact blockscale-preshuffle 的 gfx1201 capability/custom op，不能把所有 AITER
  linear 算子全局标记为 gfx1201 可用。
- `gemm_a8w8_blockscale_cktile.cu` 的空 `kernelName` 默认仍硬编码 gfx9 的
  K_Warp_Tile=64 符号，而 gfx12 codegen 默认现在生成 K_Warp_Tile=16。重编前必须
  让默认符号按架构一致，或保证 gfx1201 总有显式 kernelName。
- 当前 gfx12 搜索空间只有四种 tile，主要用于 bring-up。若首轮正确但低于
  220 TFLOP/s，应继续加入 128x256、256x128/256、K-tile 128/256、4/8 waves、
  BPC 1--4 和单/双 LDS buffer，并用生成的汇编核对 WMMA、VGPR、LDS 与 occupancy。

## 隔离调优与复测

先仅生成/调优 CK-Tile preshuffle，不改 vLLM 调度：

```bash
cd /opt/apps/vllm-rocm/aiter
export AITER_GFX12_CKTILE_EXTENDED_TUNING=1
AITER_REBUILD=1 python3 \
  csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py \
  --preshuffle --libtype cktile --mp 1 --warmup 10 --iters 101 \
  -i ../vllm/benchmarks/kernels/gfx1201_block_fp8_aiter_preshuffle_shapes.csv.in \
  -o /tmp/gfx1201_block_fp8_aiter_preshuffle_tuned.csv
```

把候选 CSV 编进 AITER 后，用独立 benchmark 与生产 Triton 做交替五轮比较：

```bash
cd /opt/apps/vllm-rocm/vllm
python3 benchmarks/kernels/benchmark_gfx1201_block_fp8_aiter_preshuffle.py \
  --aiter-config /tmp/gfx1201_block_fp8_aiter_preshuffle_tuned.csv \
  --candidate-mode tune \
  --output /tmp/gfx1201-block-fp8-preshuffle.json
```

benchmark 分开报告：一次性 weight pack 时间、预先准备 AQ layout 的 GEMM、当前
接口包含 AQ layout 转换的耗时、sample correctness、TFLOP/s 与相对生产 Triton
speedup。这里的“prepared upper bound”只排除了外部 AQ layout 转换，当前 C++
wrapper 内的一次 copy 仍然存在；它不是纯 GEMM kernel 的理论上限。生产验收以
`current-e2e` 为准。weight pack 不计入每次推理时间。`tune` 模式按 CSV 的
kernelId 调隔离 tune op，可绕开尚未修复的空 kernelName fallback；修复默认符号并
把候选编入生产 AITER 后，再用 `--candidate-mode dispatch` 验证 public operator。

首次生成扩展 tune 模块必须使用 `AITER_REBUILD=1`，避免旧 `.so` 的 kernelId 表与
当前候选表错位。将非 kernel-0 的 tuned CSV 编入 public dispatch 时，也必须同时
设置以下环境变量：

```bash
export AITER_GFX12_CKTILE_EXTENDED_TUNING=1
export AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/path/to/tuned.csv
AITER_REBUILD=1 python3 <dispatch-build-or-smoke-command>
```

调优输入同时包含 M=1/4/8。默认 benchmark sweep 仍聚焦 prefill；packed-only
稳态方案在接入前还必须显式运行 `--m 1 4 8`，或先完成 skinny decode packed
reader。否则 canonical decode fallback 会读错 preshuffled 权重。
summary 会分别按每个 M、再按 Qwen 投影调用次数加权；跨 M 的总数只是等权诊断，
最终决策仍应换成端到端 trace 的真实 M 分布。

进入下一阶段的门槛：每个核心 shape 数值通过、重复提升至少 3%、无 shape 稳定
回退超过 3%，并且按 Qwen 投影次数加权至少 220 TFLOP/s。达到 220 后再扩展搜索
冲击 230；若首轮仍低于约 180 TFLOP/s，应停止生产接入，优先继续优化 Triton，
因为现有 AITER pipeline 与目标差距过大。
