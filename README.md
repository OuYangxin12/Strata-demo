# Strata-Edu（PyTorch + Triton 教学级推理引擎）

这是一个模仿 **Strata** 架构思想的教学级大模型推理引擎，使用 **PyTorch + Triton** 实现，目标平台为 **AMD Ryzen 9 9950X + NVIDIA RTX 4090D（24 GB VRAM, `sm_89`）+ 64 GB DDR5 + NVMe SSD + Windows 11**（同时完全支持在无 GPU 的 Linux/Windows CPU 环境直接运行与单测验证）。

设计原则：**忠实还原 Strata 的五大核心机制，代码结构清晰、注释详尽、易于单步学习与数值对齐，不追求底层 C++/CUDA 的极限吞吐。**

---

## 核心特性（与原版 Strata 一一对应）

1. **混合注意力 + 高稀疏 MoE 模型（仿 Qwen3.8-Flash-Next）**
   - 3:1 的 **GDN（Gated DeltaNet 线性循环 + 因果深度卷积）** 与 **QSA（GQA + RoPE + INT8 KV Cache）** 混合层
   - 每层包含常驻 GPU 的 **共享专家** + Top-K **路由专家**（带 Zipfian 热点路由偏置，可真实观察热点分布）
   - 可选 **PLE（3-gram 查表残差注入）** 模块，状态随 `SessionState` 推进与回滚
2. **Group-32 INT4 组量化与定长 `ExpertBlob`**
   - 将每个专家的 `(W_gate, W_up, W_down)` 与 FP16 scales 打包成 256 字节对齐的扁平字节块，NVMe / Pinned RAM / GPU VRAM / PCIe Staging 共享同一二进制布局
3. **三级专家存储与 Tier 0 `ExpertCache`**
   - **Tier 2 NVMe**：`STRK` 二进制 Pack + `mmap` 按需读取
   - **Tier 1 Host Pinned RAM**：锁页内存补集 / LRU 缓存
   - **Tier 0 GPU VRAM `ExpertCache`**：固定槽位池 + `(layer, expert) -> slot` 驻留表、`STRP` 频率 Profile 预热、在线指数衰减热度追踪与独立 CUDA Stream 异步换入（Event Fence 安全翻表）、**Prefill 尾部借还槽（`lend_slots` / `return_slots`）**
4. **VRAM Hit + PCIe DMA + 9950X CPU 池三路协同与在线自校准**
   - 忠实复刻 `CpuMoeActivationPlan` 与 `CpuMoeMissPool`：100% 驻留时 CPU 池零开销休眠；发生 VRAM 溢出时按 `pcie_frac` 在 GPU PCIe Staging 与 CPU 多线程池之间并发分流并在线自校准
5. **统一验证窗口与零权重 Suffix 投机解码**
   - 普通解码（`W=1`）与投机解码（`W≥2`）共用同一个 `Verifier` 前向；被拒草稿行精确回滚 KV / GDN / PLE 状态，保证贪心解码下与普通解码 **100% 逐 token 一致**
   - 支持多轮对话前缀复用（`SessionState` Checkpoint 快照）
6. **5 个教学级 Triton GPU 内核（适配 Windows 11 `triton-windows` + 4090D）**
   - `rmsnorm_triton`、`q4_linear_triton`、`moe_cached_expert_triton`（直读 VRAM 槽位池融合 Gate/Up SwiGLU）、`int8_kv_attention_triton`（Online Softmax INT8 KV 解码注意力）、`gdn_recurrent_step_triton`（DeltaNet 单步循环更新）
7. **两套真实模型加载器（共用同一套 Strata 三级存储与 Triton 推理引擎）**
   - **版本 1：HuggingFace 开源小 MoE（`.safetensors`）**：支持 `Qwen3-MoE`（如 Qwen3-30B-A3B）、`Qwen2-MoE`（如 Qwen1.5-MoE-A2.7B）、`OLMoE`（如 OLMoE-1B-7B），内置零依赖 mmap Safetensors 分片读取器 + 逐层流式量化打包 `STRK` + `AutoTokenizer`/`tokenizers` 适配器
   - **版本 2：Qwen3.8-Flash-Next GGUF（单分片 / 多分片 `.gguf`）**：内置零依赖 GGUF v3 读取器与反量化器（支持 `F32/F16/BF16/Q4_0/Q8_0/Q2_K..Q6_K/Q2_0`，并可自动桥接相邻 `Strata/terminal/tools/strata_quants.py` 解码 `IQ2_XS/IQ3_XXS/IQ4_XS`），精确还原 **4 路 Hyper-Connection 门控残差（`gr_read`/`gr_write`）+ 精确 GDN（`conv->silu->split` + `softplus*ssm_a` + `ssm_norm*sigmoid(z)`）+ 门控部分 RoPE QSA + 门控共享专家 + GGUF 内嵌词表 Tokenizer**

详细架构图与模块对照请阅读：[docs/DESIGN.md](docs/DESIGN.md)。

---

## 快速上手

### 1. Windows 11 + RTX 4090D + Ryzen 9 9950X（目标实机）

```powershell
# 一键创建 .venv、安装 PyTorch CUDA + triton-windows 并运行单测与 Triton 数值对齐校验
.\setup_win11_4090d.ps1

# 运行完整 6 阶段教学演示（三级存储 -> Profile 预热 -> 借槽 Prefill -> 在线换入 -> 投机解码 -> 前缀复用）
.\.venv\Scripts\python.exe examples\demo_walkthrough.py --device cuda --backend triton

# 离线自检两种真实模型加载器（生成极小真实 HF safetensors + Qwen3.8 GGUF 并分别加载推理）
.\.venv\Scripts\python.exe examples\run_model.py --self-demo --device cuda --backend triton

# 加载真实 HuggingFace 小 MoE（如 OLMoE-1B-7B / Qwen1.5-MoE-A2.7B / Qwen3-30B-A3B）
.\.venv\Scripts\python.exe examples\run_model.py `
  --hf-moe D:\models\OLMoE-1B-7B `
  --vram-slots 512 --device cuda --backend triton `
  --prompt "Explain hierarchical MoE caching:" --max-new 64

# 加载真实 Qwen3.8-Flash-Next GGUF（自动发现多分片；若为 IQ2_XS 请先将 Strata 仓置于同级目录或设 STRATA_TOOLS_DIR）
.\.venv\Scripts\python.exe examples\run_model.py `
  --qwen38-gguf D:\models\Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf `
  --native-experts --vram-cache-mib 4608 --ram-capacity 2048 --ram-reserve-mib 4096 --max-seq-len 128 `
  --device cuda --backend triton --prompt "Hello" --no-spec --max-new 2
```

`--native-experts`（Python 接口 `StrataEngine.from_qwen38_gguf(..., native_experts=True)`）要求 CUDA、Triton 和同级 Strata 的量化表。支持每层 Gate/Up 同为 IQ2_S、IQ2_XXS 或 IQ1_M，Down 为 Q2_0。专家按需从原始分片读入有界锁页内存缓存。显存未命中的专家全部上传 GPU 计算，跳过 Q4 转换。该选项不能与 `--pack-cache` 或 `--lazy-experts` 混用。详见[性能验证](docs/PROFILING.md)。

`--lazy-experts` 适合短提示加载自检。它按需将 GGUF 专家转换成 Q4，跳过整包 STRK 构建，缓存未命中时推理较慢。省略两种专家模式选项会恢复全量转换，大模型请显式限制显存和内存槽位。

原生专家在显存预算模式下默认按层分配缓存、按近期热度替换专家（未指定预热文件且槽数足够时）。确定性单 token 解码在路由唯一且一批装得下时合并命中与未命中专家，在计算流上执行。用 `--static-cache` 和 `--split-decode` 分别关闭这两项优化。详见[分层缓存与单 token 调度](docs/PROFILING.md#分层缓存与单-token-调度)。

分层缓存默认启用 CPU 与 GPU 协同管理。即将常驻显存的专家不再保留主存副本。原生分组路径还会在一批至少有 8 个未命中专家时，异步读取其中已确定需要的 GGUF 权重。可用 `--independent-cache` 和 `--no-prefetch` 分别关闭这两项优化。详见[主存与显存协同及异步预取](docs/PROFILING.md#主存与显存协同及异步预取)。

原生 CUDA 多行分组路径默认在独立流上传专家，交替使用两块各 16 槽的显存缓冲区。本机 IQ2_XS 模型额外占用约 23 MiB，计入专家缓存预算之外。可用 `--sync-dma` 或 Python 参数 `async_dma=False` 切回单缓冲同步调度。详见[流水线实测](docs/PROFILING.md#独立-dma-流与双缓冲)。

原生专家默认使用分组 Triton 投影与 GPU 加权合并，确定性模式按路由排名累加。CPU 每层接收一次路由 ID 以调度缓存，原生分组路径不再逐个回读专家分数。连续生成的对照命令和数据见[分组测试](docs/PROFILING.md#连续生成与分组-triton-对照)。

显存缓存按实际路由填充，显存紧张时可调小 `--vram-cache-mib`。普通内存缓冲在热缓存淘汰后按需使用，`--ram-reserve-mib 0` 可关闭。两项预算都只限制对应的缓存。

旧版从 Q2_0 权重生成的 STRK 包使用了错误的零点。若使用过旧版全量转换，请通过 `--pack-cache` 指定新的文件名重新生成，或使用 `--lazy-experts` 跳过旧缓存。含 PLE 的模型推理时会按需读取原始 GGUF 分片，请保留所有分片。

### 2. Linux / 纯 CPU 环境开发与验证

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python pytest numpy
uv pip install --python .venv/bin/python -e .

# 运行全量单元测试（含 HF Small-MoE 与 Qwen3.8 GGUF 数值对齐测试）
.venv/bin/pytest

# 运行教学全流程演示 & 双加载器离线自检
.venv/bin/python examples/demo_walkthrough.py
.venv/bin/python examples/run_model.py --self-demo
```

### 3. 启动服务接口（支持合成模型 / HF 小 MoE / Qwen3.8 GGUF）

```bash
# 方式 A：OpenAI 兼容 HTTP API (/health, /v1/telemetry, /v1/chat/completions)
.venv/bin/python -m strata_edu.serve.http_server --preset teaching --port 8080
# 或加载真实权重：
# .venv/bin/python -m strata_edu.serve.http_server --hf-moe /path/to/OLMoE-1B-7B --port 8080
# .venv/bin/python -m strata_edu.serve.http_server --qwen38-gguf /path/to/qwen38-00001-of-00002.gguf --port 8080

# 方式 B：Strata 经典行协议 (READY / GEN / T / DONE / STOP / STATS / QUIT)
.venv/bin/python -m strata_edu.serve.protocol --preset teaching
```

---

## 目录结构

```text
Strata-demo/
├── docs/DESIGN.md                 # 详细架构设计、Mermaid 图、Strata 对照表与阅读指南
├── setup_win11_4090d.ps1          # Windows 11 + 4090D + 9950X 一键安装与验证脚本
├── strata_edu/
│   ├── quant/q4.py                # Group-32 INT4 量化与 256B 对齐 ExpertBlob 打包
│   ├── kernels/                   # torch_ops.py (参考实现) + triton_ops.py (5 个 Triton 内核) + ops.py
│   ├── model/                     # config.py + ple.py + layers.py (GDN/QSA/SharedExpert/Router)
│   ├── storage/expert_store.py    # STRK 二进制 Pack + Tier 2 mmap + Tier 1 Pinned RAM
│   ├── cache/                     # profile.py (STRP) + expert_cache.py (Tier 0 VRAM 槽位/异步换入/借槽)
│   ├── spec/suffix_drafter.py     # 零权重 Suffix N-gram 草稿器
│   ├── runtime/                   # cpu_moe_pool.py + moe_drive.py + session.py + decode_window.py + verifier.py + engine.py
│   └── serve/                     # tokenizer.py + protocol.py + http_server.py
├── examples/
│   ├── demo_walkthrough.py        # 6 阶段教学全流程演示
│   └── bench_win11_4090d.py       # 4090D Triton 数值对齐与冒烟脚本
└── tests/                         # 7 组完整单测与端到端测试
```
