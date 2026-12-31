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

详细架构图与模块对照请阅读：[docs/DESIGN.md](docs/DESIGN.md)。

---

## 快速上手

### 1. Windows 11 + RTX 4090D + Ryzen 9 9950X（目标实机）

```powershell
# 一键创建 .venv、安装 PyTorch CUDA + triton-windows 并运行单测与 Triton 数值对齐校验
.\setup_win11_4090d.ps1

# 运行完整 6 阶段教学演示（三级存储 -> Profile 预热 -> 借槽 Prefill -> 在线换入 -> 投机解码 -> 前缀复用）
.\.venv\Scripts\python.exe examples\demo_walkthrough.py --device cuda --backend triton

# 单独运行 5 个 Triton 内核 vs PyTorch 基准校验
.\.venv\Scripts\python.exe examples\bench_win11_4090d.py
```

### 2. Linux / 纯 CPU 环境开发与验证

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python pytest numpy
uv pip install --python .venv/bin/python -e .

# 运行全量单元测试
.venv/bin/pytest

# 运行教学全流程演示
.venv/bin/python examples/demo_walkthrough.py
```

### 3. 启动服务接口

```bash
# 方式 A：OpenAI 兼容 HTTP API (/health, /v1/telemetry, /v1/chat/completions)
.venv/bin/python -m strata_edu.serve.http_server --preset teaching --port 8080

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
