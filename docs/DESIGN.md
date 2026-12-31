# Strata-Edu 教学级推理引擎架构设计文档

> **目标平台**：AMD Ryzen 9 9950X（16 核 AVX-512）+ NVIDIA RTX 4090D（Ada Lovelace `sm_89`, 24 GB VRAM）+ 64 GB DDR5 + NVMe SSD + Windows 11  
> **技术栈**：PyTorch + Triton（Windows 11 下使用 `triton-windows`；无 GPU 环境自动回落到等价 PyTorch 参考实现）  
> **设计定位**：教学级别，忠实还原 **Strata** 引擎的核心架构思想与关键机制，代码可读、可单步调试、可做数值对齐验证，不追求极限底层 C++/CUDA 吞吐。

---

## 1. 为什么会有 Strata？

在消费级工作站（如 **24 GB 显存的 RTX 4090D + 64 GB DDR5 + Ryzen 9 9950X**）上运行百亿级高稀疏 **MoE（Mixture-of-Experts）+ 混合注意力**模型（例如 Qwen3.8-Flash-Next）时，会遇到三个经典瓶颈：

1. **显存装不下全量专家**：100B+ 模型即使 2~4 bit 量化后仍有 40~70 GB，远超 24 GB VRAM，但每个 token 实际只激活少量专家（如 Top-K = 4~10 / 64~512）。
2. **朴素整层 Offload 导致严重串行停顿**：如果把整个 Transformer 层搬到 CPU，或者逐个同步拷贝专家，残差链路的严格串行依赖会让 PCIe 与 CPU 内存带宽完全暴露在关键路径上。
3. **Decode 阶段严重受限于访存带宽（Memory-Bound）**：每生成 1 个 token 都要搬运几十~几百 MB 的专家权重；如果不做热点驻留、混合执行与投机验证，单 token 延迟会居高不下。

**Strata 的核心解法**可以浓缩为五大支柱，本项目 `Strata-Edu` 将这五大支柱全部以清晰、模块化的 PyTorch + Triton 代码实现出来：

1. **三级专家存储层次（VRAM → Host Pinned RAM → NVMe Pack）**
2. **频率 Profile 预热 + 在线热度追踪 + 异步换入 + Prefill 借还槽的 `ExpertCache`**
3. **VRAM Hit（GPU Triton）+ VRAM Miss（PCIe DMA 暂存 GPU / 9950X CPU 线程池）三路混合执行与在线自校准**
4. **混合序列建模（GDN 线性循环 + QSA INT8 KV Cache + PLE N-gram 查表）与多轮前缀复用**
5. **统一验证窗口（Unified Verify Window）与零权重 Suffix N-gram 投机解码**

---

## 2. 总体架构图

```mermaid
flowchart TB
    Client["Client / OpenAI HTTP API / 行协议(READY·GEN·T·DONE·STOP)"]
    Engine["StrataEngine (Chunked Prefill + Decode Loop + Telemetry)"]

    subgraph Spec["投机解码与统一验证窗口"]
        Drafter["SuffixDrafter (零权重 N-gram 历史后缀提议)"]
        Window["DecodeWindow (stage_prefix / prefix_rows / plan_commit)"]
        Verifier["Verifier (W=1 普通解码 与 W>=2 投机验证共用前向)"]
    end

    subgraph Model["Hybrid MoE 模型 (仿 Qwen3.8-Flash-Next)"]
        PLE["PLE N-gram 查表残差注入"]
        GDN["GDN 层 (3/4): 因果深度卷积 + 门控 DeltaNet O(1) 循环状态"]
        QSA["QSA 层 (1/4): GQA + RoPE + INT8 KV Cache"]
        MoE["Sparse MoE 层: 共享专家(常驻 GPU) + Top-K 路由专家"]
    end

    subgraph Drive["MoE Drive 混合调度器 + CpuMoeMissPool 在线自校准"]
        Router["Top-K Router -> Hit / Miss 拆分"]
        GpuHit["GPU VRAM Hit 路径: Triton Slot-Indexed Q4 SwiGLU"]
        PcieMiss["PCIe DMA Miss 路径 (pcie_frac): Pinned RAM -> Staging -> GPU Triton"]
        CpuMiss["CPU Pool Miss 路径 (1 - pcie_frac): 9950X 多线程并发计算"]
        Merge["GPU 端加权归并 + 共享专家融合"]
    end

    subgraph Tiers["三级专家存储层次 (统一 Q4_0 定长 ExpertBlob)"]
        T0["Tier 0: GPU VRAM ExpertCache (槽位池 + slot_of 驻留表 + 异步换入 + Prefill 借槽)"]
        T1["Tier 1: Host Pinned RAM (pin_memory 锁页补集，零拷贝支持 DMA 与 CPU 直算)"]
        T2["Tier 2: NVMe Disk Store (STRK 二进制 Pack + mmap/随机读)"]
    end

    Client --> Engine
    Engine --> Drafter --> Window --> Verifier
    Verifier --> PLE --> GDN --> QSA --> MoE
    MoE --> Router
    Router -->|slot >= 0| GpuHit
    Router -->|miss & PCIe分片| PcieMiss
    Router -->|miss & CPU分片| CpuMiss
    GpuHit --> Merge
    PcieMiss --> Merge
    CpuMiss --> Merge
    T2 -->|按需加载 / 预热| T1
    T1 -->|STRP Profile 预填充 & adapt_tick 异步换入| T0
    T0 -.-> GpuHit
    T1 -.-> PcieMiss
    T1 -.-> CpuMiss
```

---

## 3. 原版 Strata 与 Strata-Edu 模块对照表

| 原版 Strata 模块 | Strata-Edu 模块 | 还原的核心机制 |
|---|---|---|
| `quant/` (`IQ2_XS`/`Q4_0`) | `strata_edu/quant/q4.py` | Group-32 INT4 对称组量化、定长字节块 `ExpertBlob`（打包 `W_gate`, `W_up`, `W_down` 与 scales） |
| `core/layer.cpp` | `strata_edu/model/config.py`, `layers.py`, `ple.py` | 3:1 的 GDN（因果卷积 + DeltaNet 循环）与 QSA（GQA + RoPE + INT8 KV）混合层、PLE N-gram 残差注入 |
| `core/expert_source.cpp` | `strata_edu/storage/expert_store.py` | `STRK` 二进制打包格式、Tier 2 Disk mmap/随机读、Tier 1 Pinned Host RAM |
| `core/expert_cache.cpp` + `make_profile.py` | `strata_edu/cache/profile.py`, `expert_cache.py` | `STRP` 频率 Profile 读写、VRAM 槽位池、`slot_of[L, E]` 驻留表、指数衰减热度、`adapt_tick` 异步流换入（Event Fence）、Prefill 尾部借还槽（`lend_slots`/`return_slots`） |
| `core/cpu_moe_pool.cpp` + `Drive` | `strata_edu/runtime/cpu_moe_pool.py`, `moe_drive.py` | 忠实复刻 `plan_cpu_moe_activation` 与 `CpuMoeMissPool` 在线自校准、Hit/Miss 分流、GPU Triton + PCIe Staging + CPU 线程池三路并行 |
| `core/session.cpp` + `conversation_*.cpp` | `strata_edu/runtime/session.py` | INT8 KV Cache、GDN 循环/卷积状态、PLE 历史、多轮前缀匹配复用（`match_prefix`）、Snapshot 检查点保存与恢复 |
| `spec/suffix_drafter.cpp` + `decode_window.hpp` + `verify.cpp` | `strata_edu/spec/suffix_drafter.py`, `runtime/decode_window.py`, `verifier.py` | 零权重 Suffix N-gram 草稿器、统一验证窗口（普通解码 W=1 与投机解码 W≥2 共用 `Verifier`）、精确前缀接受与状态回滚提交 |
| `prefill/prefill.cpp` + `program/generate.cpp` | `strata_edu/runtime/engine.py` | Chunked Prefill（借槽→分块前向→还槽）→ Decode Loop（选草稿→验证→提交→异步换入→输出）→ Telemetry 统计 |
| `serve_qwen38.py` + `READY/GEN/T/DONE/STOP` | `strata_edu/serve/protocol.py`, `http_server.py` | 行协议服务端（支持异步 `STOP` 取消）+ 零外部依赖 OpenAI 兼容 HTTP API |

---

## 4. 关键机制详解

### 4.1 统一量化块 `ExpertBlob`（Group-32 Q4_0）
每个路由专家包含三个矩阵：`W_gate`、 `W_up`（形状 `[inter_dim, hidden_dim]`）与 `W_down`（形状 `[hidden_dim, inter_dim]`）。
- 按每 32 个元素一组做对称 INT4 量化（量化范围 `[-7, 7]`，偏移 +8 存入 `[0, 15]`，每两值打包成 1 个 `uint8` 字节），每组配 1 个 `float16` scale。
- 三个矩阵的 packed 字节与 scale 拼接为一个**定长扁平字节块**（`blob_bytes` 对齐到 256 字节，与 Strata 的 `slot_stride` 对齐习惯一致）。
- 因此：**NVMe `STRK` 文件、Host Pinned RAM 缓冲区、GPU VRAM `ExpertCache` 槽位、PCIe DMA Staging 缓冲区**全部共享完全相同的二进制布局，实现零格式转换拷贝！

### 4.2 Tier 0 `ExpertCache` 的四个核心能力
1. **Profile 预热（`STRP`）**：相比 Compulsory-Miss（只留最先碰到的专家），按语料路由频率排名预填充 VRAM 槽位能显著提升稳态命中率。
2. **Prefill 尾部借槽（`lend_slots` / `return_slots`）**：长 Prompt Prefill 需要额外显存做临时 staging/激活缓冲。Strata 不单独静态预留，而是暂时向 `ExpertCache` 尾部借走 `n` 个槽位（同步将对应尾部专家标记为临时未驻留），Prefill 结束后归还槽位并在需要时恢复驻留。
3. **在线热度追踪与异步换入（`adapt_tick`）**：
   - 每次路由命中/未命中都更新指数衰减热度 `heat[L, E] = decay * heat[L, E] + 1.0`。
   - 当某个 Host 专家的热度显著高于当前最冷的 VRAM 驻留专家（带迟滞阈值 `hysteresis` 防止抖动），`adapt_tick` 在**独立 CUDA Copy Stream** 上发起异步 H2D 拷贝，并记录 `torch.cuda.Event`。
   - **安全翻表约束**：严格等到该 CUDA Event `query() == True`（拷贝彻底落盘 VRAM）后，才更新 `slot_of` 驻留表，避免 GPU 计算流读到半写数据。
4. **学习结果回写（`save_learned_profile`）**：复刻 Strata 的 `--expert-profile-save`，将本轮运行学到的驻留+热度排名原子写回 `STRP` 文件供下次启动复用。

### 4.3 Hit / Miss 三路协同执行与在线自校准
每层 MoE 收到窗口激活 `X`（形状 `[W, hidden_dim]`）与 Top-K 路由 `(expert_ids, weights)` 后：
1. **共享专家**：常驻 GPU，直接执行。
2. **Hit / Miss 分流**：查询 `ExpertCache.slot_of(layer, eid)`：
   - `slot >= 0` → **VRAM Hit 列表**：在 GPU 上调用 `moe_cached_expert_triton` 直接按 `slot` 下标从 VRAM Arena 取量化权重并融合反量化 + SwiGLU。
   - `slot == -1` → **VRAM Miss 列表**：按 `CpuMoeMissPool.current_pcie_frac()` 切分：
     - 前 `n_pcie` 个唯一缺失专家：从 Host Pinned RAM 异步拷贝到 GPU Staging Buffer，再在 GPU 上运行 Triton kernel。
     - 剩余 `n_cpu` 个唯一缺失专家：派发到 `CpuMoePool`（针对 Ryzen 9 9950X 16 核多线程并行计算）与 GPU 并发执行，算完将小尺寸结果 `[hidden_dim]` 传回 GPU 累加。
3. **在线自校准（`CpuMoeMissPool`）**：
   - 当 `pool_frac >= 0.99`（全量驻留），CPU 池完全**休眠（dormant）**，零线程唤醒、零延迟开销。
   - 当存在溢出（`pool_frac < 0.99`），每个 decode 窗口观测 CPU 耗时与 PCIe 链路吞吐，动态调节 `pcie_frac` 在 `[share_floor, share_ceiling]` 间平衡，若高速 PCIe DMA 明显胜过 CPU 且 miss 数量不超过 staging 容量，则自动切向纯 DMA（`pcie_frac = 1.0`）。

### 4.4 统一验证窗口与状态提交语义
忠实遵循 Strata `docs/LITE.md` 与 `decode_window.hpp` 的核心不变量：
- 区分**已提交输入位置 `pos`** 与 **尚未提交的锚点 token `anchor`**。
- Prefill 处理 `[0, len(prompt)-1)`，留出最后一个 prompt token 作为首轮 decode 的 `anchor`。
- 每轮 decode 组装窗口 `[anchor, d_1, ..., d_{W-1}]`（普通解码即 `W=1`，投机解码由 `SuffixDrafter` 提议草稿）：
  1. `Verifier.verify_window(...)` 一次性前向计算所有 `W` 行，得到每行预测 `preds[0..W-1]`，同时把候选行的增量 KV / GDN 状态暂存在**可回滚的草稿状态**中。
  2. `prefix_rows(inputs, preds)` 检验连续匹配前缀长度 `keep`（至少为 1，即 anchor 行必被提交）。
  3. `commit_window(keep)` 只将前 `keep` 行的 KV 与 GDN 状态正式提交到 `SessionState`，丢弃被拒绝草稿行的状态污染！
  4. 输出 `preds[0..keep-1]`，并将 `anchor = preds[keep-1]`、`pos += keep` 推进到下一轮。
- 由此保证：**在贪心解码（`temperature = 0`）下，开启投机解码与关闭投机解码的输出 token 序列 100% 逐 token 完全一致！**

---

## 5. Triton 内核设计（适配 RTX 4090D `sm_89` + Windows 11）

`strata_edu/kernels/triton_ops.py` 实现了 5 个教学级核心 Triton GPU 内核，均提供清晰的 block 切分注释与 PyTorch 数值对齐基准：

| Triton 内核 | 功能 | 教学要点 |
|---|---|---|
| `rmsnorm_triton` | 融合 RMSNorm | 单 block 处理一行 hidden state，片上归约方差避免多余全局访存 |
| `q4_linear_triton` | Group-32 INT4 实时反量化线性层 | 按 `(row_block, k_group)` 解包 nibble（低 4 bit / 高 4 bit）并乘以 FP16 scale，在寄存器内直接与输入做点积累加 |
| `moe_cached_expert_triton` | Slot-Indexed VRAM `ExpertCache` 融合 SwiGLU | 接收 `slot_arena` 字节池与 `slot_id`，直接按偏移定位 `W_gate / W_up / W_down`，在单内核调用链内完成反量化 SwiGLU，体现 Strata 零拷贝驻留表设计 |
| `int8_kv_attention_triton` | INT8 KV Cache 解码注意力 | 按 head 分块遍历历史 token，片上读取 INT8 K/V 与 per-token-head scale 反量化，使用 Online Softmax 计算注意力输出 |
| `gdn_recurrent_step_triton` | Gated DeltaNet 单步循环状态更新 | 按 `(head, d_v_block)` 加载状态矩阵 `S[h, d_k, d_v]`，就地执行衰减、预测误差修正与查询投影 `o = S^T q` |

> **Windows 11 + RTX 4090D 说明**：官方 `triton` 仅发布 Linux wheel，Windows 11 请安装社区维护的 **`triton-windows`**（已在 `setup_win11_4090d.ps1` 中自动配置）。在无 GPU 或未安装 Triton 的环境（例如纯 CPU Linux 开发机）中，`strata_edu.kernels.ops` 自动切换到数学等价的 `torch_ops.py`，并支持通过 `--backend torch` 在 4090D 上做 Triton vs PyTorch 逐算子误差校验。

---

## 6. 两套真实模型加载器设计（HF Small-MoE & Qwen3.8-Flash-Next GGUF）

为了让教学引擎不仅能跑合成权重，也能加载真实开源小 MoE 与 Qwen3.8-Flash-Next GGUF，`strata_edu/loaders/` 提供了两套原生流式加载器，两者在加载完成后**共享同一套 `ExpertStore` + `ExpertCache` + `MoEDrive` + Triton 内核 + `Verifier`**：

| 维度 | 版本 1：HF Small-MoE (`hf_moe.py`) | 版本 2：Qwen3.8-Flash-Next GGUF (`qwen38_gguf.py`) |
|---|---|---|
| 支持模型 | `Qwen3-MoE`（Qwen3-30B-A3B）、`Qwen2-MoE`（Qwen1.5-MoE-A2.7B）、`OLMoE`（OLMoE-1B-7B） | `Qwen3.8-Flash-Next`（`qwen4exp` 单分片/多分片 GGUF v3） |
| 文件解析 | 零依赖 mmap `ShardedSafetensorsReader`（支持单文件与 `index.json` 多分片） | 零依赖 mmap `ShardedGGUFReader`（自动发现 `*-00001-of-0000N.gguf`） |
| 残差与层结构 | 全层标准 GQA（NEOX 半分 RoPE、可选 Q/K RMSNorm、可选 QKV bias）+ 标准 Pre-Norm 残差 | 4 路 Hyper-Connection 门控残差（`gr_read`/`gr_write`）+ 3:1 精确 GDN（`conv->silu->split`、`softplus*ssm_a`、`ssm_norm*sigmoid(z)`）+ 门控部分 RoPE QSA |
| 路由专家流式打包 | 逐层读取 `mlp.experts.{e}.{gate,up,down}_proj` → 量化为 Q4_0 `STRK` 缓存文件 | 按 3D 切片 `read_3d_slice_f32` 逐专家读取 `blk.L.ffn_*_exps.weight` → 重打包为 Q4_0 `STRK`（避免爆内存） |
| 量化格式支持 | `F32 / F16 / BF16` | 内置 `F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q8_0/Q2_K..Q6_K/Q2_0`，遇到 `IQ2_XS/IQ3_XXS/IQ4_XS` 自动桥接 `STRATA_TOOLS_DIR` 或同级 `../Strata/terminal/tools/strata_quants.py` |
| Tokenizer | `HFTokenizerAdapter`（优先 `transformers.AutoTokenizer`，次选 `tokenizers`） | 零依赖 `GGUFVocabTokenizer`（直接解析 GGUF 内嵌 `tokenizer.ggml.tokens` 与 BPE `merges`） |

---

## 7. 推荐学习阅读路径

1. **先看模型与量化**：`strata_edu/model/config.py` → `strata_edu/quant/q4.py` → `strata_edu/model/layers.py`
2. **再看三级存储与显存缓存**：`strata_edu/storage/expert_store.py` → `strata_edu/cache/profile.py` → `strata_edu/cache/expert_cache.py`
3. **再看混合执行与 Triton 内核**：`strata_edu/runtime/cpu_moe_pool.py` → `strata_edu/runtime/moe_drive.py` → `strata_edu/kernels/triton_ops.py`
4. **最后看会话、投机验证与服务循环**：`strata_edu/runtime/session.py` → `strata_edu/runtime/decode_window.py` → `strata_edu/runtime/verifier.py` → `strata_edu/runtime/engine.py`
5. **运行教学全流程脚本**：`python examples/demo_walkthrough.py`
