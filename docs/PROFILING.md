# Qwen3.8 专家路径性能分析

在项目根目录用 PowerShell 运行。替换首片路径即可，输出文件会被覆盖。原始权重保持只读。

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/profile_experts.py $model --controls 3 --output .venv/profile.json
```

脚本要求 CUDA 和 Triton。默认输入 `Hello`，生成 3 个 token。可以通过 `--prompt`、`--tokens`、`--ram-capacity`、`--vram-slots` 改变负载。输入和输出合计限制为 128 个 token。真实模型的每个 Q4 缓存槽位约 2.64 MiB，2048 个主机槽位最多占用约 5.27 GiB 锁页内存。分析脚本会临时包装进程内函数，单独启动它，避免与服务请求共用进程。

## 实验口径

- 模型仅加载一次，采用按需转换、贪心解码。每轮清空会话，保留专家缓存，关闭前缀复用、检查点、投机解码和动态换槽。所有策略都在 GPU 上执行常驻部分。
- 前四轮打开探针。first 是模型加载和预热槽位后的首次请求，不清空操作系统文件缓存。repeat 重复同一输入。gpu_misses 和 cpu_misses 分别把显存未命中的专家全交给 GPU 或 CPU。
- 后续 control、gpu_control、cpu_control 关闭探针，分别使用默认混合分流、未命中全交 GPU、未命中全交 CPU。每轮轮换顺序。用这些轮次比较吞吐，检查 same_tokens 和 disk_reads。切换后端会引入舍入差异，即使输出相同也可能选择不同专家。
- wall_ms 在请求前后同步 CUDA，排除加载耗时。host_ms 是主线程各区间的互斥耗时，含等待。cpu_join 只计等待 Future 返回的时间，后台 CPU 计算可能被其他工作覆盖。dispatch_merge 包含路由索引回传、分组、结果合并及其同步。other 是其余请求时间。
- cuda_ms 是同一 CUDA 流上成对 Event 间的时间，可能含提交间隙。它与主机工作重叠，不能叠加到 wall_ms。h2d 仅覆盖专家暂存区上传。peak_cuda_mib 是 PyTorch 峰值已分配显存。
- mapped_slice 是映射切片取数与校验，不能推断物理 SSD 读速。disk_reads 和 disk_bytes_read 是专家缓存缺失次数与逻辑字节数。dequant_* 也包含 PLE 查表解码。pack_q4 包括三块权重量化与打包。RAM 命中率按实际存储请求计算，VRAM 命中率按路由调用计算。

## RTX 4090 D 测量结果

[原始 JSON](profile_4090d.json) 记录了 13 次请求。输入 Hello 为 1 个 token，每次生成相同的 3 个 token。8 个 GPU 槽位，2048 个 RAM 槽位，16 个 CPU 专家线程，PyTorch 4 线程。加载 43.09 秒，另计。结果只代表短解码和重复路由。

| 首次请求主线程区间 | 秒 |
|---|---:|
| GGUF 反量化（含约 2 ms 的 PLE） | 29.64 |
| Q4 重新量化和打包 | 6.40 |
| 映射文件切片 | 0.54 |
| 其他工作 | 3.84 |
| 合计 | 40.41 |

915 次专家缓存缺失，转换占总时间 89.17%。其中 IQ2_S 解码独占 17.51 秒。重复请求的混合策略主线程耗时 4.10 秒，其中 dispatch_merge 1.77 秒，cpu_join 0.72 秒。前者包含多种同步和索引操作，仍需细分。

| 热缓存策略 | 3 次无探针请求耗时范围（秒） | 中位数（秒） | 中位数 tok/s |
|---|---:|---:|---:|
| 默认混合 | 3.66–3.97 | 3.95 | 0.76 |
| 未命中全交 GPU | 0.81–1.23 | 1.20 | 2.51 |
| 未命中全交 CPU | 6.51–6.68 | 6.63 | 0.45 |

9 次无探针请求均没有读取新专家。即使 GPU 策略每次暂存区上传约 3794 MiB，仍比混合策略快约 3.3 倍。建议先减少首次访问时的专家转换，再针对真实长请求验证 GPU 分流比例。不能将重复请求的吞吐外推到持续出现新专家的开放生成。

## 原生 GGUF 专家与 GPU 执行

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/profile_experts.py $model --native-experts --controls 3 --output .venv/native.json
$env:STRATA_TEST_GGUF = $model
.\.venv\Scripts\python.exe -m pytest tests/test_native_experts.py -q
```

[原生实测 JSON](profile_native_4090d.json) 与 [Q4 基准](profile_4090d.json) 使用同一模型、同一短提示及相同槽数。原生模式只执行 GPU 路径，保留 first、repeat 和三轮 gpu_control。各轮输出均为 [0, 1165, 3849]。首次请求前已初始化模型并预热少量槽位，没有清空文件系统或 Triton 编译缓存。

| 指标 | 旧路径 | 原生路径 |
|---|---:|---:|
| 模型加载 | 43.09 s | 41.52 s |
| 首次请求含探针，旧路径为默认混合策略 | 40.41 s | 2.70 s |
| 热缓存无探针，GPU 承担所有未命中，耗时中位数 | 1.195 s | 0.844 s |
| 热缓存无探针，GPU 承担所有未命中，吞吐中位数 | 2.51 tok/s | 3.55 tok/s |
| 未命中全交 GPU 的暂存上传量，3 token | 3794 MiB | 1980 MiB |

首次请求约 15 倍的差距同时包含权重格式和调度变化，不含模型加载。热缓存两组 GPU 对照仅各 3 次，范围分别为 0.81–1.23 和 0.77–0.92 秒，存在重叠。去掉 Q4 二次量化后路由可以变化，首次专家读取数从 915 变成 918。

另一次独立请求使用 `The capital of France is`，关闭投机解码，生成 16 token。输出为 ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome.`。预填充 4.20 秒，解码 9.02 秒（1.77 tok/s）。本次有 3057 次专家读取、8 次缓存交换，CPU 专家任务为零。该请求没有同提示旧版基准。

真实权重测试选取每种 Gate/Up 编码首次出现层的首尾专家，将原生 GPU 输出与独立反量化后的 PyTorch FP32 投影及 SwiGLU 结果比较，绝对和相对容差均为 1e-4。测试依赖本机 Strata 量化表。没有设置 STRATA_TEST_GGUF 时跳过此项。

## 按需扩展 RAM 驻留

`--native-experts --ram-capacity 2048 --ram-reserve-mib 4096` 允许热缓存淘汰的专家在普通内存另驻留最多 4096 MiB。按实际字节数执行 LRU 淘汰，命中时晋升回锁页区。该预算不包含热缓存、PyTorch 分配器及模型其他部分，默认 0 关闭。报告中 reserve_hits 为累计值，ram_hits 包括两级命中。

[真实模型结果](profile_ram_4090d.json) 使用 8 个显存槽、上述内存配置、提示 The capital of France is 和 16 个新 token。首次请求读取 2930 个专家，额外驻留 890 个（约 1.19 GiB）。第二轮普通内存命中 2251 次，GGUF 专家读取为零。两次关闭探针的重复请求解码中位数为 2.80 tok/s。

## 按需填充 GPU 缓存

```powershell
.\.venv\Scripts\python.exe examples/profile_experts.py $model --native-experts --ram-capacity 2048 --ram-reserve-mib 4096 --vram-cache-mib 4608 --prompt "The capital of France is" --tokens 16 --controls 2 --output .venv/vram.json
```

`--vram-cache-mib` 与 `--vram-slots` 二选一。前者只用于原生 GPU 模式，在加载常驻权重后以当前可用显存减去 2 GiB 为预算上限，再按最大专家字节数向下取整。余量不足时槽数可降至零，仍需额外空间运行模型。已有 STRP 排名优先，其余空槽在首次路由时直接写入，填满后沿用临时区和原有热度交换策略。后者保留固定槽数和原预热方式。

[对照报告](profile_vram_4090d.json) 与上节 8 槽 RAM 实验同提示、相同 16 个输出 token。实配 3199 槽，第一轮实际装入 2928 个专家，第二轮另装入 28 个。关闭探针后重复请求两次，显存命中率均为 100%，没有专家上传。解码中位数 4.05 tok/s，相对 8 槽的 2.80 tok/s 提高约 45%。首次请求含探针，解码 2.15 tok/s，命中率 63.4%。此短序列能够完全驻留，不能外推到长对话。

报告的 summary 是本轮统计，gpu_cache 是累计快照。历史计时字段 gpu_hit（新版名 gpu_resident）记录使用常驻区执行的算子，包括首次写入；判断实际命中应看 summary.vram_hit_pct。未访问主机缓存时 ram_hit_pct 显示 0。staging_mib 包含直接写入常驻槽的上传量。

## 连续生成与分组 Triton 对照

原生 GGUF 默认使用分组计算。每层仍回传一次路由 ID，用于主机查询驻留表和准备缺失的字节。描述符记录有符号槽号、输入路由位置和输出位置。非负槽号指向常驻区，负槽号指向本批暂存区。按唯一缺失专家切批，批内同时执行多个专家的 Gate/Up，再执行 Down，整层完成后由 GPU 读取路由分数并按顺序加权合并。一个专家服务多行时只上传一次。默认确定性模式按 Top-K 排名累加，避免缓存策略改变浮点累加次序。

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --scalar --output .venv/scalar.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --reference .venv/scalar.json --output .venv/grouped.json
```

两个独立进程分别执行同一 119-token 英文天文提示，连续贪心生成 128 token，再保留专家缓存、清空会话复跑一次。关闭投机解码、前缀复用、检查点与后台换槽，使用 4608 MiB 显存预算、2048 个锁页槽和 4096 MiB 普通内存缓冲。计时不含加载。脚本比较生成 ID、读取次数、专家调用量与上传字节数。两轮均为单次测量，文件系统缓存与 GPU 负载会影响结果。

### 复现历史行为

两个命令都加 `--legacy-order` 可复现先合并显存命中、再合并未命中的旧顺序。[逐专家报告](continuous_scalar.json) 和 [分组报告](continuous_grouped.json) 的首轮分别为 2.45 和 3.69 tok/s，复跑为 2.83 和 4.50 tok/s。两种实现对应轮次均逐 token 一致，且每轮专家请求量与上传字节数一致。但首轮与复跑的续文不同，不宜直接用两轮的耗时差推算缓存收益。

### 固定路由排名的实测结果

[逐专家参考](stable_scalar.json) 与 [分组 Triton](stable_grouped.json) 在同一 RTX 4090 D 上运行。四次请求的 128 个输出 ID 全部一致。每次共 118080 个路由调用，首轮两种实现都读取 13239 个专家、上传 71.56 GB，复跑均读取 8019 个、上传 66.93 GB。

| 轮次 | 逐专家解码 | 分组解码 | 解码加速比 | 预填充耗时变化 | 请求耗时变化 |
|---|---:|---:|---:|---:|---:|
| 首轮 | 2.53 tok/s | 4.97 tok/s | 1.96× | 30.86 → 13.94 s | 81.40 → 39.67 s |
| 复跑 | 3.06 tok/s | 4.61 tok/s | 1.50× | 15.48 → 7.62 s | 57.26 → 35.41 s |

分组执行的首轮和复跑分别提交 7220 和 7048 批投影，每批包括 Gate/Up 和 Down 两次投影调用。显存命中率分别为 47.56% 和 54.34%。本次验证覆盖连续生成 128 token，尚未测量数千 token 的长上下文。数据源为本机 Qwen3.8-Flash-Next GSQ-RCO IQ2_XS，结果不代表其他模型或设备。

## 独立 DMA 流与双缓冲

原生分组路径在独立 CUDA 流上上传专家。空闲缓存槽直接接收权重，其余权重按批交替写入两块 16 槽缓冲区。计算流可以先执行命中专家，等上传完成事件后再执行未命中专家。每块缓冲区在 Down 投影之后记录消费完成事件，上传流在重写前等待该事件。全命中时跳过上传。CPU 仍需逐层获取路由 ID、读取 GGUF 和准备锁页内存。

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --sync-dma --output .venv/sync.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --paired-dma --reference .venv/sync.json --output .venv/async.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --tokens 512 --repeats 1 --sync-dma --output .venv/sync512.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --static-cache --split-decode --tokens 512 --repeats 1 --reference .venv/sync512.json --output .venv/async512.json
```

### 128 token 交叉测试

沿用上节固定路由排名、同一提示和缓存配置，RTX 4090 D 分配了 3199 个常驻槽。[同步基线](dma_sync.json) 采自改动前的分组实现。[异步报告](dma_async.json) 包含首轮、复跑和三次追加对照。七次请求均生成完全相同的 128 个 token ID。独立进程首轮请求耗时从 74.58 s 降到 49.46 s，复跑从 33.94 s 变为 34.00 s。首轮对文件缓存和初始化敏感。

为减少进程间干扰，取异步报告的复跑及追加对照，顺序为异步、同步、同步、异步。每轮重置会话，保留模型和专家缓存。每轮均有 118080 次专家调用、8019 次 GGUF 专家读取和 66.93 GB 逻辑上传量。吞吐按总输出量除以总解码时间计算。

| 调度 | 两次解码速度 (tok/s) | 合计吞吐 (tok/s) | 平均预填充 | 平均请求耗时 |
|---|---|---:|---:|---:|
| 同步 | 4.511、4.519 | 4.515 | 7.720 s | 36.071 s |
| 异步 | 4.789、4.439 | 4.607 | 7.409 s | 35.191 s |

异步解码吞吐提高 2.0%，平均请求耗时降低 2.4%。单轮波动超过平均收益。独立进程的 PyTorch 峰值分配增加约 24 MiB。同进程同步对照保留第二块缓冲区。

复跑中异步路径提交 6930 批上传。拆开命中和未命中专家后，投影批次从 7048 增至 13243。单 token 每层只选 10 个专家，最多一批上传，重叠机会主要来自已命中专家的计算。多行预填充更容易跨批重叠。用 `examples/profile_experts.py` 的 `cuda_ms.h2d_group_overlap` 查看上传与投影的 CUDA 事件区间交集，该计数可能包含提交间隙，不能直接换算为节省的时间。

### 连续生成 512 token

[同步报告](dma_sync_512.json) 与 [异步报告](dma_async_512.json) 各使用一个新进程，依次运行一次。两次均达到长度上限，512 个输出 ID 逐个相同，前 128 个也与短测一致。两次均有 302400 次专家调用、29688 次 GGUF 专家读取、229.24 GB 逻辑上传量，显存命中率 43.14%。异步运行提交 25378 批上传，复用缓冲区 25376 次。

| 调度 | 预填充 | 解码 | 解码吞吐 | 请求总耗时 |
|---|---:|---:|---:|---:|
| 同步 | 18.44 s | 143.80 s | 3.561 tok/s | 162.23 s |
| 异步 | 22.01 s | 141.86 s | 3.609 tok/s | 163.88 s |

本次解码吞吐增加 1.37%，解码节省 1.94 s，预填充增加 3.57 s，整次请求慢 1.01%。单次独立进程测量无法确认稳定提速。该负载使用 119 token 输入，验证范围仅覆盖持续输出 512 token，未覆盖数千 token 的长提示。

## 分层缓存与单 token 调度

使用原生专家、按 MiB 设置显存缓存、未指定预热文件且每层至少可分到一个槽时，运行时按层均分常驻槽位。每个路由窗口将该层历史热度乘以 0.95，再按路由出现次数加分。优先准入最热的未命中专家，保留当前窗口所有命中项。只有新专家更热时才替换满槽。利用当前请求的上传完成替换，停用周期性全局换槽。此时 `adapt_every=0` 仍允许按需准入。可用 `--static-cache` 或 `adaptive_cache=False` 恢复原缓存策略。

单行、路由 ID 互异、按路由排名累加且 top-k 不超过暂存容量时，直接按排名生成描述符，在计算流提交上传与一次分组投影，省去通用路由字典和跨流事件。多行或不满足条件的请求继续走通用分组路径。可用 `--split-decode` 关闭单行快速路径。原生存储现在从 GGUF 内存映射直接拷贝到目标主存，省去切片拼接和再次复制到锁页内存的步骤。

### 复现

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/bench_dispatch.py $model
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --tokens 512 --repeats 1 --static-cache --split-decode --output .venv/direct.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --independent-cache --no-prefetch --tokens 512 --repeats 1 --reference .venv/direct.json --output .venv/adaptive.json
```

`bench_dispatch.py` 使用第 0 层真实权重、固定随机输入、5 个显存命中和 5 个锁页主存命中。拆分和合并各测 200 次，主机调用中位耗时从 287.30 µs 降到 186.25 µs（下降 35.2%），结果逐元素相同。计时包括路由回读、Python 调度及 CUDA API 等待，排除末尾 GPU 同步。该测试固定缓存，不计淘汰决策和 GGUF 读取。

[第一个阶段的 128 token 测试](cache_128.json) 仅启用分层缓存（提交 `0d32be8`）。与[原始异步首轮](dma_async.json) 输出一致，命中率从 47.56% 升到 63.66%，但 GGUF 读取次数从 13239 增到 17683，解码从 3.96 降至 3.53 tok/s。

### RTX 4090 D 连续生成 512 token

Qwen3.8-Flash-Next GSQ-RCO IQ2_XS，119 token 提示，固定路由排名，3199 个显存槽，2048 个锁页主存槽和 4096 MiB 普通内存缓冲。各方案在独立进程运行一次，计时不含加载。各轮输出的 512 个 ID 完全相同，均有 302400 次专家调用。命中率和传输量覆盖整个请求。GGUF 读取统计表示映射切片读取次数，其中可能包含操作系统文件缓存命中。

| 方案 | 显存命中率 | 上传 GB | GGUF 读取 | 投影批次 | 解码 tok/s | 请求秒数 |
|---|---:|---:|---:|---:|---:|---:|
| [上一版异步基线](dma_async_512.json) | 43.14% | 229.24 | 29688 | 49276 | 3.609 | 163.88 |
| [直接读取，静态缓存和拆分投影](direct_512.json) | 43.14% | 229.24 | 29688 | 49276 | 4.595 | 125.05 |
| [直接读取，分层缓存和自适应分组](adaptive_512.json) | 68.84% | 119.86 | 45591 | 25961 | 4.544 | 123.54 |
| [提高替换门槛的实验](guarded_512.json) | 66.45% | 129.80 | 36269 | 25969 | 4.443 | 128.58 |

相对上一版，默认方案解码吞吐增加 25.9%，总耗时减少 24.6%，上传量减少 47.7%。单行合并触发 24576 次，PyTorch 峰值分配约 17832 MiB。直接读取对照已达到相近速度。新增分层缓存和分组合并后，解码比直接读取对照慢 1.1%，预填充从 13.64 s 缩短到 10.86 s，总耗时减少 1.2%。单轮测量无法确认这些小差异能稳定复现。

默认方案替换 63239 次，主存未命中增多。额外实验将热度衰减系数改为 0.98，要求新专家热度至少为 1.5 且超过被替换者的 1.5 倍。替换降至 14190 次，但命中率和实测吞吐均下降，因此未采用。该测试覆盖持续生成 512 token，未测量数千 token 的长提示。

## 主存与显存协同及异步预取

分层缓存为当前路由选定显存槽后，原生存储从锁页缓存或普通内存缓存取走对应权重，未命中时直接从 GGUF 读到临时锁页缓冲。上传后无需在主存 LRU 保留该副本。仅临时经过显存暂存区的专家仍走原来的两级主存缓存。被显存淘汰的权重可从只读 GGUF 重新加载，不做 GPU 到主存的回写。减少了锁页缓存晋升和淘汰时的主存复制，但可能增加映射读取量。系统文件缓存较小或存储较慢时应重新测量。

预取使用已经确定的路由。每批至少缺失 8 个显存专家时，单个工作线程从后半批选取主存两级都未命中的专家，最多同时保留 4 个任务。主线程读取前半批并提交上传，按需等待后续结果。后台线程只访问映射数据与自己的目标缓冲区，缓存变更和计数由主线程执行。关闭引擎时先停止工作线程，再释放映射。预取额外临时空间至多为 4 个专家的主存缓冲，独立于缓存槽位预算。

Python 接口 `StrataEngine.from_qwen38_gguf` 接受 `coordinate_cache=False` 和 `prefetch_experts=False`。协同管理要求启用分层准入。运行时通过 `tier1_2_store` 暴露跳过主存保留的次数 `gpu_bypasses`、消费的后台读取数 `prefetched` 及消费前已完成的次数 `prefetch_ready`。就绪率只表示调用时已完成的比例。

### 复现 512 token 对照

```powershell
$env:OMP_NUM_THREADS = "4"
$model = (Get-ChildItem ../Strata/models/Qwen38-IQ2_XS/*00001*.gguf).FullName
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --tokens 512 --repeats 1 --independent-cache --no-prefetch --output .venv/independent.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --tokens 512 --repeats 1 --no-prefetch --output .venv/coordinated.json --reference .venv/independent.json
.\.venv\Scripts\python.exe examples/bench_continuous.py $model --tokens 512 --repeats 1 --output .venv/tiered.json --reference .venv/coordinated.json
```

### 真实模型验证

RTX 4090 D，Qwen3.8-Flash-Next GSQ-RCO IQ2_XS，119 token 提示，连续贪心生成 512 token。沿用 3199 个显存槽、2048 个锁页槽和 4096 MiB 普通主存缓冲。五份报告的输出 ID 逐个一致，每轮 302400 次专家调用、63239 次显存替换、68.84% 显存命中率、119.86 GB 上传量，PyTorch 峰值显存分配均为 17832 MiB。每种配置使用独立进程单次测量，不含模型加载。测试覆盖持续生成，未测试数千 token 的长提示。

| 配置 | 预填充秒数 | 解码秒数 | 解码 tok/s | 请求秒数 | GGUF 读取次数 |
|---|---:|---:|---:|---:|---:|
| [上一版历史数据](adaptive_512.json) | 10.86 | 112.68 | 4.544 | 123.54 | 45591 |
| [同版关闭两项优化](independent_512.json) | 14.40 | 114.32 | 4.479 | 128.72 | 45591 |
| [仅协同缓存](coordinated_512.json) | 11.02 | 86.81 | 5.898 | 97.83 | 68069 |
| [协同缓存，至少 3 个未命中时预取](prefetch_512.json) | 9.02 | 88.42 | 5.790 | 97.44 | 68069 |
| [默认方案，至少 8 个未命中时预取](tiered_512.json) | 8.89 | 86.32 | 5.931 | 95.21 | 68069 |

默认方案相对同版关闭两项优化的对照，解码吞吐提高 32.4%，请求耗时下降 26.0%。相对历史基线分别提高 30.5% 和下降 22.9%。协同缓存让 66438 次显存准入绕过主存保留，GGUF 映射读取次数增加约 49.3%。该指标不等于物理磁盘 I/O。

仅协同缓存的报告采自 `346eff1`。低门槛预取实验采自 `aeebf74`，使用 NumPy 并行复制，28877 次预取中 22589 次提前完成。最终策略 `268bfb6` 在小批次恢复串行直接复制，6913 次预取中 6264 次在使用前完成（90.6%）。相对仅协同缓存，默认策略未增加读取次数，预填充时间减少 19.4%，解码吞吐仅增加 0.6%。解码提速主要来自缓存协同，单轮测试不足以确认预取对解码的小幅收益。
