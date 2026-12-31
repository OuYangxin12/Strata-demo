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
