# Value 求解器对照：两次独立重跑

运行一次原 FP32 GELS，再运行一次 FP64 SVD。两次都重新采集 Q/K/V、
执行 OMP、拟合 β，不存储或恢复中间 Tensor。只切换最终 Value 求解；
原 `query_content_position_control` 入口与生产算法均保持原行为。

## 配置与边界

默认模型 `/share/home/22551317/Models/Qwen3-4B`，QuALITY article 0、2
（核对 ID `52845`、`62139`），layer 23、KV head 2、budget 128、seed 0。
每组 2048 fitting Q，独立选择池含 1024 PP + 1024 RF。

默认六个 unit：

| 类型 | Article / Layer / Head / Group | 历史 QuestionQ loss（约） |
| --- | --- | ---: |
| 异常 | 0 / 23 / 2 / RF | 3,530,512 |
| 异常 | 0 / 23 / 2 / RP | 219,937 |
| 异常 | 2 / 23 / 2 / PF | 52,204 |
| 对照 | 0 / 23 / 2 / PP | 0.508 |
| 对照 | 2 / 23 / 2 / PP | 0.474 |
| 对照 | 2 / 23 / 2 / RF | 0.533 |

复用正文字符跨度/token ID 配对、正文 token 划分和 GQA 行映射。每个
article/layer/head 内只做一次共享 support 选择，然后只拟合指定组别。
原始完整 formatted-context K/V 包含模板；fitting 不加源位置 causal mask。
BF16 模型采集和 RoPE，FP32 OMP、β、routing、teacher，关闭 TF32。

β 仍由原 `StrictControlOMP` 执行 FP32 `lstsq + clamp`；其返回值已经是
`compact_design` 使用的**对数偏置**，不再取一次 log。SVD 不介入 OMP
或 β fitting。所有 fitting 完成后，才采集每篇的全部真实问题与选项。
每个问题从独立 context cache 副本开始，不包含答案或 assistant generation prefix。

## 求解与评价

- `gels_fp32`：显式 `torch.linalg.lstsq(A32, Y32, driver="gels")`。
  正式运行使用 CUDA；CPU 模式仅用于小模型/数值测试。
- `svd_fp64`：当前运行的 `A32`、`Y32` 转成 CPU FP64，执行一次
  `torch.linalg.svd(A64, full_matrices=False)`，不重新计算 softmax 或 teacher。
  同一分解输出 `svd_fp64_eps64`、`svd_fp64_eps32` 两组解。

`tau = sigma_max * max(m,n) * eps(dtype)`，仅保留 `sigma > tau`，通过
`V = Vh[keep].T @ ((U[:,keep].T @ Y64) / sigma[keep,None])` 求解。
对于 2048×128 routing，相对阈值为 `4.547473508864641e-13` 与
`2.44140625e-4`。主结果是 FP64 阈值，FP32 阈值是截断敏感性结果。
秩零时返回零 Value、有效条件数为空。无 ridge、无备用求解器、无阈值搜索。

三组结果统一在 CPU FP64 中做矩阵乘法与误差累计。GELS Value 转为 FP64，
SVD Value 保留 FP64。另对相同 GELS Value 记录原 FP32 评价。
QuestionQ 指标为 `sum(question SSE) / (sum(question target energy) + 1e-12)`，
不平均各问题的相对 loss。每问题 teacher 在同一 layer/head 下只计算一次。

记录 Value Frobenius norm 与 `||V||² / (||Y_fit||² + 1e-12)`；SVD 中后者
记为该阈值下的 `R_amp`。记录所有奇异值、两档有效秩与
`kappa_eff = sigma_max / smallest_retained_sigma`。GELS 的 spectrum 通过独立
FP64 `svdvals` 诊断得到，不用于修改 GELS 解。

## 运行命令

在服务器仓库根目录执行，建议使用原实验的 PyTorch 2.8.0+cu126、
Transformers 4.57.1 和 A30 环境。`--reference-dir` 指向历史 CSV 目录，
仅用于记录历史对照；不要求哈希或 loss 与历史逐位复现。
历史 loss 复现标记使用 `rtol=1e-2, atol=1e-6`，不作为运行门槛。
每个输出目录必须为空；重跑时使用新目录。

先运行离线测试（随机小模型，不下载权重）：

```bash
python -m unittest discover -s tests -p test_query_value_solver_audit.py -v
```

再运行真实异常单 unit smoke：

```bash
python -u scripts/run_query_value_solver_audit.py --value-solver gels_fp32 --units 0/23/2/RF --reference-dir logs/query_content_position_qwen3_4b --output-dir logs/value_solver_smoke_gels
python -u scripts/run_query_value_solver_audit.py --value-solver svd_fp64 --units 0/23/2/RF --reference-dir logs/query_content_position_qwen3_4b --output-dir logs/value_solver_smoke_svd
python -u scripts/run_query_value_solver_audit.py --compare-runs logs/value_solver_smoke_gels logs/value_solver_smoke_svd --output-dir logs/value_solver_smoke_comparison
```

然后运行完整六个 unit；省略 `--units` 即使用上述默认列表：

```bash
python -u scripts/run_query_value_solver_audit.py --value-solver gels_fp32 --reference-dir logs/query_content_position_qwen3_4b --output-dir logs/value_solver_gels_fp32
python -u scripts/run_query_value_solver_audit.py --value-solver svd_fp64 --reference-dir logs/query_content_position_qwen3_4b --output-dir logs/value_solver_svd_fp64
python -u scripts/run_query_value_solver_audit.py --compare-runs logs/value_solver_gels_fp32 logs/value_solver_svd_fp64 --output-dir logs/value_solver_comparison
```

自定义 unit 使用 `--units 'article/layer/head/group,...'`。模型使用 `--model`；
另提供 budget、fit/selection Q 数量、seed、device、chunk size 和 system prompt 参数。
合并操作只读取两次运行的标量结果，不加载模型；`--compare-runs` 顺序必须为
GELS 目录、SVD 目录。匹配范围来自两个 manifest 的 unit 列表并集，缺失 unit
会保留为不完整记录。

## 输出与解释

- `solver_records.csv`：第一次 6 行、第二次 12 行；包含 fit/test loss、SSE、
  target energy、Value norm、amplification、rank/condition、哈希、历史对照。
  `fit_only` 或 `incomplete` 行不进入成功的三方法比较。
- `spectrum.csv`：每次默认 768 行，每行一个奇异值及两档保留标记。
- `question_records.csv`：每问题、每种 Value 的误差与输入/参数哈希。
- `query_stats.csv`、`numerical_checks.csv`：正文划分、位置、phase、native Q
  重建与 context cache 未改动的检查。
- 合并目录中的 `cross_run_checks.csv`：逐 unit、逐 SVD 阈值、逐输入字段核对。
  检查 support、compact/full K/V、Q-fit、β、routing、teacher、QuestionQ、
  token split、模型配置与实验配置。哈希不一致仍保留比较，标记 `inputs_match=False`。
- `comparison_summary.csv`：每 unit 两行，记录 fit/test loss 差值、比值、
  Value norm/amplification 比值和 GELS 两档评价精度对照。
- `failures.csv`、`run_manifest.json`：失败、环境、代码/配置、预期/实际数量、
  完成状态和原始文件哈希。只有标量/文本/哈希，绝不保存 Tensor 或数值数组；
  spectrum 通过标量 CSV 行记录。

日志包含 `[capture]`、`[support]`、`[solve]`、`[test]`、`[test-done]`、
`[verify-cache]`、`[aggregate]` 和最终状态；结束打印结果目录与 manifest 的绝对路径。

先检查两次输入一致性与历史爆炸是否复现，再解释 solver 差异：主 SVD 恢复
正常支持求解数值问题；只有较强截断有效说明含正则化收益；仅提高 GELS 评价
精度有效说明评价阶段有贡献；稳定 SVD 后仍有 fit/test 差距才继续研究泛化几何。
不按 rank flag 自动判失败，不因执行完整就宣布科学结论成立。

## 本地验证边界

本次在 PyTorch 2.9.1+cu128、Transformers 4.57.1 和 RTX 5060 Ti 上通过
17 项新增测试与 21 项原实验回归测试，共 38 项。覆盖小矩阵、随机小 Qwen
CPU/GPU 独立重跑、六 unit 筛选和 CSV 合并；CUDA 小矩阵的 GELS Value、β、
参数哈希与原默认路径完全一致。历史结果目录的 6 个目标 unit 均可匹配。
Windows 本地 Conda
需 `MKL_THREADING_LAYER=SEQUENTIAL`、`OMP_NUM_THREADS=1`，避免重复 OpenMP 初始化。
正式 Qwen3-4B 服务器模型路径在本机不可用，真实异常单元和六单元实验需在服务器执行上述命令。
