# RQ-VAE Commitment β 实验

本目录新增实验入口与分析脚本，不修改现有 Baseline 源码、模型或输出。`config.json` 沿用现有训练入口默认参数：RQ-VAE 200 epoch，TIGER 50 epoch，3×256 码本，seed=42；五组只有 commitment β 不同。`results/beta_*/config.json` 保存五组展开配置。

在仓库根目录执行完整批量实验（已有阶段自动校验并跳过）：

```bash
python -u tiger/experiments/commitment_beta/run.py --output-dir tiger/experiments/commitment_beta/results
```

仅训练五组 RQ-VAE 并生成 SID、分析当前结果：

```bash
python -u tiger/experiments/commitment_beta/run.py --output-dir tiger/experiments/commitment_beta/results --through rqvae
```

还可用 `--through tiger`、`--through validation` 分阶段执行。阶段完成后会写入带文件哈希的 `*.done.json`。被中断且没有完成标记的阶段从头重新运行；不支持 epoch 内恢复。不同进程不能同时写入同一结果目录。配置、数据、模型源码或运行环境变化时，必须改用新的输出目录；不会覆盖既有有效实验。实验入口没有读取或写入原 Baseline checkpoint 的路径。

单独更新图表与报告：

```bash
python tiger/experiments/commitment_beta/analyze.py tiger/experiments/commitment_beta/results
```

协议检查：

```bash
python tiger/experiments/commitment_beta/test_protocol.py
```

测试中的固定张量只验证梯度和指标，不写入实验结果。

## 环境与输入

需要 Python 3.10+、PyTorch、NumPy、Matplotlib。当前环境已安装 PyTorch 2.6.0+cu126，Python 可通过 `python` 调用。无需下载模型或重新预处理；直接读取：

- `tiger/data/processed/{train,val,test}.json`
- `tiger/data/processed/tiger/item_semantic_embeddings.npy`
- `tiger/data/processed/tiger/item_ids.json`

自动选用 CUDA，否则 CPU；使用 4 个 CPU 线程，启用 PyTorch 确定性算法。实际版本、设备、数据和源码 SHA256 写入 `results/manifest.json`。跨硬件/不同版本不保证逐位一致，迁移设备时请使用新目录完成五组实验。

此前仅在沙箱内检查，GPU 不可见；2026-10-23 已确认宿主机可访问 A800，原先“GPU 驱动不可用”的判断已纠正。以下 CPU 耗时仅作为原始探针记录。原 Transformer 配置的真实耗时探针：5 个训练 batch 耗时 5.52 秒，每 epoch 263 个 batch，估计训练约 290 秒/epoch，五组×50 epoch 仅训练就约 20 小时，尚不含验证和 Beam Search。探针使用原训练样本，仅测耗时，未保存实验 checkpoint 或指标。当前已执行范围以 `results/beta_analysis.md` 和完成标记为准；不能把尚未完成的召回或最优 β 当作结论。

## 协议

1. 五组使用相同数据、种子、K-means 初始化流程、优化器和预算，β 显式传入现有 `RQVAE`。总损失沿用原实现：reconstruction + mean(codebook MSE + β×commitment MSE) + usage_weight×usage_loss。β 不乘 codebook loss 或 reconstruction loss。
2. 复用原 `evaluate` 和 `save_checkpoint`；每组 RQ-VAE 按自身总训练损失选择 checkpoint。不同 β 总损失不能横向比较，报告在选中模型上重算的 reconstruction MSE。Perplexity 按完整目录的真实硬编码频率计算，不平均 batch perplexity。
3. SID 按 `item_ids.json` 的行顺序与嵌入严格配对，检查唯一 ID、维度与有限值；复用 `convert_sequences`、`build_samples`，缺失映射直接报错。码本使用率、碰撞与重建均以同一全目录物品集为分母。
4. RQ-VAE 使用全目录固定文本向量，沿用 Baseline 的 transductive 商品目录设定，不读取交互目标来训练 tokenizer。若要求商品元数据也严格按交互时间隔离，需要新的数据协议，不能将本实验宣称为该设定。
5. 复用原 TIGER 训练，训练样本仅来自 train，按 val token loss 选 checkpoint。五组仅在 val 召回上比较 β；固定按 Recall@50、NDCG@50、较小 β 的顺序选优。随后仅评估选中 β 的 test，测试历史为 train+val。
6. 复用原 Beam Search，含分层 token 限制、50→1600 beam 扩展、历史过滤、碰撞展开和物品 ID 排序规则。固定输出 Top-50，评估 K=10/20/50。验证历史过滤 train，测试过滤 train+val；重复目标若已在历史中，不修改原协议补救。
7. 原评估函数对用户交集求均值；实验入口额外要求预测与真值用户集合完全一致、真值单目标、预测无重复，避免用户遗漏抬高指标。

## 输出

每组目录含 `config.json`、`rqvae.pt`、`rqvae_metrics.json`、`item_sids.json`、`generation_{train,val,test}.json`、各阶段日志及完成标记；后续完成训练与检索后含 `tiger.pt`、`val_topk.json`、`val_metrics.json`，选中组额外含测试结果。

根结果目录输出 `selection.json`（验证全部完成后）、`beta_comparison.csv`、`beta_analysis.png`、`beta_analysis.md`。CSV 中 `val_*` 为五组公平比较指标，`test_*` 只在最优组填写。缺失指标留空，图明确标识尚未完成的评估，报告不推断未运行结果。Pearson 和含并列平均秩的 Spearman 仅在五组验证全部完成后计算；常量指标的相关系数留为未定义。只有五组单种子结果，不能作显著性或因果结论。

## GPU 续跑五组 Recall（2026-10-23）

已新增 `continue_gpu.py`，复制并校验五组冻结的 CPU RQ-VAE 模型与 SID，使用相同 A800 和原配置训练全部五组 TIGER（各 50 epoch）。五组采用独立进程与相同种子、线程数和训练协议，默认共享一块 GPU 并发运行；可用 `--workers 1` 串行运行以降低显存需求。模型参数、batch size、Beam Search 和数据不变。所有新输出独立保存在 `results_gpu/`；`manifest.json` 记录 CPU RQ-VAE 来源、哈希和 GPU 环境。

在有 GPU 设备访问权限的终端执行：

```bash
CUDA_VISIBLE_DEVICES=2 python -u tiger/experiments/commitment_beta/continue_gpu.py
```

该命令自动恢复已经完成的阶段。每组训练完成后立即执行该组验证检索，因此能逐组更新五组 Recall/NDCG 表；五组验证全部完成后选择 β，随后只运行选中组测试评估。检查进度可查看 `results_gpu/beta_*/tiger.log`、`validation.log` 及 `results_gpu/beta_comparison.csv`。当前源码不支持 epoch 内恢复；中断未完成阶段会重新训练。

GPU 续跑现已完成：五组 TIGER 各 50 epoch、五组验证召回及选中 β=2.0 的最终测试均完成。完整对比和图表请读取 `results_gpu/beta_comparison.csv`、`results_gpu/beta_analysis.png` 和 `results_gpu/beta_analysis.md`。`results/` 保留此前 RQ-VAE 阶段快照。验证最优 β=2.0：Recall@50=17.4823%，NDCG@50=7.3303%；最终测试 Recall@50=13.3702%，NDCG@50=5.3275%。

## 扩展 β=4/6/8/10/20

`expand.py` 复用现有训练和检索函数，保持前五组相同的 CPU RQ-VAE 环境、200 epoch，以及 A800 TIGER 环境、50 epoch。新增五组和原有组使用同一输入 SHA256、seed、结构、优化器及 Beam Search；旧结果不会覆盖。完整批量命令（需宿主机 GPU 访问权限）：

```bash
bash tiger/experiments/commitment_beta/run_extended.sh
```

默认用 GPU 2，可通过 `BETA_GPU_INDEX` 指定；默认环境检查要求与上一轮设备类型及可见设备配置一致，变更设备时需要单独记录并调整环境检查，不能悄悄混入旧目录。批量脚本等待已在运行的 CPU 阶段结束，再校验并跳过已完成阶段。五组 TIGER 在独立进程运行并自动执行验证召回。

输出为 `results_extended_cpu/`（五组 RQ-VAE、SID）、`results_extended_gpu/`（五组 TIGER 及验证指标）和 `results_all_10/`（十组汇总 CSV、关系图和分析）。十组汇总通过本地目录链接引用已保存模型，不重复训练旧组；按验证 Recall@50、NDCG@50、较小 β 在十组中选优。

本轮仅扩展验证集搜索，不新增测试评估；此前 β=2 的测试已被查看，十组表中保留其历史值并明确标识，不参与扩展选参。新增组的测试指标留空。
