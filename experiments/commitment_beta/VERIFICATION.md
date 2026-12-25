# 验证记录

- `python -m py_compile tiger/experiments/commitment_beta/*.py` 通过。
- `python tiger/experiments/commitment_beta/test_protocol.py`：4 项测试通过，覆盖 β 的编码器梯度缩放及码本梯度不变、train/val/test 历史构造、碰撞 SID 展开与历史过滤、单目标 Recall/NDCG 分母、真实原始序列与现有拆分一致、嵌入行与 ID 数量一致、含并列值 Spearman。
- 端到端集成检查使用现有数据中 8 名真实用户，保留全部 4,344 个物品语义向量。单独使用 `/tmp/minitiger-beta-integration/`，RQ-VAE/TIGER 各 1 epoch、最大 beam=50，五组均跑通 RQ-VAE→SID→TIGER→验证检索与评估→选 β→最终测试→CSV/图/报告。
- 集成检查确认：五组配置除 β 外相同、五组验证评估完成、仅选中组有测试评估。重复执行相同命令后，所有已完成阶段均通过文件哈希校验并跳过。
- 集成检查与耗时探针只验证代码路径，不计入 `results/` 正式指标，不能用于选择正式最优 β。
- 正式运行范围与结果见 `results/beta_analysis.md`；正式预算是每组 RQ-VAE 200 epoch、TIGER 50 epoch。未完成的召回指标留空。
- 正式五组 RQ-VAE 均已完成 200 epoch。从保存 checkpoint 独立重算并核对了全部 4,344 个物品的 SID、每层 usage/perplexity、碰撞率与 reconstruction MSE（误差 <1e-9），并核对全部生成样本与原交互到 SID 的映射一致。每组日志均含 200 个 epoch，checkpoint epoch 与最小总训练损失对应。
- 五组正式配置除 β 外相同；manifest 中所有输入和现有模型源码 SHA256 均未变化。正式 TIGER 训练、五组验证召回及最终选中组测试尚未完成。

## GPU 续跑最终验证（2026-10-23）

- 宿主机 GPU 检查纠正了先前沙箱内不可访问 GPU 的判断；使用 A800，完整结果独立存于 `results_gpu/`。原 CPU RQ-VAE checkpoint、SID、生成样本经哈希校验后原样复制，来源与设备转换记录在新 manifest 中。
- 五组 TIGER 均完成 50 epoch；按验证 token loss 选中的 epoch 依次为 11、13、13、13、11。所有非 β 配置、Transformer 结构、seed=42 均一致。
- 独立读取五组真实预测，复算 Recall@10/20/50 和 NDCG@10/20/50，与保存值误差 <1e-12。每组验证均含 8,317 名用户，无重复推荐，严格过滤 train 历史；模型、SID 与预测输出哈希均通过校验，现有源码与输入哈希未变。
- 验证 Recall@50 选择 β=2.0，只对这一组进行最终测试。测试也覆盖 8,317 名用户，过滤 train+val 历史；最终指标已保存。
- 修复汇总时五组验证已齐但 selection.json 尚未写入导致的报告异常。已有结果未重训，恢复后校验并跳过五组已完成阶段，再执行选参和测试。新增基于真实结果临时副本的回归测试，协议测试现为 5 项，全部通过。

## 扩展搜索 β=4/6/8/10/20

- 新增 `expand.py` 与 `run_extended.sh`，复用原 `train_rqvae`、TIGER worker、验证检索和指标函数；未修改原模型与训练源码。
- 显式校验 CPU RQ-VAE 环境与此前 RQ-VAE 相同，GPU TIGER 环境与此前五组相同；输入与原训练源码 SHA256 一致。训练预算仍为 RQ-VAE 200 epoch、TIGER 50 epoch。
- 汇总分析支持任意组数；已用真实五组结果临时副本和五个待运行条目验证 10 组表的行数、5/10 完成计数、未齐时不计算相关性。现有 5 项协议测试全部通过。
- 新五组分开保存，十组汇总只通过本地链接引用原始实验目录；按十组验证指标选优，不使用已查看的历史测试结果。
- 新增五组 RQ-VAE 均已完成 200 epoch；从保存的模型独立重算全部 SID、usage、perplexity、碰撞率、MSE，并核对全部生成样本一致，五组均通过。原模型源码与输入哈希未变。
- 十组配置除 β 外完全一致，十组表已检查为五组真实历史验证结果和五组待运行空值；β=2 的既有测试值标记 `test_scope=previous_round`。
- 新五组 TIGER 均已在 CUDA 上启动，日志确认 33,541 条训练样本、8,317 条验证样本以及相同 tokenizer/序列长度。最终完成状态以 `results_extended_gpu/` 阶段标记为准。
