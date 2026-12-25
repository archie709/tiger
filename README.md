# Mini TIGER

Mini TIGER 是一个面向学习与实验的生成式推荐项目。项目在 Amazon Industrial & Scientific 数据集上实现了从数据预处理、传统召回基线、物品语义 ID（SID）构建，到自回归生成召回和增量召回分析的完整流程。

![Mini TIGER 推荐系统数据流](assets/mini-tiger-architecture.png)

## 目录结构

```text
tiger/
├── README.md                         # 项目说明、目录结构与实验结论
├── assets/
│   ├── mini-tiger-pipeline.svg       # 可缩放、适合网页的数据流图
│   └── mini-tiger-pipeline.png       # 渲染后的通用图片版本
├── checkpoints/                     # 训练生成的模型检查点
├── data/
│   ├── raw/                         # Amazon 原始评论与商品元数据
│   └── processed/                   # 数据切分、映射表和各模型的 Top-K 结果
│       └── tiger/                   # SID、语义向量和生成模型样本
├── outputs/
│   ├── figures/                     # 召回效果、候选重合与 SID 碰撞率图
│   └── results/                     # 指标、消融实验和增量召回分析结果
└── src/
    ├── analysis/                    # 多路召回重合度与增量价值分析
    ├── baseline/                    # Popularity、ItemCF 基线
    ├── data/                        # 预处理和时序数据切分
    ├── evaluation/                  # Recall@K、NDCG@K 统一评估
    └── retrieval/
        ├── tiger/
        │   ├── sid/                 # 语义向量、RQ-VAE、SID 导出与碰撞分析
        │   └── generation/          # SID 序列构造、Transformer 训练与生成召回
        ├── two_tower_v1/            # 基于用户 ID、物品 ID 的基础双塔模型
        └── two_tower_v2/            # 序列用户塔、精确检索与 Faiss ANN 检索
```

`data/raw/` 保存不可再生的外部输入；`data/processed/` 和 `checkpoints/` 保存可由代码重新生成的中间产物；`outputs/results/` 保存体积较小、适合比较和复核的最终实验结果。代码统一放在 `src/` 中，并按照数据、基线、召回、评估和分析五类职责拆分。

## 实验流程

```text
原始交互与商品元数据
        │
        ├── 5-core 过滤与时间切分 ──> Popularity / ItemCF / Two-Tower
        │
        └── 商品文本向量 ──> RQ-VAE ──> 分层 SID
                                          │
用户历史物品 ──> 用户历史 SID ──> Decoder-only Transformer
                                          │
                             Beam Search 与 SID-物品映射
                                          │
                          Top-K 评估与多路增量召回分析
```

数据经过 5-core 过滤后包含 8,317 名用户、4,344 个物品和 58,492 条交互。物品标题、品牌、类别、描述和特征首先由 `all-MiniLM-L6-v2` 编码为 384 维语义向量，再由三层 RQ-VAE 量化为 SID。生成模型根据用户历史 SID 自回归预测下一物品，并通过分层 token 约束、Beam Search、历史过滤和 SID 到物品的映射生成 Top-K 候选。

## 当前结果

在 8,317 名用户的统一测试集上，ItemCF 在 K 取 10、20 和 50 时的 Recall@K 和 NDCG@K 均最高，Mini TIGER 均排第二。以 Recall@50 为例，ItemCF、Mini TIGER、双塔 V2（精确检索）和 Popularity 分别为 15.99%、13.21%、11.57% 和 6.94%。

![四种召回模型的 Recall@K（左）与 NDCG@K（右）](outputs/figures/01_retrieval_performance.png)

虽然 ItemCF 的单路召回最好，但 Mini TIGER 可以补充它遗漏的候选。下图左侧按「用户–商品」对统计 Top-50 候选的重合情况，右侧统计各模型命中真实目标商品的用户数。每个区域的数字只计入恰好由该组模型召回的样本，面积不代表数量。

![四种模型的 Top-50 候选重合情况（左）与命中用户重合情况（右）](outputs/figures/02_top50_overlap.png)

对同一用户，Mini TIGER 与 ItemCF 的 Top-50 候选平均只有 8.95% 重合。在 ItemCF 未命中的用户中，Mini TIGER 额外命中了 487 人，其中 **289 人仅由 Mini TIGER 命中**。两路候选并集的 Oracle Recall@50 达到 21.85%。这是从并集中理想选取 50 个候选时的召回上限，实际收益还需通过融合和重排实验验证。

不同商品共享同一个 SID 时，生成模型难以仅凭 SID 区分它们。为此，RQ-VAE 消融实验比较了统一码本（左图）和混合分层码本（右图）的碰撞率。

![统一码本与混合分层码本的 SID 碰撞率](outputs/figures/03_codebook_collisions.png)

在 4,344 个商品上，将每层码本从 64 逐步扩大到 128 和 256 时，SID 碰撞率依次为 25.16%、17.29% 和 13.26%，第二次扩容带来的降幅较小。四组混合配置中，128 / 256 / 256 的碰撞率最低，为 16.41%，仍高于三层均为 256 的配置。

进一步检查共享同一 SID 的商品发现，75.16% 的碰撞组内商品属于同一品牌，85.85% 属于同一主类别。这说明 SID 已学习到明显的商品语义结构，但仍需进一步区分同品牌、同系列的不同规格商品。

## 后续方向

- 融合用户行为与更多商品属性，提升 SID 的可区分性。
- 使用合法 SID 前缀树进行严格约束解码，降低无效生成率。
- 研究 ItemCF、双塔与 Mini TIGER 的候选融合和重排策略。
- 补充可复现的环境依赖、运行脚本和公开数据下载说明。
