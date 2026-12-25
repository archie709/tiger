# MiniTiger

MiniTiger 是一个面向学习与实验的生成式推荐项目。项目在 Amazon Industrial & Scientific 数据集上实现了从数据预处理、传统召回基线、物品语义 ID（SID）构建，到自回归生成召回和增量召回分析的完整流程。

![MiniTiger 推荐系统数据流](assets/Mini-TIGER_edited.png)

## 目录结构

```text
tiger/
├── README.md                        # 项目说明、目录结构与实验结论
├── assets/
│   └── Mini-TIGER_edited.png        # 项目流程图总览
├── checkpoints/                     # 模型检查点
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


## 实验流程

```text
原始交互与商品元数据
        │
        ├── 5-core 过滤与时间切分 ──> Popularity / ItemCF / Two-Tower
        │
        └── 商品文本向量 ──> RQ-VAE ──> 分层 SID
                                          │
用户历史物品 ──> 用户历史 SID ──> Decoder-only Transformer
          RQ-VAE                          │
                             Beam Search 与 SID-物品映射
                                          │
                             Top-K 评估与多路增量召回分析
```

**MiniTiger**：
- 【数据】：来源于 Amazon 官方数据库的 Industrial & Scientific 数据。经过 5-core 过滤后包含 8,317 名用户、4,344 个物品和 58,492 条交互。
- 【待训练的模型】：1）RQ-VAE（残差量化器，使用三重损失函数训练）；2）用于生成召回结果的生成模型。
- 【整体流程】：物品元数据首先由 `all-MiniLM-L6-v2`预训练文本模型编码为 384 维语义向量，再由三层 RQ-VAE 量化为 SID。生成模型根据用户历史 SID 自回归预测下一物品，并通过分层码本约束、Beam Search、历史过滤和 SID 到物品的映射生成 Top-K 合法候选。

## 当前结果

1. 在统一测试口径下，ItemCF、MiniTiger、双塔 V2 和 Popularity 的 Recall@50 分别为 15.99%、13.21%、11.57% 和 6.94%。在 K 取 10、20 和 50 时，ItemCF 的 Recall@K 和 NDCG@K 均最高，MiniTiger 均排第二。

   ![四种模型的 Recall@K（左）与 NDCG@K（右）](outputs/figures/01_retrieval_performance.png)

   虽然 ItemCF 的单路召回最好，但 MiniTiger 与 ItemCF 的 Top-50 候选重合率仅为 8.95%，在 ItemCF 未命中的用户中，MiniTiger 额外命中了 487 人，其中 **289 人仅由 MiniTiger 命中**。这说明生成式召回的主要价值不仅是单路指标，也在于为传统召回补充差异化候选。

   ![Top-50 候选的用户与商品组合（左）及命中用户（右）](outputs/figures/02_top50_overlap.png)

   左图统计四个模型推荐的用户与商品组合，右图统计命中真实目标商品的用户。每个区域只统计恰好由对应模型组合覆盖的样本，面积不代表数量。MiniTiger 与 ItemCF 的候选并集可覆盖 21.85% 的测试用户。

2. RQ-VAE 消融实验覆盖统一码本规模 64、128、256，以及多种混合分层码本。三层使用相同尺寸的码本时，每层从 64 扩大到 128，再扩大到 256，SID 碰撞率从 25.16% 降至 17.29%，再降至 13.26%，第二次扩容的降幅较小。

   ![统一码本（左）与混合分层码本（右）的 SID 碰撞率](outputs/figures/03_codebook_collisions.png)

   四组混合配置中，128 / 256 / 256 的碰撞率最低，为 16.41%，仍高于三层均为 256 的配置。碰撞分析显示，75.16% 的碰撞组属于同一品牌，85.85% 属于同一主类别，说明 SID 已学习到明显的商品语义结构。

