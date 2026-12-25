"""Analyze real stage outputs only; missing stages remain blank."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/minitiger-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def correlation(x, y, rank=False):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0: return None
    if rank:
        def ranks(values):
            values = np.asarray(values)
            return np.array([(np.sum(values < value) + (np.sum(values == value) - 1) / 2) for value in values])
        x, y = ranks(x), ranks(y)
    return float(np.corrcoef(x, y)[0, 1])


def analyze(directory):
    manifest = read(directory / "manifest.json")
    config = manifest["config"]
    validation_only = manifest.get("test_policy") == "validation_only"
    group_count = len(config["betas"])
    layers = len(config["rqvae"]["codebook_sizes"])
    rows = []
    for beta in config["betas"]:
        folder = directory / f"beta_{beta:g}"
        row = {"beta": beta, "rqvae_complete": (folder / "rqvae.done.json").exists(), "tiger_complete": (folder / "tiger.done.json").exists()}
        if row["rqvae_complete"]:
            metrics = read(folder / "rqvae_metrics.json")
            for key in ("reconstruction_mse", "collision_rate", "collision_item_fraction", "unique_sids", "items", "best_epoch"): row[key] = metrics[key]
            for layer in range(layers):
                row[f"usage_layer_{layer + 1}"] = metrics["utilization"][layer]
                row[f"used_codes_layer_{layer + 1}"] = metrics["used_codes_per_layer"][layer]
                row[f"perplexity_layer_{layer + 1}"] = metrics["perplexity_per_layer"][layer]
        for stage, split in (("validation", "val"), ("test", "test")):
            if (folder / f"{stage}.done.json").exists():
                for key, value in read(folder / f"{split}_metrics.json").items(): row[f"{split}_{key}"] = value
        rows.append(row)
    fields = ["beta", "rqvae_complete", "tiger_complete", "reconstruction_mse", "collision_rate", "collision_item_fraction", "unique_sids", "items", "best_epoch"]
    fields += [f"{metric}_layer_{layer + 1}" for layer in range(layers) for metric in ("usage", "used_codes", "perplexity")]
    fields += [f"{split}_{metric}@{k}" for split in ("val", "test") for k in (10, 20, 50) for metric in ("Recall", "NDCG")]
    fields += ["val_num_users", "test_num_users"]
    if validation_only:
        fields.append("test_scope")
        for row in rows: row["test_scope"] = "previous_round" if "test_Recall@50" in row else "not_evaluated"
    with (directory / "beta_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panels = [(axes[0, 0], [f"usage_layer_{i + 1}" for i in range(layers)], "Codebook usage"),
              (axes[0, 1], ["collision_rate"], "SID collision rate"), (axes[1, 0], ["val_Recall@50"], "Validation Recall@50"),
              (axes[1, 1], ["val_NDCG@50"], "Validation NDCG@50")]
    for ax, keys, title in panels:
        for key in keys:
            points = [(row["beta"], row[key]) for row in rows if key in row]
            if points: ax.plot(*zip(*points), "o-", label=key)
        if not ax.lines: ax.text(0.5, 0.5, "Pending real evaluation", ha="center", transform=ax.transAxes)
        else: ax.legend(fontsize=8)
        ax.set(title=title, xlabel="Commitment weight beta", ylabel="Fraction")
        ax.set_xscale("log", base=2)
        ax.set_xticks(config["betas"], [str(value) for value in config["betas"]])
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(directory / "beta_analysis.png", dpi=180)
    plt.close(fig)
    lines = ["# Commitment β 实验分析", "", f"RQ-VAE 完成 {sum(row['rqvae_complete'] for row in rows)}/{group_count}；TIGER 完成 {sum(row['tiger_complete'] for row in rows)}/{group_count}；验证召回完成 {sum('val_Recall@50' in row for row in rows)}/{group_count}。", "",
             "所有非空指标来自真实运行；空值代表尚未运行或按协议未评估。图中的 Recall/NDCG 均为验证集指标。", "",
             "## 统计与数据协议", "", "固定 seed、数据、初始化方法、训练预算、模型结构及 Beam Search 参数，各组只改变 β。RQ-VAE 每组按自身总训练损失选择 checkpoint，保持原有训练逻辑；不同 β 的总损失数值不可直接比较。TIGER 按验证交叉熵选择 checkpoint，β 按验证 Recall@50、NDCG@50、较小 β 顺序选择。测试集仅对最终选中组运行一次。", "",
             "沿用原有 leave-two-out：train 为前 n−2 次交互，val 为倒数第二次，test 为最后一次。验证历史仅含 train；测试历史含 train+val，过滤对应历史物品。保留原有重复交互目标处理方式，即目标若已在历史出现，过滤后可能无法命中。", "",
             "RQ-VAE 使用全目录的固定文本语义向量，不使用验证/测试交互标签。这沿用原项目的全目录（transductive）设定，前提是商品元数据在推荐时可用；不等价于严格按时间隔离的新商品泛化实验。TIGER 训练仅使用 train 样本，val 用于 checkpoint 与 β 选择，test 标签不参与选参。", "",
             "Usage = 每层使用码字数 / 码本大小；Perplexity = exp(−Σ p log p)，p 为全目录物品编码的经验频率；Collision rate = (N−唯一 SID 数)/N；另报告碰撞组内物品占比。Reconstruction MSE 按所有物品和 384 个维度平均。Recall/NDCG 沿用单目标评估，确保全部用户被纳入分母。", "", "## 当前结果", ""]
    for row in rows:
        if row["rqvae_complete"]:
            usage = ", ".join(f"{row[f'usage_layer_{i + 1}']:.2%}" for i in range(layers))
            lines.append(f"- β={row['beta']:g}：usage=[{usage}]，碰撞率={row['collision_rate']:.2%}，重建 MSE={row['reconstruction_mse']:.8f}。")
    if all(row["rqvae_complete"] for row in rows):
        minimum_collision = min(rows, key=lambda row: row["collision_rate"])
        minimum_mse = min(rows, key=lambda row: row["reconstruction_mse"])
        maximum_usage = max(rows, key=lambda row: np.mean([row[f"usage_layer_{i + 1}"] for i in range(layers)]))
        collision_changes = np.diff([row["collision_rate"] for row in rows])
        trend = "随 β 单调不增" if np.all(collision_changes <= 0) else "随 β 单调不减" if np.all(collision_changes >= 0) else "随 β 呈非单调变化"
        lines += ["", f"量化阶段观察：碰撞率最低为 β={minimum_collision['beta']:g}（{minimum_collision['collision_rate']:.2%}）；平均码本使用率最高为 β={maximum_usage['beta']:g}；重建 MSE 最低为 β={minimum_mse['beta']:g}。碰撞率{trend}。这些最优量化指标不能替代验证召回来选择 β。"]
    if any("val_Recall@50" in row for row in rows):
        lines += ["", "各组验证集指标（百分比，每组 8,317 名用户）：", "", "| β | Recall@10 | Recall@20 | Recall@50 | NDCG@10 | NDCG@20 | NDCG@50 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if "val_Recall@50" in row:
                values = [f"{100 * row[f'val_{metric}@{k}']:.4f}%" for metric in ("Recall", "NDCG") for k in (10, 20, 50)]
                lines.append(f"| {row['beta']:g} | " + " | ".join(values) + " |")
    if (directory / "selection.json").exists():
        selection = read(directory / "selection.json")
        lines += ["", f"验证集选择最优 β={selection['beta']:g}；验证 Recall@50={selection['validation_metrics']['Recall@50']:.6f}，NDCG@50={selection['validation_metrics']['NDCG@50']:.6f}。"]
        best = next(row for row in rows if row["beta"] == selection["beta"])
        if "test_Recall@50" in best:
            label = "历史测试" if validation_only else "最终测试"
            lines += [f"{label} Recall@50={best['test_Recall@50']:.6f}，NDCG@50={best['test_NDCG@50']:.6f}；全部 K 值见 CSV。"]
        else: lines += ["本轮不新增测试评估。" if validation_only else "最终测试评估尚未完成。"]
    else: lines += ["", "验证召回尚未全部完成，不能确定最优 β，也不能对召回效果作结论。"]
    lines += ["", "## 相关性与解释", ""]
    complete = [row for row in rows if "val_Recall@50" in row]
    if len(complete) == group_count:
        lowest_collision = min(complete, key=lambda row: row["collision_rate"])
        highest_recall = max(complete, key=lambda row: row["val_Recall@50"])
        highest_usage = max(complete, key=lambda row: np.mean([row[f"usage_layer_{i + 1}"] for i in range(layers)]))
        lines += [f"验证 Recall@50 最高为 β={highest_recall['beta']:g}，碰撞率最低为 β={lowest_collision['beta']:g}，平均码本使用率最高为 β={highest_usage['beta']:g}；应按预先规定的验证召回指标选参。", ""]
        for key in ["collision_rate"] + [f"usage_layer_{i + 1}" for i in range(layers)]:
            for target in ("val_Recall@50", "val_NDCG@50"):
                x, y = [row[key] for row in complete], [row[target] for row in complete]
                pearson, spearman = correlation(x, y), correlation(x, y, True)
                lines.append(f"- {key} 与 {target}：Pearson={pearson:.4f}，Spearman={spearman:.4f}。" if pearson is not None and spearman is not None else f"- {key} 与 {target}：常量指标，相关系数未定义。")
        if (directory / "selection.json").exists():
            best = next(row for row in rows if row["beta"] == read(directory / "selection.json")["beta"])
            lines += ["", f"选中组碰撞率={best['collision_rate']:.2%}，各层平均使用率={np.mean([best[f'usage_layer_{i + 1}'] for i in range(layers)]):.2%}。这描述了该组的量化与召回表现，不能单独证明码本使用率或碰撞率导致召回变化。"]
    else: lines += ["验证集各组结果未齐，不计算不完整的召回相关性。"]
    lines += ["", "机制假设（并非运行结论）：较大 β 约束编码器靠近码字，可能改善量化一致性，也可能牺牲重建或降低区分度；较小 β 可能增加编码器与码本失配。碰撞减少可能提升物品区分度，但语义可预测性、无效 SID 和碰撞展开排序同样影响召回。", "", "有限个 β、单一随机种子，相关性只能作描述，不代表因果或统计显著性。未运行的阶段须完成后重新生成分析。", ""]
    if validation_only:
        lines = [line.replace("测试集仅对最终选中组运行一次。", "本轮仅比较验证集，不新增测试评估。") for line in lines]
        lines += ["本轮只扩展验证集搜索，不新增测试评估。β=2 的测试指标是上一轮已查看的历史结果，不参与扩展选参，也不能视为本轮从未查看过的最终测试。", ""]
    (directory / "beta_analysis.md").write_text("\n".join(lines))
    print(f"analysis saved: {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    analyze(parser.parse_args().output_dir)
