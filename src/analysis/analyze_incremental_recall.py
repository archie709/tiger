import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CSV_FIELDS = ["k", "user_id", "test_item", "tiger_hit", "itemcf_hit", "twotower_hit", "tiger_itemcf_overlap", "tiger_twotower_overlap", "tiger_only_vs_itemcf", "tiger_only_vs_twotower"]


def load_json(path):
    with path.open("r", encoding="utf-8") as f: return json.load(f)


def sorted_users(users):
    return sorted(users, key=lambda user: int(user) if user.isdigit() else user)


def validate_inputs(tiger, itemcf, twotower, test, ks):
    users = set(tiger)
    for name, data in (("ItemCF", itemcf), ("Two-Tower", twotower), ("test", test)):
        missing = users - set(data)
        extra = set(data) - users
        if missing or extra: raise ValueError(f"{name} user mismatch: missing={len(missing)}, extra={len(extra)}")
    for user in users:
        if len(test[user]) != 1: raise ValueError(f"Expected one test item for user {user}, found {len(test[user])}")
        for name, predictions in (("TIGER", tiger[user]), ("ItemCF", itemcf[user]), ("Two-Tower", twotower[user])):
            if len(predictions) != len(set(predictions)): raise ValueError(f"Duplicate {name} candidates for user {user}")
    if not ks or any(k <= 0 for k in ks): raise ValueError("K values must be positive")
    return sorted_users(users)


def pair_metrics(user_rows, baseline):
    count = len(user_rows)
    baseline_key = f"{baseline}_hit"
    overlap_key = f"tiger_{baseline}_overlap"
    tiger_only_key = f"tiger_only_vs_{baseline}"
    baseline_only_key = f"{baseline}_only_vs_tiger"
    both_hit = sum(row["tiger_hit"] and row[baseline_key] for row in user_rows)
    tiger_only_hit = sum(row["tiger_hit"] and not row[baseline_key] for row in user_rows)
    baseline_only_hit = sum(not row["tiger_hit"] and row[baseline_key] for row in user_rows)
    neither_hit = count - both_hit - tiger_only_hit - baseline_only_hit
    total_overlap = sum(row[overlap_key] for row in user_rows)
    total_tiger_only = sum(row[tiger_only_key] for row in user_rows)
    total_baseline_only = sum(row[baseline_only_key] for row in user_rows)
    return {"candidate_overlap": {"total_intersection_size": total_overlap, "average_intersection_size": total_overlap / count, "overlap_rate": total_overlap / (count * user_rows[0]["k"])}, "unique_candidates": {"average_tiger_only": total_tiger_only / count, f"average_{baseline}_only": total_baseline_only / count}, "hit_decomposition": {"both_hit": both_hit, "tiger_only_hit": tiger_only_hit, f"{baseline}_only_hit": baseline_only_hit, "neither_hit": neither_hit}, "incremental_hits": tiger_only_hit, "incremental_recall": tiger_only_hit / count, "net_incremental_recall": (tiger_only_hit - baseline_only_hit) / count, "union_oracle_recall": (both_hit + tiger_only_hit + baseline_only_hit) / count}


def analyze_k(k, users, tiger, itemcf, twotower, test):
    rows = []
    for user in users:
        tiger_set = set(tiger[user][:k])
        itemcf_set = set(itemcf[user][:k])
        twotower_set = set(twotower[user][:k])
        test_item = test[user][0]
        rows.append({"k": k, "user_id": user, "test_item": test_item, "tiger_hit": int(test_item in tiger_set), "itemcf_hit": int(test_item in itemcf_set), "twotower_hit": int(test_item in twotower_set), "tiger_itemcf_overlap": len(tiger_set & itemcf_set), "tiger_twotower_overlap": len(tiger_set & twotower_set), "tiger_only_vs_itemcf": len(tiger_set - itemcf_set), "tiger_only_vs_twotower": len(tiger_set - twotower_set), "itemcf_only_vs_tiger": len(itemcf_set - tiger_set), "twotower_only_vs_tiger": len(twotower_set - tiger_set)})
    three_way_hits = sum(row["tiger_hit"] or row["itemcf_hit"] or row["twotower_hit"] for row in rows)
    return {"tiger_vs_itemcf": pair_metrics(rows, "itemcf"), "tiger_vs_twotower": pair_metrics(rows, "twotower"), "three_way_union": {"oracle_hits": three_way_hits, "oracle_recall": three_way_hits / len(rows)}}, rows


def print_summary(results):
    for k, comparisons in results.items():
        print(f"K={k}")
        for name, metrics in comparisons.items():
            if name == "three_way_union": continue
            hits = metrics["hit_decomposition"]
            baseline = "itemcf" if name.endswith("itemcf") else "twotower"
            print(f"  {name}: overlap_rate={metrics['candidate_overlap']['overlap_rate']:.6f} tiger_only_hits={hits['tiger_only_hit']} baseline_only_hits={hits[f'{baseline}_only_hit']} incremental_recall={metrics['incremental_recall']:.6f} net_incremental_recall={metrics['net_incremental_recall']:.6f} union_oracle_recall={metrics['union_oracle_recall']:.6f}")
        print(f"  tiger_itemcf_twotower_union: oracle_hits={comparisons['three_way_union']['oracle_hits']} oracle_recall={comparisons['three_way_union']['oracle_recall']:.6f}")


def analyze(args):
    tiger = load_json(args.tiger)
    itemcf = load_json(args.itemcf)
    twotower = load_json(args.twotower)
    test = load_json(args.test)
    users = validate_inputs(tiger, itemcf, twotower, test, args.ks)
    results = {}
    csv_rows = []
    for k in args.ks:
        results[str(k)], rows = analyze_k(k, users, tiger, itemcf, twotower, test)
        csv_rows.extend({field: row[field] for field in CSV_FIELDS} for row in rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump({"num_users": len(users), "ks": args.ks, "results": results}, f, ensure_ascii=False, indent=2)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print_summary(results)
    print(f"json={args.output}")
    print(f"csv={args.csv}")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze TIGER incremental and complementary recall against retrieval baselines.")
    parser.add_argument("--tiger",     type=Path, default=ROOT / "data/processed/tiger/tiger_v1_topk.json")
    parser.add_argument("--itemcf",    type=Path, default=ROOT / "data/processed/itemcf_topk.json")
    parser.add_argument("--twotower",  type=Path, default=ROOT / "data/processed/two_tower_v2_exact_train_items_topk.json")
    parser.add_argument("--test",      type=Path, default=ROOT / "data/processed/test.json")
    parser.add_argument("--ks",        type=int,  nargs="+", default=[10, 20, 50])
    parser.add_argument("--output",    type=Path, default=ROOT / "outputs/results/incremental_recall_analysis.json")
    parser.add_argument("--csv",       type=Path, default=ROOT / "outputs/results/incremental_recall_by_user.csv")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
