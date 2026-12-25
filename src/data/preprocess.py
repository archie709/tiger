import argparse
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def count_entities(conn):
    interactions, users, items = conn.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT reviewer_id), COUNT(DISTINCT asin)
        FROM interactions
        """
    ).fetchone()
    return users, items, interactions


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def preprocess(reviews_path, metadata_path, output_dir, core=5):
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_items = set()
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            metadata_items.add(json.loads(line)["asin"])

    db_path = output_dir / ".preprocess.sqlite3"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute(
        """
        CREATE TABLE interactions (
            reviewer_id TEXT NOT NULL,
            asin TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            PRIMARY KEY (reviewer_id, asin)
        ) WITHOUT ROWID
        """
    )

    insert_sql = """
        INSERT INTO interactions VALUES (?, ?, ?)
        ON CONFLICT(reviewer_id, asin) DO UPDATE SET timestamp = excluded.timestamp
        WHERE excluded.timestamp > interactions.timestamp
    """
    batch = []
    with reviews_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["asin"] not in metadata_items:
                continue
            batch.append((record["reviewerID"], record["asin"], record["unixReviewTime"]))
            if len(batch) == 10_000:
                conn.executemany(insert_sql, batch)
                batch.clear()
        conn.executemany(insert_sql, batch)
    conn.commit()
    metadata_items.clear()

    users_before, items_before, interactions_before = count_entities(conn)
    conn.execute("CREATE INDEX idx_interactions_asin ON interactions (asin)")

    iterations = 0
    while True:
        removed_users = conn.execute(
            """
            DELETE FROM interactions
            WHERE reviewer_id IN (
                SELECT reviewer_id FROM interactions
                GROUP BY reviewer_id HAVING COUNT(*) < ?
            )
            """,
            (core,),
        ).rowcount
        removed_items = conn.execute(
            """
            DELETE FROM interactions
            WHERE asin IN (
                SELECT asin FROM interactions
                GROUP BY asin HAVING COUNT(*) < ?
            )
            """,
            (core,),
        ).rowcount
        conn.commit()
        iterations += 1
        if removed_users == 0 and removed_items == 0:
            break

    user2id = {
        reviewer_id: user_id
        for user_id, (reviewer_id,) in enumerate(
            conn.execute("SELECT DISTINCT reviewer_id FROM interactions ORDER BY reviewer_id")
        )
    }
    item2id = {
        asin: item_id
        for item_id, (asin,) in enumerate(
            conn.execute("SELECT DISTINCT asin FROM interactions ORDER BY asin")
        )
    }

    sequences = {}
    for reviewer_id, asin in conn.execute(
        """
        SELECT reviewer_id, asin FROM interactions
        ORDER BY reviewer_id, timestamp, asin
        """
    ):
        sequences.setdefault(str(user2id[reviewer_id]), []).append(item2id[asin])

    lengths = [len(sequence) for sequence in sequences.values()]
    users_after = len(user2id)
    items_after = len(item2id)
    interactions_after = sum(lengths)
    stats = {
        "core": core,
        "core_filter_iterations": iterations,
        "num_users_before": users_before,
        "num_items_before": items_before,
        "num_interactions_before": interactions_before,
        "num_users_after": users_after,
        "num_items_after": items_after,
        "num_interactions_after": interactions_after,
        "avg_sequence_length": interactions_after / users_after if users_after else 0,
        "min_sequence_length": min(lengths, default=0),
        "max_sequence_length": max(lengths, default=0),
    }

    write_json(output_dir / "user_sequences.json", sequences)
    write_json(output_dir / "user2id.json", user2id)
    write_json(output_dir / "item2id.json", item2id)
    write_json(output_dir / "stats.json", stats)

    conn.close()
    db_path.unlink()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess Amazon review data.")
    parser.add_argument("--reviews", type=Path, default=ROOT / "data/raw/Industrial_and_Scientific.json")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/raw/meta_Industrial_and_Scientific.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--core", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess(args.reviews, args.metadata, args.output_dir, args.core)
