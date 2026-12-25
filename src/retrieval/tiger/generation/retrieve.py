import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from .model import SIDTokenizer, TigerTransformer
except ImportError:
    from model import SIDTokenizer, TigerTransformer


ROOT = Path(__file__).resolve().parents[4]


def load_json(path):
    with path.open("r", encoding="utf-8") as f: return json.load(f)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    tokenizer = SIDTokenizer(checkpoint["tokenizer_config"]["codebook_sizes"])
    for key, value in tokenizer.config().items():
        if checkpoint["tokenizer_config"].get(key) != value: raise ValueError(f"Checkpoint tokenizer mismatch for {key}")
    model = TigerTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), tokenizer, checkpoint


def build_sid_index(item_sids, tokenizer):
    sid_to_items = defaultdict(list)
    for item_id, sid in item_sids.items():
        tokenizer.encode_sid(sid)
        sid_to_items[tuple(sid)].append(int(item_id))
    for items in sid_to_items.values(): items.sort()
    return dict(sid_to_items)


def next_log_probs(model, input_ids, attention_mask, lengths, allowed_tokens, device, batch_size):
    outputs = []
    allowed = torch.tensor(allowed_tokens, dtype=torch.long, device=device)
    for start in range(0, len(input_ids), batch_size):
        ids = input_ids[start:start + batch_size].to(device)
        mask = attention_mask[start:start + batch_size].to(device)
        row_lengths = lengths[start:start + batch_size].to(device)
        logits = model(ids, mask)
        last_logits = logits[torch.arange(len(ids), device=device), row_lengths - 1]
        outputs.append(F.log_softmax(last_logits.index_select(1, allowed), dim=-1).cpu())
    return torch.cat(outputs)


def beam_search_batch(model, tokenizer, histories, beam_size, device, batch_size):
    user_count = len(histories)
    generated = torch.empty((user_count, 1, 0), dtype=torch.long)
    scores = torch.zeros((user_count, 1))
    for layer in range(tokenizer.sid_length):
        beams = generated.size(1)
        lengths = torch.tensor([len(history) + layer for history in histories for _ in range(beams)])
        max_length = int(lengths.max())
        input_ids = torch.full((user_count * beams, max_length), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((user_count * beams, max_length), dtype=torch.bool)
        for user, history in enumerate(histories):
            history_length = len(history)
            for beam in range(beams):
                row = user * beams + beam
                input_ids[row, :history_length] = torch.tensor(history)
                if layer: input_ids[row, history_length:history_length + layer] = generated[user, beam]
                attention_mask[row, :history_length + layer] = True
        allowed_tokens = list(tokenizer.layer_token_range(layer))
        log_probs = next_log_probs(model, input_ids, attention_mask, lengths, allowed_tokens, device, batch_size)
        candidate_scores = scores.unsqueeze(-1) + log_probs.reshape(user_count, beams, -1)
        next_beams = min(beam_size, beams * len(allowed_tokens))
        scores, indices = candidate_scores.flatten(1).topk(next_beams, dim=1)
        parents = indices // len(allowed_tokens)
        token_indices = indices % len(allowed_tokens)
        generated = generated.gather(1, parents.unsqueeze(-1).expand(-1, -1, layer))
        chosen = torch.tensor(allowed_tokens)[token_indices].unsqueeze(-1)
        generated = torch.cat((generated, chosen), dim=-1)
    sids = [[[token - tokenizer.offsets[layer] for layer, token in enumerate(tokens)] for tokens in user_tokens.tolist()] for user_tokens in generated]
    return sids, scores.tolist()


def rank_items(sids, scores, sid_to_items, seen_items, topk):
    candidates = []
    valid_sids = 0
    collision_sids = 0
    collision_extra_items = 0
    for sid, score in zip(sids, scores):
        items = sid_to_items.get(tuple(sid))
        if not items: continue
        valid_sids += 1
        if len(items) > 1:
            collision_sids += 1
            collision_extra_items += len(items) - 1
        candidates.extend((score, item_id) for item_id in items if item_id not in seen_items)
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    return [item_id for _, item_id in candidates[:topk]], {"generated_sids": len(sids), "valid_sids": valid_sids, "collision_sids": collision_sids, "collision_extra_items": collision_extra_items}


def run_search_round(indices, rows, histories, beam_size, model, tokenizer, sid_to_items, seen_items, args, device, predictions, search_stats):
    users_per_group = max(1, min(128, args.batch_size * 8 // beam_size))
    for start in range(0, len(indices), users_per_group):
        group = indices[start:start + users_per_group]
        group_sids, group_scores = beam_search_batch(model, tokenizer, [histories[index] for index in group], beam_size, device, args.batch_size)
        for index, sids, scores in zip(group, group_sids, group_scores):
            user_id = rows[index]["user_id"]
            predictions[user_id], search_stats[user_id] = rank_items(sids, scores, sid_to_items, seen_items[user_id], args.topk)


def retrieve(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, checkpoint = load_model(args.checkpoint, device)
    rows = load_json(args.test_data)
    item_sids = load_json(args.item_sids)
    train = load_json(args.train)
    history_extra = load_json(args.history_extra) if args.history_extra else None
    seen_items = {user: {int(item_id) for item_id in items} for user, items in train.items()}
    if history_extra:
        for user, items in history_extra.items(): seen_items[user].update(map(int, items))
    sid_to_items = build_sid_index(item_sids, tokenizer)
    max_history_items = (model.max_seq_len - tokenizer.sid_length) // (tokenizer.sid_length + 1)
    histories = []
    truncated_users = 0
    for row in rows:
        if row["user_id"] not in train: raise KeyError(f"Missing train history for user {row['user_id']}")
        history_sids = row["history_sids"]
        if len(history_sids) > max_history_items:
            history_sids = history_sids[-max_history_items:]
            truncated_users += 1
        histories.append(tokenizer.encode_history(history_sids))

    predictions = {}
    search_stats = {}
    pending = list(range(len(rows)))
    beam_size = args.beam_size
    with torch.no_grad():
        while pending:
            print(f"beam_size={beam_size} users={len(pending)}", flush=True)
            run_search_round(pending, rows, histories, beam_size, model, tokenizer, sid_to_items, seen_items, args, device, predictions, search_stats)
            pending = [index for index in pending if len(predictions[rows[index]["user_id"]]) < args.topk]
            if not pending or beam_size >= args.max_beam_size: break
            beam_size = min(beam_size * 2, args.max_beam_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f: json.dump(predictions, f, ensure_ascii=False)
    generated_sids = sum(stats["generated_sids"] for stats in search_stats.values())
    valid_sids = sum(stats["valid_sids"] for stats in search_stats.values())
    candidate_counts = [len(items) for items in predictions.values()]
    stats = {"users": len(rows), "device": str(device), "checkpoint_epoch": checkpoint["epoch"], "beam_size": args.beam_size, "max_beam_size_used": beam_size, "topk": args.topk, "valid_sid_ratio": valid_sids / generated_sids, "invalid_sid_ratio": 1.0 - valid_sids / generated_sids, "collision_sids_expanded": sum(stats["collision_sids"] for stats in search_stats.values()), "collision_extra_items": sum(stats["collision_extra_items"] for stats in search_stats.values()), "average_final_candidates": sum(candidate_counts) / len(candidate_counts), "users_below_topk": sum(count < args.topk for count in candidate_counts), "truncated_history_users": truncated_users, "output": str(args.output)}
    print(json.dumps(stats, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Retrieve TopK items with constrained TIGER SID beam search.")
    parser.add_argument("--test-data",    type=Path, default=ROOT / "data/processed/tiger/generation_test.json")
    parser.add_argument("--item-sids",    type=Path, default=ROOT / "data/processed/tiger/item_sids.json")
    parser.add_argument("--train",        type=Path, default=ROOT / "data/processed/train.json")
    parser.add_argument("--history-extra", type=Path)
    parser.add_argument("--checkpoint",   type=Path, default=ROOT / "checkpoints/tiger_transformer_v1_best.pt")
    parser.add_argument("--output",       type=Path, default=ROOT / "data/processed/tiger/tiger_v1_topk.json")
    parser.add_argument("--beam-size",    type=int,  default=50)
    parser.add_argument("--max-beam-size", type=int, default=1600)
    parser.add_argument("--topk",         type=int,  default=50)
    parser.add_argument("--batch-size",   type=int,  default=512)
    return parser.parse_args()


if __name__ == "__main__":
    retrieve(parse_args())
