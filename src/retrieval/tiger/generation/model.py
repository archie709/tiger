import torch
from torch import nn


class SIDTokenizer:
    def __init__(self, codebook_sizes=(256, 256, 256)):
        self.codebook_sizes = tuple(codebook_sizes)
        if not self.codebook_sizes or any(size <= 0 for size in self.codebook_sizes): raise ValueError("codebook_sizes must contain positive integers")
        self.offsets = tuple(sum(self.codebook_sizes[:layer]) for layer in range(len(self.codebook_sizes)))
        self.pad_token_id = sum(self.codebook_sizes)
        self.bos_token_id = self.pad_token_id + 1
        self.sep_token_id = self.pad_token_id + 2
        self.vocab_size = self.pad_token_id + 3

    @property
    def sid_length(self):
        return len(self.codebook_sizes)

    def encode_sid(self, sid):
        if not isinstance(sid, list) or len(sid) != self.sid_length: raise ValueError(f"Expected SID of length {self.sid_length}, got {sid}")
        tokens = []
        for layer, code in enumerate(sid):
            if not isinstance(code, int) or not 0 <= code < self.codebook_sizes[layer]: raise ValueError(f"Invalid layer {layer + 1} code: {code}")
            tokens.append(self.offsets[layer] + code)
        return tokens

    def decode_sid(self, tokens):
        if len(tokens) != self.sid_length: raise ValueError(f"Expected {self.sid_length} SID tokens, got {len(tokens)}")
        sid = []
        for layer, token in enumerate(tokens):
            code = token - self.offsets[layer]
            if not 0 <= code < self.codebook_sizes[layer]: raise ValueError(f"Token {token} does not belong to layer {layer + 1}")
            sid.append(code)
        return sid

    def encode_history(self, history_sids):
        tokens = [self.bos_token_id]
        for sid in history_sids: tokens.extend(self.encode_sid(sid) + [self.sep_token_id])
        return tokens

    def layer_token_range(self, layer):
        if not 0 <= layer < self.sid_length: raise IndexError(f"Invalid SID layer: {layer}")
        return range(self.offsets[layer], self.offsets[layer] + self.codebook_sizes[layer])

    def config(self):
        return {"codebook_sizes": list(self.codebook_sizes), "offsets": list(self.offsets), "pad_token_id": self.pad_token_id, "bos_token_id": self.bos_token_id, "sep_token_id": self.sep_token_id, "vocab_size": self.vocab_size}


class TigerTransformer(nn.Module):
    def __init__(self, vocab_size, max_seq_len, pad_token_id, hidden_dim=128, num_layers=3, num_heads=4, ffn_dim=512, dropout=0.1):
        super().__init__()
        if hidden_dim % num_heads != 0: raise ValueError("hidden_dim must be divisible by num_heads")
        self.max_seq_len = max_seq_len
        self.model_config = {"vocab_size": vocab_size, "max_seq_len": max_seq_len, "pad_token_id": pad_token_id, "hidden_dim": hidden_dim, "num_layers": num_layers, "num_heads": num_heads, "ffn_dim": ffn_dim, "dropout": dropout}
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(hidden_dim, num_heads, ffn_dim, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_seq_len: raise ValueError(f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}")
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        hidden = self.dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device), diagonal=1)
        padding_mask = ~attention_mask.bool() if attention_mask is not None else None
        hidden = self.transformer(hidden, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.output_head(hidden)
