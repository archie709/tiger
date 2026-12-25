import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTowerV2(nn.Module):
    def __init__(self, num_users, num_items, num_categories, num_brands, title_vocab_size, embedding_dim, temperature, item_category_ids, item_brand_ids, item_title_ids):
        super().__init__()
        self.temperature = temperature
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.category_embedding = nn.Embedding(num_categories, embedding_dim)
        self.brand_embedding = nn.Embedding(num_brands, embedding_dim)
        self.title_embedding = nn.Embedding(title_vocab_size, embedding_dim, padding_idx=0)
        self.user_fusion = nn.Linear(embedding_dim * 2, embedding_dim)
        self.item_fusion = nn.Linear(embedding_dim * 4, embedding_dim)
        self.register_buffer("item_category_ids", item_category_ids, persistent=False)
        self.register_buffer("item_brand_ids", item_brand_ids, persistent=False)
        self.register_buffer("item_title_ids", item_title_ids, persistent=False)

    def encode_users(self, user_ids, history_ids, history_mask):
        user_vectors = self.user_embedding(user_ids)
        history_vectors = self.item_embedding(history_ids)
        history_vectors = (history_vectors * history_mask.unsqueeze(-1)).sum(dim=1) / history_mask.sum(dim=1, keepdim=True)
        return F.normalize(self.user_fusion(torch.cat([user_vectors, history_vectors], dim=-1)), p=2, dim=-1)

    def encode_items(self, item_ids):
        item_vectors = self.item_embedding(item_ids)
        category_vectors = self.category_embedding(self.item_category_ids[item_ids])
        brand_vectors = self.brand_embedding(self.item_brand_ids[item_ids])
        title_ids = self.item_title_ids[item_ids]
        title_mask = title_ids.ne(0).unsqueeze(-1)
        title_vectors = (self.title_embedding(title_ids) * title_mask).sum(dim=-2) / title_mask.sum(dim=-2)
        features = torch.cat([item_vectors, category_vectors, brand_vectors, title_vectors], dim=-1)
        return F.normalize(self.item_fusion(features), p=2, dim=-1)

    def forward(self, user_ids, history_ids, history_mask, item_ids):
        user_vectors = self.encode_users(user_ids, history_ids, history_mask)
        item_vectors = self.encode_items(item_ids)
        return torch.einsum("bd,bnd->bn", user_vectors, item_vectors) / self.temperature
