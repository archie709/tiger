import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

    def encode_users(self, user_ids):
        return F.normalize(self.user_embedding(user_ids), p=2, dim=-1)

    def encode_items(self, item_ids):
        return F.normalize(self.item_embedding(item_ids), p=2, dim=-1)

    def forward(self, user_ids, item_ids):
        user_vectors = self.encode_users(user_ids)
        item_vectors = self.encode_items(item_ids)
        return torch.einsum("bd,bnd->bn", user_vectors, item_vectors)
