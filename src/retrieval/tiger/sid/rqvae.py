import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualQuantizer(nn.Module):
    def __init__(self, latent_dim=64, num_codebooks=3, codebook_size=256, commitment_weight=0.25, usage_weight=0.01):
        super().__init__()
        codebook_sizes = [codebook_size] * num_codebooks if isinstance(codebook_size, int) else list(codebook_size)
        if len(codebook_sizes) != num_codebooks: raise ValueError("codebook_size must provide one size per codebook")
        self.num_codebooks = num_codebooks
        self.codebook_sizes = codebook_sizes
        self.codebook_size = max(codebook_sizes)
        self.commitment_weight = commitment_weight
        self.usage_weight = usage_weight
        self.codebooks = nn.Parameter(torch.empty(num_codebooks, self.codebook_size, latent_dim))
        for layer, size in enumerate(codebook_sizes): nn.init.uniform_(self.codebooks[layer], -1.0 / size, 1.0 / size)

    @staticmethod
    def distances(inputs, codebook):
        return inputs.square().sum(dim=1, keepdim=True) + codebook.square().sum(dim=1) - 2.0 * inputs @ codebook.T

    @torch.no_grad()
    def initialize_kmeans(self, latent, iterations=20):
        residual = latent
        for layer in range(self.num_codebooks):
            size = self.codebook_sizes[layer]
            codebook = self.codebooks[layer, :size]
            indices = torch.randperm(len(residual), device=residual.device)[:size]
            centroids = residual[indices].clone()
            for _ in range(iterations):
                assignments = self.distances(residual, centroids).argmin(dim=1)
                counts = torch.bincount(assignments, minlength=size)
                sums = torch.zeros_like(centroids).index_add_(0, assignments, residual)
                nonempty = counts > 0
                centroids[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
                empty = (~nonempty).nonzero(as_tuple=False).flatten()
                if len(empty): centroids[empty] = residual[torch.randint(len(residual), (len(empty),), device=residual.device)]
            assignments = self.distances(residual, centroids).argmin(dim=1)
            codebook.copy_(centroids)
            residual = residual - F.embedding(assignments, centroids)

    def get_codes(self, latent):
        residual = latent
        codes = []
        quantized_vectors = []
        for layer in range(self.num_codebooks):
            codebook = self.codebooks[layer, :self.codebook_sizes[layer]]
            code_ids = self.distances(residual, codebook).argmin(dim=1)
            quantized = F.embedding(code_ids, codebook)
            codes.append(code_ids)
            quantized_vectors.append(quantized)
            residual = residual - quantized
        return torch.stack(codes, dim=1), quantized_vectors

    def forward(self, latent):
        codes, quantized_vectors = self.get_codes(latent)
        residual = latent
        quantized_sum = torch.zeros_like(latent)
        quantization_loss = latent.new_tensor(0.0)
        usage_loss = latent.new_tensor(0.0)
        for layer, quantized in enumerate(quantized_vectors):
            size = self.codebook_sizes[layer]
            codebook = self.codebooks[layer, :size]
            quantization_loss = quantization_loss + F.mse_loss(quantized, residual.detach()) + self.commitment_weight * F.mse_loss(residual, quantized.detach())
            distances = self.distances(residual, codebook)
            scale = distances.detach().mean().clamp_min(1e-6)
            probabilities = F.softmax(-distances / scale, dim=1).mean(dim=0)
            usage_loss = usage_loss + (probabilities * (probabilities * size + 1e-10).log()).sum()
            quantized_sum = quantized_sum + quantized
            residual = residual - quantized.detach()
        quantization_loss = quantization_loss / self.num_codebooks
        usage_loss = usage_loss / self.num_codebooks
        straight_through = latent + (quantized_sum - latent).detach()
        return straight_through, codes, quantization_loss, usage_loss


class RQVAE(nn.Module):
    def __init__(self, input_dim=384, latent_dim=64, num_codebooks=3, codebook_size=256, commitment_weight=0.25, usage_weight=0.01):
        super().__init__()
        hidden_dim = max(latent_dim * 2, 128)
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_codebooks = num_codebooks
        self.codebook_sizes = [codebook_size] * num_codebooks if isinstance(codebook_size, int) else list(codebook_size)
        self.codebook_size = max(self.codebook_sizes)
        self.usage_weight = usage_weight
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.quantizer = ResidualQuantizer(latent_dim, num_codebooks, codebook_size, commitment_weight, usage_weight)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))

    def encode(self, inputs):
        return self.encoder(inputs)

    def encode_codes(self, inputs):
        codes, _ = self.quantizer.get_codes(self.encode(inputs))
        return codes

    def forward(self, inputs):
        quantized, codes, quantization_loss, usage_loss = self.quantizer(self.encode(inputs))
        reconstruction = self.decoder(quantized)
        reconstruction_loss = F.mse_loss(reconstruction, inputs)
        total_loss = reconstruction_loss + quantization_loss + self.usage_weight * usage_loss
        return reconstruction, codes, total_loss, reconstruction_loss, quantization_loss, usage_loss
