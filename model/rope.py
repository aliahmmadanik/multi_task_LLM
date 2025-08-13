# model/rope.py
import torch
import torch.nn as nn
import math
from typing import Tuple

class RoPEEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) implementation"""
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute rotation matrix
        self.register_buffer('cos_cached', None, persistent=False)
        self.register_buffer('sin_cached', None, persistent=False)
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        """Build rotation cache"""
        if seq_len > self.max_seq_len:
            self.max_seq_len = seq_len
        
        # Calculate rotation frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        t = torch.arange(seq_len).type_as(inv_freq)
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half of the features"""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors"""
        if seq_len is None:
            seq_len = q.shape[-2]
        
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        
        # Get cached cos/sin values
        cos = self.cos_cached[:seq_len, :]
        sin = self.sin_cached[:seq_len, :]
        
        # Apply rotation
        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin
        
        return q_rot, k_rot