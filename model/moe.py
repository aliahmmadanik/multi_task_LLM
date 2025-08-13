# model/moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class MoELayer(nn.Module):
    """Mixture of Experts Layer"""
    
    def __init__(self, hidden_size: int, intermediate_size: int, num_experts: int = 8, 
                 top_k: int = 2, expert_capacity: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_capacity = expert_capacity
        
        # Router/Gate network
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        
        # Expert networks
        self.experts = nn.ModuleList([
            self._create_expert() for _ in range(num_experts)
        ])
        
        # Normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def _create_expert(self) -> nn.Module:
        """Create individual expert network"""
        return nn.Sequential(
            nn.Linear(self.hidden_size, self.intermediate_size),
            nn.GELU(),
            nn.Linear(self.intermediate_size, self.hidden_size)
        )
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through MoE layer"""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Flatten for routing
        hidden_flat = hidden_states.view(-1, hidden_size)
        
        # Router logits
        router_logits = self.gate(hidden_flat)
        
        # Get top-k experts
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        
        # Softmax over top-k
        top_k_probs = F.softmax(top_k_logits, dim=-1)
        
        # Initialize output
        output = torch.zeros_like(hidden_flat)
        
        # Process each expert
        for i in range(self.num_experts):
            # Find tokens assigned to this expert
            expert_mask = (top_k_indices == i).any(dim=-1)
            
            if expert_mask.any():
                # Get tokens for this expert
                expert_tokens = hidden_flat[expert_mask]
                
                # Apply expert
                expert_output = self.experts[i](expert_tokens)
                
                # Weight by router probability
                for j in range(self.top_k):
                    token_mask = (top_k_indices[:, j] == i)
                    weights = top_k_probs[:, j][token_mask].unsqueeze(-1)
                    output[token_mask] += expert_output[token_mask[expert_mask]] * weights
        
        # Reshape back
        output = output.view(batch_size, seq_len, hidden_size)
        
        # Residual connection and layer norm
        output = self.layer_norm(output + hidden_states)
        
        # Calculate load balancing loss
        router_probs = F.softmax(router_logits, dim=-1)
        expert_usage = router_probs.mean(dim=0)
        load_balancing_loss = self.num_experts * (expert_usage * torch.log(expert_usage + 1e-8)).sum()
        
        return output, load_balancing_loss