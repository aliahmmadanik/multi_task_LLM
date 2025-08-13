# model/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, Any
from model.rope import RoPEEmbedding
from model.moe import MoELayer
from model.configs import ModelConfig

class MultiHeadAttention(nn.Module):
    """Multi-head attention with RoPE"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Linear projections
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        
        # RoPE embedding
        self.rope = RoPEEmbedding(self.head_dim, config.max_position_embeddings)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout_prob)
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        q, k = self.rope(q, k, seq_len)
        
        # Concatenate with past key-value if provided (for generation)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        
        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        
        # Apply causal masking for autoregressive generation
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device), diagonal=1)
        causal_mask = causal_mask.bool()
        attn_scores.masked_fill_(causal_mask, float('-inf'))
        
        # Softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_probs, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, (k, v)

class TransformerBlock(nn.Module):
    """Transformer block with MoE FFN"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Self-attention
        self.attention = MultiHeadAttention(config)
        self.attn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        # MoE FFN
        self.moe = MoELayer(
            config.hidden_size,
            config.intermediate_size,
            config.num_experts,
            config.top_k
        )
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        
        # Self-attention with residual connection
        attn_output, present_key_value = self.attention(
            self.attn_norm(hidden_states),
            attention_mask,
            past_key_value
        )
        hidden_states = hidden_states + attn_output
        
        # MoE FFN
        moe_output, load_balancing_loss = self.moe(hidden_states)
        
        return moe_output, present_key_value, load_balancing_loss

class MultiTaskTransformer(nn.Module):
    """Multi-task transformer model with MoE and RoPE"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_dropout = nn.Dropout(config.dropout_prob)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        # Language modeling head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Task classification head
        self.task_classifier = nn.Linear(config.hidden_size, config.num_tasks)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[list] = None, labels: Optional[torch.Tensor] = None,
                task_labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.embed_dropout(hidden_states)
        
        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        # Convert attention mask to additive mask
        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        # Forward through transformer layers
        present_key_values = []
        total_load_balancing_loss = 0.0
        
        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values[i] if past_key_values else None
            
            hidden_states, present_key_value, load_balancing_loss = layer(
                hidden_states,
                extended_attention_mask,
                past_key_value
            )
            
            present_key_values.append(present_key_value)
            total_load_balancing_loss += load_balancing_loss
        
        # Final layer norm
        hidden_states = self.final_norm(hidden_states)
        
        # Language modeling logits
        lm_logits = self.lm_head(hidden_states)
        
        # Task classification (use first token representation)
        task_logits = self.task_classifier(hidden_states[:, 0, :])
        
        # Calculate losses
        outputs = {
            'logits': lm_logits,
            'task_logits': task_logits,
            'past_key_values': present_key_values,
            'load_balancing_loss': total_load_balancing_loss / len(self.layers)
        }
        
        if labels is not None:
            # Language modeling loss
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )
            outputs['lm_loss'] = lm_loss
        
        if task_labels is not None:
            # Task classification loss
            task_loss = F.cross_entropy(task_logits, task_labels)
            outputs['task_loss'] = task_loss
        
        return outputs
    
    def generate(self, input_ids: torch.Tensor, max_length: int = 100, 
                temperature: float = 1.0, top_p: float = 0.9) -> torch.Tensor:
        """Generate text autoregressively"""
        self.eval()
        
        with torch.no_grad():
            batch_size = input_ids.shape[0]
            past_key_values = None
            
            for _ in range(max_length):
                # Forward pass
                outputs = self.forward(input_ids, past_key_values=past_key_values)
                
                # Get next token logits
                next_token_logits = outputs['logits'][:, -1, :] / temperature
                
                # Apply top-p sampling
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits.scatter_(1, indices_to_remove, float('-inf'))
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                
                # Update past key values for efficiency
                past_key_values = outputs['past_key_values']
                
                # Check for end of text token
                if (next_token == 100006).all():  # <|endoftext|> token
                    break
        
        return input_ids
    
    def get_num_params(self) -> int:
        """Get number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def save_pretrained(self, save_directory: str):
        """Save model"""
        import os
        import json
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        
        # Save config
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
    
    @classmethod
    def from_pretrained(cls, load_directory: str):
        """Load model"""
        import os
        import json
        
        # Load config
        with open(os.path.join(load_directory, "config.json"), "r") as f:
            config_dict = json.load(f)
        
        config = ModelConfig(**config_dict)
        
        # Create model
        model = cls(config)
        
        # Load weights
        state_dict = torch.load(os.path.join(load_directory, "pytorch_model.bin"), map_location="cpu")
        model.load_state_dict(state_dict)
        
        return model
