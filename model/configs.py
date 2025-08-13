# model/configs.py
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class ModelConfig:
    """Configuration for different model sizes"""
    
    # Model architecture
    vocab_size: int = 100008  # Base tiktoken vocab + special tokens
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 2048
    
    # MoE parameters
    num_experts: int = 8
    expert_capacity: int = 32
    top_k: int = 2
    
    # Training parameters
    dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-5
    
    # Task-specific parameters
    num_tasks: int = 5
    
    @classmethod
    def get_1b_config(cls) -> 'ModelConfig':
        """1B parameter model configuration"""
        return cls(
            hidden_size=1024,
            num_layers=24,
            num_heads=16,
            intermediate_size=4096,
            num_experts=4,
        )
    
    @classmethod
    def get_3b_config(cls) -> 'ModelConfig':
        """3B parameter model configuration"""
        return cls(
            hidden_size=2048,
            num_layers=24,
            num_heads=32,
            intermediate_size=8192,
            num_experts=8,
        )
    
    @classmethod
    def get_7b_config(cls) -> 'ModelConfig':
        """7B parameter model configuration"""
        return cls(
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            intermediate_size=11008,
            num_experts=8,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }