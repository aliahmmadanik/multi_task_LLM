# data/tokenizer.py
import tiktoken
import json
import os
from typing import List, Dict, Any, Optional

class CustomTokenizer:
    """Custom tokenizer using tiktoken with special tokens for multi-task learning"""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.encoding = tiktoken.encoding_for_model(model_name)
        
        # Special tokens for different tasks
        self.special_tokens = {
            "<|math|>": 100001,
            "<|code|>": 100002, 
            "<|general|>": 100003,
            "<|conversation|>": 100004,
            "<|summarization|>": 100005,
            "<|endoftext|>": 100006,
            "<|startoftext|>": 100007,
        }
        
        # Reverse mapping
        self.id_to_token = {v: k for k, v in self.special_tokens.items()}
        
        # Update vocabulary size
        self.vocab_size = self.encoding.n_vocab + len(self.special_tokens)
    
    def encode(self, text: str, task_type: str = "general") -> List[int]:
        """Encode text with task-specific prefix"""
        # Add task-specific token
        task_token = f"<|{task_type}|>"
        if task_token in self.special_tokens:
            prefix_ids = [self.special_tokens[task_token]]
        else:
            prefix_ids = [self.special_tokens["<|general|>"]]
        
        # Add start token
        prefix_ids.append(self.special_tokens["<|startoftext|>"])
        
        # Encode main text
        text_ids = self.encoding.encode(text)
        
        # Add end token
        suffix_ids = [self.special_tokens["<|endoftext|>"]]
        
        return prefix_ids + text_ids + suffix_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text"""
        # Filter out special tokens for decoding
        filtered_ids = []
        for token_id in token_ids:
            if token_id not in self.id_to_token:
                filtered_ids.append(token_id)
        
        try:
            return self.encoding.decode(filtered_ids)
        except:
            return ""
    
    def tokenize_dataset(self, dataset, max_length: int = 2048):
        """Tokenize entire dataset"""
        def tokenize_function(examples):
            input_ids = []
            attention_masks = []
            task_types = []
            
            for text, task_type in zip(examples['text'], examples['task_type']):
                # Tokenize with task prefix
                tokens = self.encode(text, task_type)
                
                # Truncate or pad to max_length
                if len(tokens) > max_length:
                    tokens = tokens[:max_length]
                
                # Create attention mask
                attention_mask = [1] * len(tokens)
                
                # Pad if necessary
                while len(tokens) < max_length:
                    tokens.append(0)  # Padding token
                    attention_mask.append(0)
                
                input_ids.append(tokens)
                attention_masks.append(attention_mask)
                task_types.append(task_type)
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_masks,
                'task_type': task_types
            }
        
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'task_type'])
        return tokenized_dataset
    
    def save(self, save_path: str):
        """Save tokenizer configuration"""
        config = {
            'special_tokens': self.special_tokens,
            'vocab_size': self.vocab_size
        }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def load(cls, load_path: str):
        """Load tokenizer configuration"""
        with open(load_path, 'r') as f:
            config = json.load(f)
        
        tokenizer = cls()
        tokenizer.special_tokens = config['special_tokens']
        tokenizer.vocab_size = config['vocab_size']
        tokenizer.id_to_token = {v: k for k, v in tokenizer.special_tokens.items()}
        
        return tokenizer
