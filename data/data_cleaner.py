# data/data_cleaner.py
import re
import string
from typing import List, Dict, Any
from datasets import Dataset
import html

class DataCleaner:
    """Clean and preprocess text data for training"""
    
    def __init__(self, min_length: int = 10, max_length: int = 8192):
        self.min_length = min_length
        self.max_length = max_length
    
    def clean_text(self, text: str) -> str:
        """Clean individual text samples"""
        if not isinstance(text, str):
            return ""
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        # Remove URLs (optional, might want to keep some)
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Clean up extra spaces
        text = text.strip()
        
        return text
    
    def filter_examples(self, examples: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """Filter examples based on quality criteria"""
        filtered_texts = []
        filtered_task_types = []
        filtered_categories = []
        
        for i, text in enumerate(examples['text']):
            cleaned_text = self.clean_text(text)
            
            # Length filtering
            if len(cleaned_text) < self.min_length or len(cleaned_text) > self.max_length:
                continue
            
            # Quality filtering
            if self._is_high_quality(cleaned_text):
                filtered_texts.append(cleaned_text)
                filtered_task_types.append(examples['task_type'][i])
                filtered_categories.append(examples['category'][i])
        
        return {
            'text': filtered_texts,
            'task_type': filtered_task_types,
            'category': filtered_categories
        }
    
    def _is_high_quality(self, text: str) -> bool:
        """Check if text meets quality standards"""
        # Check for minimum word count
        word_count = len(text.split())
        if word_count < 3:
            return False
        
        # Check for reasonable character distribution
        alpha_ratio = sum(c.isalpha() for c in text) / len(text)
        if alpha_ratio < 0.3:  # At least 30% alphabetic characters
            return False
        
        # Check for excessive repetition
        words = text.split()
        if len(set(words)) / len(words) < 0.3:  # At least 30% unique words
            return False
        
        return True
    
    def clean_dataset(self, dataset: Dataset) -> Dataset:
        """Clean entire dataset"""
        print("Cleaning dataset...")
        
        # Apply cleaning and filtering
        cleaned_dataset = dataset.map(
            self.filter_examples,
            batched=True,
            batch_size=1000,
            remove_columns=dataset.column_names
        )
        
        # Remove empty examples
        cleaned_dataset = cleaned_dataset.filter(lambda x: len(x['text']) > 0)
        
        print(f"Cleaned dataset: {len(cleaned_dataset)} examples remaining")
        return cleaned_dataset