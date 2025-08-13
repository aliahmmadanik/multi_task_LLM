# data/dataset_downloader.py
import os
import requests
from datasets import load_dataset, concatenate_datasets, Dataset
from typing import List, Dict, Any
import json
from tqdm import tqdm

class DatasetDownloader:
    """Download and prepare multi-task datasets for training"""
    
    def __init__(self, data_dir: str = "./datasets"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def download_math_datasets(self) -> Dataset:
        """Download mathematical reasoning datasets"""
        print("Downloading math datasets...")
        
        # GSM8K for math word problems
        gsm8k = load_dataset("gsm8k", "main", split="train")
        
        # Format datasets consistently
        math_data = []
        
        # Process GSM8K
        for example in gsm8k:
            if isinstance(example, dict):
                math_data.append({
                    "text": f"Question: {example['question']}\nAnswer: {example['answer']}",
                    "task_type": "math",
                    "category": "word_problems"
                })

        # MATH dataset for competition mathematics
        try:
            math_dataset = load_dataset("hendrycks/competition_math", split="train")
            # Process MATH dataset
            for example in math_dataset:
                if isinstance(example, dict) and 'problem' in example and 'solution' in example:
                    math_data.append({
                        "text": f"Question: {example['problem']}\nAnswer: {example['solution']}",
                        "task_type": "math", 
                        "category": "competition_math"
                    })
        except Exception as e:
            print(f"Could not load hendrycks/competition_math: {e}. Falling back to meta-math/MetaMathQA.")
            # Fallback to a smaller math dataset
            try:
                math_dataset = load_dataset("meta-math/MetaMathQA", split="train")
                # Process MetaMathQA
                for example in math_dataset:
                    if isinstance(example, dict) and 'query' in example and 'response' in example:
                        math_data.append({
                            "text": f"Question: {example['query']}\nAnswer: {example['response']}",
                            "task_type": "math", 
                            "category": "meta_math_qa"
                        })
            except Exception as e2:
                print(f"Could not load meta-math/MetaMathQA: {e2}. No additional math data will be added.")

        return Dataset.from_list(math_data)
    
    def download_code_datasets(self) -> Dataset:
        """Download code generation datasets"""
        print("Downloading code datasets...")
        
        # CodeParrot for general code
        try:
            code_dataset = load_dataset("codeparrot/codeparrot-clean-train", split="train", streaming=True)
            code_data = []
            
            # Take first 50k examples to avoid memory issues
            for i, example in enumerate(tqdm(code_dataset, desc="Processing code data")):
                if i >= 50000:
                    break
                if isinstance(example, dict) and 'content' in example:
                    code_data.append({
                        "text": example["content"],
                        "task_type": "code",
                        "category": "general_programming"
                    })
        except Exception as e:
            print(f"Could not load codeparrot/codeparrot-clean-train: {e}. Using fallback data.")
            # Fallback to smaller code dataset
            code_data = [
                {
                    "text": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
                    "task_type": "code",
                    "category": "algorithms"
                }
            ] * 1000  # Placeholder data
        
        return Dataset.from_list(code_data)
    
    def download_general_datasets(self) -> Dataset:
        """Download general knowledge and conversation datasets"""
        print("Downloading general datasets...")
        
        # WikiText subset
        try:
            web_dataset = load_dataset("wikitext", "wikitext-103-v1", split="train", streaming=True)
            general_data = []
            
            # Take first 100k examples
            for i, example in enumerate(tqdm(web_dataset, desc="Processing web data")):
                if i >= 100000:
                    break
                if isinstance(example, dict) and 'text' in example:
                    general_data.append({
                        "text": example["text"],
                        "task_type": "general",
                        "category": "knowledge"
                    })
        except Exception as e:
            print(f"Could not load wikitext: {e}. No general data will be added.")
            # Fallback data
            general_data = []
            
        # Add conversation data
        try:
            conv_dataset = load_dataset("blended_skill_talk", split="train")
            for example in conv_dataset:
                if isinstance(example, dict) and 'dialog' in example:
                    dialog_text = ""
                    for turn in example['dialog']:
                        dialog_text += f"User: {turn[0]}\nAssistant: {turn[1]}\n"
                    general_data.append({
                        "text": dialog_text,
                        "task_type": "conversation",
                        "category": "dialog"
                    })
        except Exception as e:
            print(f"Could not load blended_skill_talk: {e}. No conversation data will be added.")
            pass
        
        return Dataset.from_list(general_data)
    
    def download_summarization_datasets(self) -> Dataset:
        """Download text summarization datasets"""
        print("Downloading summarization datasets...")
        
        try:
            # CNN/DailyMail for summarization
            sum_dataset = load_dataset("cnn_dailymail", "3.0.0", split="train")
            sum_data = []
            
            for example in sum_dataset:
                if isinstance(example, dict) and 'article' in example and 'highlights' in example:
                    sum_data.append({
                        "text": f"Article: {example['article']}\nSummary: {example['highlights']}",
                        "task_type": "summarization",
                        "category": "news"
                    })
        except Exception as e:
            print(f"Could not load cnn_dailymail: {e}. Using fallback data.")
            # Fallback summarization data
            sum_data = [
                {
                    "text": "Article: This is a sample article about AI development.\nSummary: AI development continues to advance.",
                    "task_type": "summarization",
                    "category": "tech"
                }
            ] * 1000
        
        return Dataset.from_list(sum_data)
    
    def download_all_datasets(self) -> Dataset:
        """Download and combine all datasets"""
        print("Starting dataset download process...")
        
        # Download individual datasets
        math_data = self.download_math_datasets()
        code_data = self.download_code_datasets()
        general_data = self.download_general_datasets()
        sum_data = self.download_summarization_datasets()
        
        # Combine all datasets
        combined_dataset = concatenate_datasets([math_data, code_data, general_data, sum_data])
        
        # Save combined dataset
        combined_dataset.save_to_disk(os.path.join(self.data_dir, "combined_dataset"))
        
        print(f"Downloaded {len(combined_dataset)} examples total")
        return combined_dataset
