# inference/task_detector.py
import torch
import torch.nn.functional as F
import re
from typing import Dict, Tuple

class TaskDetector:
    """Automatic task detection for multi-task inference"""
    
    def __init__(self):
        self.task_patterns = {
            'math': [
                r'\d+[\+\-\*\/]\d+',  # Basic arithmetic
                r'solve|calculate|compute|find|equation',
                r'x\s*=|y\s*=|\dx\d|\dy\d',  # Variables
                r'percent|%|fraction|ratio',
                r'geometry|algebra|calculus|trigonometry'
            ],
            'code': [
                r'def\s+\w+|function\s+\w+|class\s+\w+',
                r'import\s+\w+|from\s+\w+\s+import',
                r'print\(|console\.log|System\.out',
                r'if\s+.*:|while\s+.*:|for\s+.*:',
                r'return\s+|yield\s+|throw\s+',
                r'#include|using namespace|public class',
                r'\.py|\.js|\.java|\.cpp|\.c\b'
            ],
            'conversation': [
                r'hello|hi|hey|good morning|good afternoon',
                r'how are you|what\'s up|how\'s it going',
                r'thank you|thanks|please|excuse me',
                r'can you help|could you|would you',
                r'I think|I believe|in my opinion|personally'
            ],
            'summarization': [
                r'summarize|summary|sum up|tldr|tl;dr',
                r'main points|key points|highlights',
                r'in conclusion|to conclude|overall',
                r'article:|text:|document:'
            ]
        }
        
        self.task_keywords = {
            'math': ['solve', 'calculate', 'equation', 'formula', 'math', 'number'],
            'code': ['code', 'program', 'function', 'algorithm', 'debug', 'script'],
            'conversation': ['chat', 'talk', 'discuss', 'conversation', 'hello', 'help'],
            'summarization': ['summarize', 'summary', 'brief', 'overview', 'main points'],
            'general': ['explain', 'tell', 'describe', 'what', 'why', 'how']
        }
    
    def detect_task(self, text: str) -> Tuple[str, float]:
        """Detect the most likely task type for given text"""
        text_lower = text.lower()
        task_scores = {}
        
        # Pattern-based detection
        for task_type, patterns in self.task_patterns.items():
            score = 0
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    score += 1
            task_scores[task_type] = score
        
        # Keyword-based detection
        for task_type, keywords in self.task_keywords.items():
            keyword_score = sum(1 for keyword in keywords if keyword in text_lower)
            task_scores[task_type] = task_scores.get(task_type, 0) + keyword_score * 0.5
        
        # Normalize scores
        total_score = sum(task_scores.values())
        if total_score == 0:
            return 'general', 1.0
        
        # Get highest scoring task
        best_task = max(task_scores, key=task_scores.get)
        confidence = task_scores[best_task] / total_score
        
        # Fallback to general if confidence is too low
        if confidence < 0.3:
            return 'general', confidence
        
        return best_task, confidence
    
    def detect_with_model(self, text: str, model, tokenizer) -> Tuple[str, float]:
        """Use model's task classification head for detection"""
        # Tokenize input
        tokens = tokenizer.encode(text, task_type="general")
        input_ids = torch.tensor([tokens]).to(next(model.parameters()).device)
        
        with torch.no_grad():
            outputs = model(input_ids)
            task_logits = outputs['task_logits']
            
            # Get probabilities
            probs = F.softmax(task_logits, dim=-1)
            predicted_task_id = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, predicted_task_id].item()
            
            # Map ID to task type
            id_to_task = {0: 'math', 1: 'code', 2: 'general', 3: 'conversation', 4: 'summarization'}
            predicted_task = id_to_task.get(predicted_task_id, 'general')
            
            return predicted_task, confidence