# inference/inference_engine.py
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any
from model.transformer import MultiTaskTransformer
from data.tokenizer import CustomTokenizer
from inference.task_detector import TaskDetector

class InferenceEngine:
    """Main inference engine for multi-task LLM"""
    
    def __init__(self, model: MultiTaskTransformer, tokenizer: CustomTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.task_detector = TaskDetector()
        self.conversation_history = []
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Device
        self.device = next(model.parameters()).device
    
    def generate_response(self, prompt: str, max_length: int = 256, 
                         temperature: float = 0.7, top_p: float = 0.9,
                         task_type: Optional[str] = None) -> Dict[str, Any]:
        """Generate response for given prompt"""
        
        # Detect task if not provided
        if task_type is None:
            detected_task, confidence = self.task_detector.detect_task(prompt)
            # Also use model-based detection for better accuracy
            try:
                model_task, model_confidence = self.task_detector.detect_with_model(
                    prompt, self.model, self.tokenizer
                )
                # Use model prediction if confidence is higher
                if model_confidence > confidence:
                    detected_task, confidence = model_task, model_confidence
            except:
                pass
        else:
            detected_task = task_type
            confidence = 1.0
        
        # Prepare input with task-specific formatting
        formatted_prompt = self._format_prompt(prompt, detected_task)
        
        # Tokenize
        input_tokens = self.tokenizer.encode(formatted_prompt, detected_task)
        input_ids = torch.tensor([input_tokens], device=self.device)
        
        # Generate response
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p
            )
        
        # Decode response
        response_tokens = generated_ids[0][len(input_tokens):].tolist()
        response_text = self.tokenizer.decode(response_tokens)
        
        # Clean up response
        response_text = self._clean_response(response_text, detected_task)
        
        # Update conversation history for conversation tasks
        if detected_task == 'conversation':
            self.conversation_history.append({
                'user': prompt,
                'assistant': response_text
            })
            # Keep only last 5 exchanges
            if len(self.conversation_history) > 5:
                self.conversation_history = self.conversation_history[-5:]
        
        return {
            'response': response_text,
            'detected_task': detected_task,
            'confidence': confidence,
            'tokens_generated': len(response_tokens)
        }
    
    def _format_prompt(self, prompt: str, task_type: str) -> str:
        """Format prompt based on task type"""
        
        if task_type == 'math':
            return f"Solve this mathematical problem step by step:\n{prompt}\n\nSolution:"
        
        elif task_type == 'code':
            return f"Write code to solve this problem:\n{prompt}\n\nCode:\n```"
        
        elif task_type == 'conversation':
            # Include conversation history
            context = ""
            if self.conversation_history:
                for exchange in self.conversation_history[-3:]:  # Last 3 exchanges
                    context += f"User: {exchange['user']}\nAssistant: {exchange['assistant']}\n"
            
            return f"{context}User: {prompt}\nAssistant:"
        
        elif task_type == 'summarization':
            return f"Summarize the following text:\n{prompt}\n\nSummary:"
        
        else:  # general
            return f"Question: {prompt}\nAnswer:"
    
    def _clean_response(self, response: str, task_type: str) -> str:
        """Clean and format response based on task type"""
        
        # Remove special tokens
        response = response.replace('<|endoftext|>', '').replace('<|startoftext|>', '')
        
        # Remove task tokens
        for token in ['<|math|>', '<|code|>', '<|general|>', '<|conversation|>', '<|summarization|>']:
            response = response.replace(token, '')
        
        # Task-specific cleaning
        if task_type == 'code':
            # Ensure code formatting
            if '```' in response:
                response = response.split('```')[0]
        
        elif task_type == 'math':
            # Clean mathematical notation
            response = response.strip()
        
        # General cleaning
        response = response.strip()
        
        # Remove incomplete sentences at the end
        sentences = response.split('.')
        if len(sentences) > 1 and len(sentences[-1].strip()) < 5:
            response = '.'.join(sentences[:-1]) + '.'
        
        return response
    
    def chat(self, message: str) -> str:
        """Simple chat interface"""
        result = self.generate_response(message, task_type='conversation')
        return result['response']
    
    def solve_math(self, problem: str) -> str:
        """Solve mathematical problem"""
        result = self.generate_response(problem, task_type='math')
        return result['response']
    
    def generate_code(self, description: str) -> str:
        """Generate code from description"""
        result = self.generate_response(description, task_type='code')
        return result['response']
    
    def summarize_text(self, text: str) -> str:
        """Summarize given text"""
        result = self.generate_response(text, task_type='summarization')
        return result['response']
    
    def answer_question(self, question: str) -> str:
        """Answer general question"""
        result = self.generate_response(question, task_type='general')
        return result['response']
    
    def clear_conversation_history(self):
        """Clear conversation memory"""
        self.conversation_history = []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_size': f"{self.model.get_num_params() / 1e6:.1f}M parameters",
            'vocab_size': self.tokenizer.vocab_size,
            'max_length': self.model.config.max_position_embeddings,
            'num_layers': self.model.config.num_layers,
            'hidden_size': self.model.config.hidden_size,
            'num_experts': self.model.config.num_experts
        }
