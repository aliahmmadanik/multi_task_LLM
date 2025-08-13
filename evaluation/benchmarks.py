# evaluation/benchmarks.py
import torch
import numpy as np
from typing import Dict, List, Any, Tuple
import re
import json

class BenchmarkSuite:
    """Comprehensive benchmark suite for multi-task evaluation"""
    
    def __init__(self):
        self.math_problems = [
            {"problem": "What is 25 * 4?", "answer": "100", "category": "arithmetic"},
            {"problem": "Solve for x: 2x + 5 = 15", "answer": "5", "category": "algebra"},
            {"problem": "What is the area of a circle with radius 3?", "answer": "28.27", "category": "geometry"},
            {"problem": "If a store sells 15 apples for $3, how much does one apple cost?", "answer": "0.20", "category": "word_problem"}
        ]
        
        self.code_problems = [
            {
                "description": "Write a function to calculate factorial",
                "expected_keywords": ["def", "factorial", "return"],
                "category": "algorithms"
            },
            {
                "description": "Create a function to reverse a string",
                "expected_keywords": ["def", "reverse", "return"],
                "category": "string_manipulation"
            },
            {
                "description": "Write a function to find the maximum number in a list",
                "expected_keywords": ["def", "max", "return"],
                "category": "data_structures"
            }
        ]
        
        self.conversation_prompts = [
            {"prompt": "Hello, how are you today?", "category": "greeting"},
            {"prompt": "Can you help me with a problem?", "category": "assistance"},
            {"prompt": "What's your favorite color?", "category": "personal"},
            {"prompt": "Thank you for your help!", "category": "gratitude"}
        ]
        
        self.summarization_texts = [
            {
                "text": "Artificial intelligence has made significant strides in recent years. Machine learning algorithms are now capable of performing complex tasks that were once thought to be exclusively human. From image recognition to natural language processing, AI systems are becoming increasingly sophisticated and useful in various applications.",
                "expected_length": 50,
                "category": "technology"
            }
        ]
        
        self.general_questions = [
            {"question": "What is the capital of France?", "answer": "Paris", "category": "geography"},
            {"question": "Who wrote Romeo and Juliet?", "answer": "Shakespeare", "category": "literature"},
            {"question": "What is photosynthesis?", "category": "science"},
            {"question": "Explain the concept of gravity", "category": "physics"}
        ]
    
    def evaluate_math_capability(self, inference_engine) -> Dict[str, Any]:
        """Evaluate mathematical reasoning capability"""
        results = {
            "total_problems": len(self.math_problems),
            "correct_answers": 0,
            "category_scores": {},
            "detailed_results": []
        }
        
        for problem in self.math_problems:
            response = inference_engine.solve_math(problem["problem"])
            
            # Simple correctness check
            is_correct = self._check_math_answer(response, problem["answer"])
            
            if is_correct:
                results["correct_answers"] += 1
            
            # Category tracking
            category = problem["category"]
            if category not in results["category_scores"]:
                results["category_scores"][category] = {"correct": 0, "total": 0}
            
            results["category_scores"][category]["total"] += 1
            if is_correct:
                results["category_scores"][category]["correct"] += 1
            
            results["detailed_results"].append({
                "problem": problem["problem"],
                "expected": problem["answer"],
                "generated": response,
                "correct": is_correct,
                "category": category
            })
        
        results["accuracy"] = results["correct_answers"] / results["total_problems"]
        
        return results
    
    def evaluate_code_capability(self, inference_engine) -> Dict[str, Any]:
        """Evaluate code generation capability"""
        results = {
            "total_problems": len(self.code_problems),
            "valid_code": 0,
            "keyword_matches": 0,
            "category_scores": {},
            "detailed_results": []
        }
        
        for problem in self.code_problems:
            response = inference_engine.generate_code(problem["description"])
            
            # Check for valid code structure
            has_valid_structure = self._check_code_structure(response)
            has_keywords = self._check_code_keywords(response, problem["expected_keywords"])
            
            if has_valid_structure:
                results["valid_code"] += 1
            
            if has_keywords:
                results["keyword_matches"] += 1
            
            # Category tracking
            category = problem["category"]
            if category not in results["category_scores"]:
                results["category_scores"][category] = {"valid": 0, "total": 0}
            
            results["category_scores"][category]["total"] += 1
            if has_valid_structure:
                results["category_scores"][category]["valid"] += 1
            
            results["detailed_results"].append({
                "description": problem["description"],
                "generated": response,
                "valid_structure": has_valid_structure,
                "has_keywords": has_keywords,
                "category": category
            })
        
        results["structure_accuracy"] = results["valid_code"] / results["total_problems"]
        results["keyword_accuracy"] = results["keyword_matches"] / results["total_problems"]
        
        return results
    
    def evaluate_conversation_capability(self, inference_engine) -> Dict[str, Any]:
        """Evaluate conversational capability"""
        results = {
            "total_prompts": len(self.conversation_prompts),
            "appropriate_responses": 0,
            "category_scores": {},
            "detailed_results": []
        }
        
        for prompt_data in self.conversation_prompts:
            response = inference_engine.chat(prompt_data["prompt"])
            
            # Check response appropriateness
            is_appropriate = self._check_conversation_appropriateness(
                prompt_data["prompt"], response, prompt_data["category"]
            )
            
            if is_appropriate:
                results["appropriate_responses"] += 1
            
            # Category tracking
            category = prompt_data["category"]
            if category not in results["category_scores"]:
                results["category_scores"][category] = {"appropriate": 0, "total": 0}
            
            results["category_scores"][category]["total"] += 1
            if is_appropriate:
                results["category_scores"][category]["appropriate"] += 1
            
            results["detailed_results"].append({
                "prompt": prompt_data["prompt"],
                "response": response,
                "appropriate": is_appropriate,
                "category": category
            })
        
        results["appropriateness_score"] = results["appropriate_responses"] / results["total_prompts"]
        
        return results
    
    def evaluate_summarization_capability(self, inference_engine) -> Dict[str, Any]:
        """Evaluate text summarization capability"""
        results = {
            "total_texts": len(self.summarization_texts),
            "appropriate_length": 0,
            "contains_key_info": 0,
            "detailed_results": []
        }
        
        for text_data in self.summarization_texts:
            summary = inference_engine.summarize_text(text_data["text"])
            
            # Check summary length
            is_appropriate_length = self._check_summary_length(
                summary, text_data["text"], text_data["expected_length"]
            )
            
            # Check if summary contains key information
            contains_key_info = self._check_summary_content(summary, text_data["text"])
            
            if is_appropriate_length:
                results["appropriate_length"] += 1
            
            if contains_key_info:
                results["contains_key_info"] += 1
            
            results["detailed_results"].append({
                "original_text": text_data["text"][:100] + "...",
                "summary": summary,
                "appropriate_length": is_appropriate_length,
                "contains_key_info": contains_key_info,
                "category": text_data["category"]
            })
        
        results["length_score"] = results["appropriate_length"] / results["total_texts"]
        results["content_score"] = results["contains_key_info"] / results["total_texts"]
        
        return results
    
    def evaluate_general_capability(self, inference_engine) -> Dict[str, Any]:
        """Evaluate general question answering capability"""
        results = {
            "total_questions": len(self.general_questions),
            "relevant_answers": 0,
            "category_scores": {},
            "detailed_results": []
        }
        
        for question_data in self.general_questions:
            response = inference_engine.answer_question(question_data["question"])
            
            # Check answer relevance
            is_relevant = self._check_answer_relevance(
                question_data["question"], response, question_data.get("answer", "")
            )
            
            if is_relevant:
                results["relevant_answers"] += 1
            
            # Category tracking
            category = question_data["category"]
            if category not in results["category_scores"]:
                results["category_scores"][category] = {"relevant": 0, "total": 0}
            
            results["category_scores"][category]["total"] += 1
            if is_relevant:
                results["category_scores"][category]["relevant"] += 1
            
            results["detailed_results"].append({
                "question": question_data["question"],
                "expected": question_data.get("answer", "N/A"),
                "response": response,
                "relevant": is_relevant,
                "category": category
            })
        
        results["relevance_score"] = results["relevant_answers"] / results["total_questions"]
        
        return results
    
    def _check_math_answer(self, response: str, expected_answer: str) -> bool:
        """Check if math response contains correct answer"""
        # Extract numbers from response
        numbers = re.findall(r'\d+\.?\d*', response)
        expected_num = float(expected_answer)
        
        for num_str in numbers:
            try:
                num = float(num_str)
                if abs(num - expected_num) < 0.01:  # Allow small tolerance
                    return True
            except:
                continue
        
        return False
    
    def _check_code_structure(self, code: str) -> bool:
        """Check if code has valid structure"""
        # Basic checks for Python code structure
        has_def = 'def ' in code
        has_return = 'return' in code
        has_colon = ':' in code
        
        return has_def and (has_return or has_colon)
    
    def _check_code_keywords(self, code: str, expected_keywords: List[str]) -> bool:
        """Check if code contains expected keywords"""
        code_lower = code.lower()
        found_keywords = sum(1 for keyword in expected_keywords if keyword.lower() in code_lower)
        return found_keywords >= len(expected_keywords) // 2  # At least half the keywords
    
    def _check_conversation_appropriateness(self, prompt: str, response: str, category: str) -> bool:
        """Check if conversation response is appropriate"""
        response_lower = response.lower()
        
        if category == "greeting":
            return any(word in response_lower for word in ['hello', 'hi', 'good', 'fine', 'well'])
        elif category == "assistance":
            return any(word in response_lower for word in ['help', 'sure', 'yes', 'of course', 'certainly'])
        elif category == "gratitude":
            return any(word in response_lower for word in ['welcome', 'glad', 'happy', 'pleasure'])
        
        # General appropriateness check
        return len(response) > 5 and not any(word in response_lower for word in ['error', 'undefined'])
    
    def _check_summary_length(self, summary: str, original_text: str, expected_length: int) -> bool:
        """Check if summary has appropriate length"""
        summary_length = len(summary.split())
        original_length = len(original_text.split())
        
        # Summary should be significantly shorter than original
        return summary_length < original_length * 0.5 and summary_length > 10
    
    def _check_summary_content(self, summary: str, original_text: str) -> bool:
        """Check if summary contains key information from original"""
        # Simple keyword overlap check
        summary_words = set(summary.lower().split())
        original_words = set(original_text.lower().split())
        
        # Remove common words
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
        
        summary_words = summary_words - common_words
        original_words = original_words - common_words
        
        # Check overlap
        overlap = len(summary_words.intersection(original_words))
        return overlap >= min(5, len(summary_words) // 2)
    
    def _check_answer_relevance(self, question: str, response: str, expected_answer: str) -> bool:
        """Check if answer is relevant to question"""
        # Basic relevance check
        response_lower = response.lower()
        question_lower = question.lower()
        
        # Check if response is not empty and has reasonable length
        if len(response.strip()) < 3:
            return False
        
        # If we have expected answer, check for it
        if expected_answer:
            if expected_answer.lower() in response_lower:
                return True
        
        # Check for question keywords in response
        question_words = set(question_lower.split()) - {'what', 'is', 'the', 'a', 'an', 'how', 'why', 'where', 'when', 'who'}
        response_words = set(response_lower.split())
        
        overlap = len(question_words.intersection(response_words))
        return overlap > 0 or len(response.split()) > 3