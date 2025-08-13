# evaluation/evaluator.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional
import json
import os
from evaluation.benchmarks import BenchmarkSuite
from utils.wandb_logger import WandbLogger

class ModelEvaluator:
    """Comprehensive model evaluation and benchmarking"""
    
    def __init__(self, inference_engine, model_name: str = "MultiTaskLLM"):
        self.inference_engine = inference_engine
        self.model_name = model_name
        self.benchmark_suite = BenchmarkSuite()
        self.logger = WandbLogger("model-evaluation")
    
    def run_full_evaluation(self) -> Dict[str, Any]:
        """Run comprehensive evaluation across all tasks"""
        print("Starting comprehensive model evaluation...")
        
        evaluation_results = {}
        
        # Math evaluation
        print("\n📊 Evaluating mathematical reasoning...")
        math_results = self.benchmark_suite.evaluate_math_capability(self.inference_engine)
        evaluation_results['math'] = math_results
        print(f"Math Accuracy: {math_results['accuracy']:.2%}")
        
        # Code evaluation
        print("\n💻 Evaluating code generation...")
        code_results = self.benchmark_suite.evaluate_code_capability(self.inference_engine)
        evaluation_results['code'] = code_results
        print(f"Code Structure Accuracy: {code_results['structure_accuracy']:.2%}")
        
        # Conversation evaluation
        print("\n💬 Evaluating conversational ability...")
        conv_results = self.benchmark_suite.evaluate_conversation_capability(self.inference_engine)
        evaluation_results['conversation'] = conv_results
        print(f"Conversation Appropriateness: {conv_results['appropriateness_score']:.2%}")
        
        # Summarization evaluation
        print("\n📝 Evaluating summarization...")
        sum_results = self.benchmark_suite.evaluate_summarization_capability(self.inference_engine)
        evaluation_results['summarization'] = sum_results
        print(f"Summarization Content Score: {sum_results['content_score']:.2%}")
        
        # General QA evaluation
        print("\n🧠 Evaluating general knowledge...")
        general_results = self.benchmark_suite.evaluate_general_capability(self.inference_engine)
        evaluation_results['general'] = general_results
        print(f"General Knowledge Relevance: {general_results['relevance_score']:.2%}")
        
        # Calculate overall scores
        overall_scores = self._calculate_overall_scores(evaluation_results)
        evaluation_results['overall'] = overall_scores
        
        print(f"\n🎯 Overall Model Score: {overall_scores['composite_score']:.2%}")
        
        return evaluation_results
    
    def _calculate_overall_scores(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall performance scores"""
        task_scores = {
            'math': results['math']['accuracy'],
            'code': (results['code']['structure_accuracy'] + results['code']['keyword_accuracy']) / 2,
            'conversation': results['conversation']['appropriateness_score'],
            'summarization': (results['summarization']['length_score'] + results['summarization']['content_score']) / 2,
            'general': results['general']['relevance_score']
        }
        
        composite_score = np.mean(list(task_scores.values()))
        
        return {
            'task_scores': task_scores,
            'composite_score': composite_score,
            'strongest_task': max(task_scores, key=lambda k: task_scores[k]),
            'weakest_task': min(task_scores, key=lambda k: task_scores[k])
        }
    
    def generate_evaluation_report(self, results: Dict[str, Any], save_dir: str = "./evaluation_results") -> str:
        """Generate comprehensive evaluation report"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Create visualizations
        self._create_performance_charts(results, save_dir)
        
        # Generate text report
        report_path = os.path.join(save_dir, f"{self.model_name}_evaluation_report.json")
        
        # Add model info
        model_info = self.inference_engine.get_model_info()
        results['model_info'] = model_info
        
        # Save detailed results
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Create summary report
        summary_path = os.path.join(save_dir, f"{self.model_name}_summary.txt")
        self._create_text_summary(results, summary_path)
        
        # Log to wandb
        self._log_to_wandb(results)
        
        print(f"\n📊 Evaluation report saved to: {save_dir}")
        return save_dir
    
    def _create_performance_charts(self, results: Dict[str, Any], save_dir: str):
        """Create performance visualization charts"""
        
        # Overall performance radar chart
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Task Performance Comparison
        plt.subplot(2, 2, 1)
        task_scores = results['overall']['task_scores']
        tasks = list(task_scores.keys())
        scores = list(task_scores.values())
        
        colors = plt.cm.get_cmap('Set3')(np.linspace(0, 1, len(tasks)))
        bars = plt.bar(tasks, scores, color=colors)
        plt.title('Performance by Task Type')
        plt.ylabel('Accuracy Score')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.2%}', ha='center', va='bottom')
        
        # Subplot 2: Math Performance by Category
        plt.subplot(2, 2, 2)
        if 'category_scores' in results['math']:
            math_categories = results['math']['category_scores']
            cat_names = list(math_categories.keys())
            cat_scores = [cat_data['correct'] / cat_data['total'] for cat_data in math_categories.values()]
            
            plt.bar(cat_names, cat_scores, color='skyblue')
            plt.title('Math Performance by Category')
            plt.ylabel('Accuracy')
            plt.xticks(rotation=45)
            plt.ylim(0, 1)
        
        # Subplot 3: Code Performance Metrics
        plt.subplot(2, 2, 3)
        code_metrics = ['Structure', 'Keywords']
        code_scores = [results['code']['structure_accuracy'], results['code']['keyword_accuracy']]
        
        plt.bar(code_metrics, code_scores, color=['lightcoral', 'lightgreen'])
        plt.title('Code Generation Performance')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Subplot 4: Overall Score Gauge
        plt.subplot(2, 2, 4)
        overall_score = results['overall']['composite_score']
        
        # Create a simple gauge-like visualization
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)
        
        plt.polar(theta, r, 'lightgray', linewidth=8)
        
        # Score indicator
        score_angle = overall_score * np.pi
        plt.polar([score_angle, score_angle], [0, 1], 'red', linewidth=4)
        
        plt.title(f'Overall Score: {overall_score:.2%}')
        plt.ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{self.model_name}_performance_charts.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create detailed heatmap
        self._create_detailed_heatmap(results, save_dir)
    
    def _create_detailed_heatmap(self, results: Dict[str, Any], save_dir: str):
        """Create detailed performance heatmap"""
        plt.figure(figsize=(10, 6))
        
        # Collect all category scores
        heatmap_data = []
        labels = []
        
        for task, task_results in results.items():
            if task in ['math', 'code', 'conversation', 'general'] and 'category_scores' in task_results:
                for category, cat_data in task_results['category_scores'].items():
                    if 'correct' in cat_data:
                        score = cat_data['correct'] / cat_data['total']
                    elif 'valid' in cat_data:
                        score = cat_data['valid'] / cat_data['total']
                    elif 'appropriate' in cat_data:
                        score = cat_data['appropriate'] / cat_data['total']
                    elif 'relevant' in cat_data:
                        score = cat_data['relevant'] / cat_data['total']
                    else:
                        continue
                    
                    heatmap_data.append([score])
                    labels.append(f"{task.title()}\n{category}")
        
        if heatmap_data:
            heatmap_array = np.array(heatmap_data)
            
            sns.heatmap(heatmap_array, 
                       yticklabels=labels,
                       xticklabels=['Performance'],
                       annot=True, 
                       fmt='.2%',
                       cmap='RdYlGn',
                       vmin=0, vmax=1)
            
            plt.title('Detailed Performance by Category')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'{self.model_name}_detailed_heatmap.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _create_text_summary(self, results: Dict[str, Any], summary_path: str):
        """Create text summary report"""
        with open(summary_path, 'w') as f:
            f.write(f"🤖 {self.model_name} - Evaluation Summary Report\n")
            f.write("=" * 60 + "\n\n")
            
            # Model Information
            if 'model_info' in results:
                f.write("📋 Model Information:\n")
                for key, value in results['model_info'].items():
                    f.write(f"   • {key.replace('_', ' ').title()}: {value}\n")
                f.write("\n")
            
            # Overall Performance
            overall = results['overall']
            f.write("🎯 Overall Performance:\n")
            f.write(f"   • Composite Score: {overall['composite_score']:.2%}\n")
            f.write(f"   • Strongest Task: {overall['strongest_task'].title()}\n")
            f.write(f"   • Weakest Task: {overall['weakest_task'].title()}\n\n")
            
            # Task-by-task breakdown
            f.write("📊 Task Performance Breakdown:\n\n")
            
            # Math
            math_results = results['math']
            f.write(f"📊 Mathematics ({math_results['accuracy']:.2%}):\n")
            f.write(f"   • Correct Answers: {math_results['correct_answers']}/{math_results['total_problems']}\n")
            for category, scores in math_results.get('category_scores', {}).items():
                f.write(f"   • {category.title()}: {scores['correct']}/{scores['total']} ({scores['correct']/scores['total']:.2%})\n")
            f.write("\n")
            
            # Code
            code_results = results['code']
            f.write(f"💻 Code Generation:\n")
            f.write(f"   • Structure Accuracy: {code_results['structure_accuracy']:.2%}\n")
            f.write(f"   • Keyword Accuracy: {code_results['keyword_accuracy']:.2%}\n")
            f.write(f"   • Valid Code: {code_results['valid_code']}/{code_results['total_problems']}\n\n")
            
            # Conversation
            conv_results = results['conversation']
            f.write(f"💬 Conversation ({conv_results['appropriateness_score']:.2%}):\n")
            f.write(f"   • Appropriate Responses: {conv_results['appropriate_responses']}/{conv_results['total_prompts']}\n\n")
            
            # Summarization
            sum_results = results['summarization']
            f.write(f"📝 Summarization:\n")
            f.write(f"   • Length Score: {sum_results['length_score']:.2%}\n")
            f.write(f"   • Content Score: {sum_results['content_score']:.2%}\n\n")
            
            # General
            gen_results = results['general']
            f.write(f"🧠 General Knowledge ({gen_results['relevance_score']:.2%}):\n")
            f.write(f"   • Relevant Answers: {gen_results['relevant_answers']}/{gen_results['total_questions']}\n\n")
            
            # Recommendations
            f.write("💡 Recommendations:\n")
            if overall['composite_score'] < 0.6:
                f.write("   • Consider additional training with more diverse datasets\n")
                f.write("   • Fine-tune on task-specific data\n")
            if overall['weakest_task'] == 'math':
                f.write("   • Improve mathematical reasoning with more math problems\n")
            if overall['weakest_task'] == 'code':
                f.write("   • Train on more code repositories and programming challenges\n")
            f.write("\n")
            
            f.write("📊 Report generated successfully!\n")
    
    def _log_to_wandb(self, results: Dict[str, Any]):
        """Log results to Weights & Biases"""
        
        # Flatten metrics for wandb
        wandb_metrics = {}
        
        # Overall metrics
        for key, value in results['overall']['task_scores'].items():
            wandb_metrics[f"overall/{key}_score"] = value
        
        wandb_metrics["overall/composite_score"] = results['overall']['composite_score']
        
        # Task-specific metrics
        for task in ['math', 'code', 'conversation', 'summarization', 'general']:
            if task in results:
                task_data = results[task]
                if 'accuracy' in task_data:
                    wandb_metrics[f"{task}/accuracy"] = task_data['accuracy']
                if 'structure_accuracy' in task_data:
                    wandb_metrics[f"{task}/structure_accuracy"] = task_data['structure_accuracy']
                if 'keyword_accuracy' in task_data:
                    wandb_metrics[f"{task}/keyword_accuracy"] = task_data['keyword_accuracy']
                if 'appropriateness_score' in task_data:
                    wandb_metrics[f"{task}/appropriateness_score"] = task_data['appropriateness_score']
                if 'length_score' in task_data:
                    wandb_metrics[f"{task}/length_score"] = task_data['length_score']
                if 'content_score' in task_data:
                    wandb_metrics[f"{task}/content_score"] = task_data['content_score']
                if 'relevance_score' in task_data:
                    wandb_metrics[f"{task}/relevance_score"] = task_data['relevance_score']
        
        # Model info
        if 'model_info' in results:
            model_info = results['model_info']
            if 'model_size' in model_info:
                # Extract number from model size string
                size_str = model_info['model_size']
                if 'M' in size_str:
                    size_num = float(size_str.replace('M parameters', ''))
                    wandb_metrics["model/size_millions"] = size_num
        
        self.logger.log(wandb_metrics)
    
    def compare_models(self, other_results: Dict[str, Any], other_model_name: str) -> Dict[str, Any]:
        """Compare current model with another model's results"""
        
        comparison = {
            'model_1': self.model_name,
            'model_2': other_model_name,
            'improvements': {},
            'regressions': {},
            'summary': {}
        }
        
        # Compare overall scores
        current_overall = self.inference_engine.get_model_info()
        other_overall = other_results.get('overall', {})
        
        # Task-by-task comparison would go here
        # This is a placeholder for model comparison functionality
        
        return comparison
    
    def benchmark_inference_speed(self, test_prompts: Optional[List[str]] = None) -> Dict[str, Any]:
        """Benchmark model inference speed"""
        if test_prompts is None:
            test_prompts = [
                "What is 2 + 2?",
                "Write a hello world program",
                "Hello, how are you?",
                "Summarize: AI is transforming the world",
                "What is machine learning?"
            ]
        
        import time
        
        speed_results = {
            'prompts_tested': len(test_prompts),
            'total_time': 0,
            'avg_time_per_prompt': 0,
            'tokens_per_second': 0,
            'detailed_times': []
        }
        
        total_tokens = 0
        
        for prompt in test_prompts:
            start_time = time.time()
            result = self.inference_engine.generate_response(prompt)
            end_time = time.time()
            
            prompt_time = end_time - start_time
            tokens_generated = result.get('tokens_generated', 0)
            
            speed_results['detailed_times'].append({
                'prompt': prompt[:50] + "..." if len(prompt) > 50 else prompt,
                'time': prompt_time,
                'tokens': tokens_generated,
                'tokens_per_second': tokens_generated / prompt_time if prompt_time > 0 else 0
            })
            
            speed_results['total_time'] += prompt_time
            total_tokens += tokens_generated
        
        speed_results['avg_time_per_prompt'] = speed_results['total_time'] / len(test_prompts)
        speed_results['tokens_per_second'] = total_tokens / speed_results['total_time'] if speed_results['total_time'] > 0 else 0
        
        return speed_results
