# utils/wandb_logger.py
import wandb
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, Any, Optional, List
import json

class WandbLogger:
    """Weights & Biases logging utility for tracking experiments"""
    
    def __init__(self, project_name: str = "multitask-llm", entity: Optional[str] = None):
        self.project_name = project_name
        self.entity = entity
        self.run = None
        self.is_initialized = False
        
    def initialize(self, config: Dict[str, Any], run_name: Optional[str] = None):
        """Initialize wandb run"""
        try:
            self.run = wandb.init(
                project=self.project_name,
                entity=self.entity,
                name=run_name,
                config=config,
                reinit=True
            )
            self.is_initialized = True
            print(f"✅ WandB initialized for project: {self.project_name}")
        except Exception as e:
            print(f"⚠️  WandB initialization failed: {e}")
            print("Continuing without WandB logging...")
            self.is_initialized = False
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log metrics to wandb"""
        if not self.is_initialized:
            return
        
        try:
            if step is not None:
                wandb.log(metrics, step=step)
            else:
                wandb.log(metrics)
        except Exception as e:
            print(f"⚠️  WandB logging failed: {e}")
    
    def log_model_architecture(self, model, model_name: str = "model"):
        """Log model architecture details"""
        if not self.is_initialized:
            return
        
        try:
            # Log model summary
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            arch_info = {
                f"{model_name}/total_parameters": total_params,
                f"{model_name}/trainable_parameters": trainable_params,
                f"{model_name}/model_size_mb": total_params * 4 / (1024 * 1024),  # Assuming float32
            }
            
            if hasattr(model, 'config'):
                config = model.config
                arch_info.update({
                    f"{model_name}/num_layers": config.num_layers,
                    f"{model_name}/hidden_size": config.hidden_size,
                    f"{model_name}/num_heads": config.num_heads,
                    f"{model_name}/vocab_size": config.vocab_size,
                    f"{model_name}/max_position_embeddings": config.max_position_embeddings,
                    f"{model_name}/num_experts": getattr(config, 'num_experts', 0),
                })
            
            self.log(arch_info)
            
        except Exception as e:
            print(f"⚠️  Model architecture logging failed: {e}")
    
    def log_training_progress(self, epoch: int, train_loss: float, val_loss: Optional[float] = None,
                            learning_rate: Optional[float] = None, additional_metrics: Optional[Dict] = None):
        """Log training progress"""
        if not self.is_initialized:
            return
        
        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
        }
        
        if val_loss is not None:
            metrics["val/loss"] = val_loss
        
        if learning_rate is not None:
            metrics["train/learning_rate"] = learning_rate
        
        if additional_metrics:
            metrics.update(additional_metrics)
        
        self.log(metrics, step=epoch)
    
    def log_evaluation_results(self, eval_results: Dict[str, Any]):
        """Log comprehensive evaluation results"""
        if not self.is_initialized:
            return
        
        try:
            # Flatten nested dictionaries for wandb
            flat_metrics = self._flatten_dict(eval_results, prefix="eval")
            self.log(flat_metrics)
            
            # Log as table for detailed view
            if 'overall' in eval_results and 'task_scores' in eval_results['overall']:
                task_scores = eval_results['overall']['task_scores']
                
                # Create wandb table
                table_data = []
                for task, score in task_scores.items():
                    table_data.append([task, score])
                
                table = wandb.Table(data=table_data, columns=["Task", "Score"])
                wandb.log({"eval/task_performance_table": table})
                
        except Exception as e:
            print(f"⚠️  Evaluation results logging failed: {e}")
    
    def log_training_curves(self, train_losses: List[float], val_losses: List[float] = None,
                          save_path: str = "./plots"):
        """Create and log training curve plots"""
        if not self.is_initialized:
            return
        
        try:
            os.makedirs(save_path, exist_ok=True)
            
            plt.figure(figsize=(10, 6))
            
            epochs = range(1, len(train_losses) + 1)
            plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
            
            if val_losses and len(val_losses) == len(train_losses):
                plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
            
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Progress')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Save plot
            plot_path = os.path.join(save_path, "training_curves.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            
            # Log to wandb
            wandb.log({"training_curves": wandb.Image(plot_path)})
            
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Training curves logging failed: {e}")
    
    def log_model_predictions(self, inputs: List[str], predictions: List[str], 
                            targets: List[str] = None, task_types: List[str] = None):
        """Log model predictions as a table"""
        if not self.is_initialized:
            return
        
        try:
            table_data = []
            
            for i, (inp, pred) in enumerate(zip(inputs, predictions)):
                row = [i, inp[:100] + "..." if len(inp) > 100 else inp, 
                      pred[:100] + "..." if len(pred) > 100 else pred]
                
                if targets and i < len(targets):
                    row.append(targets[i][:100] + "..." if len(targets[i]) > 100 else targets[i])
                
                if task_types and i < len(task_types):
                    row.append(task_types[i])
                
                table_data.append(row)
            
            columns = ["Index", "Input", "Prediction"]
            if targets:
                columns.append("Target")
            if task_types:
                columns.append("Task Type")
            
            table = wandb.Table(data=table_data, columns=columns)
            wandb.log({"model_predictions": table})
            
        except Exception as e:
            print(f"⚠️  Model predictions logging failed: {e}")
    
    def log_confusion_matrix(self, y_true: List, y_pred: List, labels: List[str], 
                           title: str = "Confusion Matrix"):
        """Create and log confusion matrix"""
        if not self.is_initialized:
            return
        
        try:
            from sklearn.metrics import confusion_matrix
            import seaborn as sns
            
            cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=labels, yticklabels=labels)
            plt.title(title)
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            plt.tight_layout()
            
            # Log to wandb
            wandb.log({f"{title.lower().replace(' ', '_')}": wandb.Image(plt)})
            
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Confusion matrix logging failed: {e}")
    
    def log_performance_comparison(self, model_sizes: List[str], performance_scores: List[float],
                                 save_path: str = "./plots"):
        """Create and log model size vs performance comparison"""
        if not self.is_initialized:
            return
        
        try:
            os.makedirs(save_path, exist_ok=True)
            
            plt.figure(figsize=(10, 6))
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            bars = plt.bar(model_sizes, performance_scores, 
                          color=colors[:len(model_sizes)])
            
            plt.xlabel('Model Size')
            plt.ylabel('Performance Score')
            plt.title('Model Size vs Performance Comparison')
            plt.ylim(0, 1)
            
            # Add value labels on bars
            for bar, score in zip(bars, performance_scores):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.2%}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            # Save and log
            plot_path = os.path.join(save_path, "model_comparison.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            wandb.log({"model_size_comparison": wandb.Image(plot_path)})
            
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Performance comparison logging failed: {e}")
    
    def save_artifacts(self, file_paths: List[str], artifact_name: str = "model_artifacts"):
        """Save files as wandb artifacts"""
        if not self.is_initialized:
            return
        
        try:
            artifact = wandb.Artifact(artifact_name, type="model")
            
            for file_path in file_paths:
                if os.path.exists(file_path):
                    artifact.add_file(file_path)
            
            wandb.log_artifact(artifact)
            
        except Exception as e:
            print(f"⚠️  Artifact saving failed: {e}")
    
    def _flatten_dict(self, d: Dict[str, Any], prefix: str = "", sep: str = "/") -> Dict[str, Any]:
        """Flatten nested dictionary for wandb logging"""
        flattened = {}
        
        for key, value in d.items():
            new_key = f"{prefix}{sep}{key}" if prefix else key
            
            if isinstance(value, dict):
                flattened.update(self._flatten_dict(value, new_key, sep))
            elif isinstance(value, (int, float, str, bool)):
                flattened[new_key] = value
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                if isinstance(value[0], (int, float)):
                    flattened[new_key] = np.mean(value)
        
        return flattened
    
    def finish(self):
        """Finish wandb run"""
        if self.is_initialized and self.run:
            wandb.finish()
            self.is_initialized = False
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()