# training/trainer.py
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import wandb
import os
from tqdm import tqdm
from typing import Dict, Any, Optional
from training.loss import MultiTaskLoss
from model.transformer import MultiTaskTransformer
from utils.wandb_logger import WandbLogger

class MultiTaskTrainer:
    """Trainer for multi-task transformer model"""
    
    def __init__(self, model: MultiTaskTransformer, config: Dict[str, Any]):
        self.model = model
        self.config = config
        
        # Training components
        self.criterion = MultiTaskLoss(
            lm_weight=config.get('lm_weight', 1.0),
            task_weight=config.get('task_weight', 0.1),
            load_balancing_weight=config.get('load_balancing_weight', 0.01)
        )
        
        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 0.01),
            betas=(0.9, 0.95)
        )
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('num_epochs', 10),
            eta_min=config.get('min_lr', 1e-6)
        )
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Logging
        self.logger = WandbLogger(config.get('project_name', 'multitask-llm'))
        
        # Task type mapping
        self.task_type_to_id = {
            'math': 0,
            'code': 1,
            'general': 2,
            'conversation': 3,
            'summarization': 4
        }
    
    def train(self, train_dataloader: DataLoader, val_dataloader: Optional[DataLoader] = None,
              num_epochs: int = 10, save_dir: str = "./models") -> None:
        """Train the model using unsupervised learning"""
        
        print("Starting unsupervised learning training...")
        
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Training phase
            train_metrics = self._train_epoch(train_dataloader)
            
            # Validation phase
            val_metrics = {}
            if val_dataloader:
                val_metrics = self._validate_epoch(val_dataloader)
            
            # Update learning rate
            self.scheduler.step()
            
            # Log metrics
            epoch_metrics = {
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "learning_rate": self.scheduler.get_last_lr()[0],
                "epoch": epoch + 1
            }
            
            self.logger.log(epoch_metrics)
            
            # Print metrics
            print(f"Train Loss: {train_metrics.get('total_loss', 0):.4f}")
            if val_metrics:
                print(f"Val Loss: {val_metrics.get('total_loss', 0):.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_every', 5) == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch + 1}")
                self.save_checkpoint(checkpoint_path, epoch + 1)
                print(f"Checkpoint saved: {checkpoint_path}")
        
        # Save final model
        final_path = os.path.join(save_dir, "final_model")
        self.save_checkpoint(final_path, num_epochs)
        print(f"Final model saved: {final_path}")
    
    def _train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch - unsupervised learning on text data"""
        self.model.train()
        
        total_loss = 0.0
        total_lm_loss = 0.0
        total_task_loss = 0.0
        total_lb_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            task_types = batch['task_type']
            
            # Create task labels
            task_labels = torch.tensor([
                self.task_type_to_id.get(task_type, 2) for task_type in task_types
            ], device=self.device)
            
            # Forward pass
            # For unsupervised learning, we use input_ids as both input and labels
            # This is the standard approach for language modeling
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,  # Unsupervised learning: predict next token
                task_labels=task_labels
            )
            
            # Calculate loss
            loss, loss_dict = self.criterion(outputs)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss_dict['total_loss']
            total_lm_loss += loss_dict.get('lm_loss', 0)
            total_task_loss += loss_dict.get('task_loss', 0)
            total_lb_loss += loss_dict.get('load_balancing_loss', 0)
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'lm_loss': f"{loss_dict.get('lm_loss', 0):.4f}",
                'task_loss': f"{loss_dict.get('task_loss', 0):.4f}"
            })
        
        return {
            'total_loss': total_loss / num_batches,
            'lm_loss': total_lm_loss / num_batches,
            'task_loss': total_task_loss / num_batches,
            'load_balancing_loss': total_lb_loss / num_batches
        }
    
    def _validate_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        
        total_loss = 0.0
        total_lm_loss = 0.0
        total_task_loss = 0.0
        total_lb_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                task_types = batch['task_type']
                
                # Create task labels
                task_labels = torch.tensor([
                    self.task_type_to_id.get(task_type, 2) for task_type in task_types
                ], device=self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                    task_labels=task_labels
                )
                
                # Calculate loss
                loss, loss_dict = self.criterion(outputs)
                
                # Update metrics
                total_loss += loss_dict['total_loss']
                total_lm_loss += loss_dict.get('lm_loss', 0)
                total_task_loss += loss_dict.get('task_loss', 0)
                total_lb_loss += loss_dict.get('load_balancing_loss', 0)
                num_batches += 1
        
        return {
            'total_loss': total_loss / num_batches,
            'lm_loss': total_lm_loss / num_batches,
            'task_loss': total_task_loss / num_batches,
            'load_balancing_loss': total_lb_loss / num_batches
        }
    
    def save_checkpoint(self, save_path: str, epoch: int):
        """Save training checkpoint"""
        os.makedirs(save_path, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(save_path)
        
        # Save training state
        training_state = {
            'epoch': epoch,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }
        
        torch.save(training_state, os.path.join(save_path, "training_state.pt"))
    
    def load_checkpoint(self, load_path: str):
        """Load training checkpoint"""
        # Load training state
        training_state = torch.load(os.path.join(load_path, "training_state.pt"))
        
        self.optimizer.load_state_dict(training_state['optimizer_state_dict'])
        self.scheduler.load_state_dict(training_state['scheduler_state_dict'])
        
        return training_state['epoch']
