# training/loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    """Multi-task learning loss function"""
    
    def __init__(self, lm_weight: float = 1.0, task_weight: float = 0.1, 
                 load_balancing_weight: float = 0.01):
        super().__init__()
        self.lm_weight = lm_weight
        self.task_weight = task_weight
        self.load_balancing_weight = load_balancing_weight
    
    def forward(self, outputs: dict, labels: torch.Tensor = None, 
                task_labels: torch.Tensor = None) -> torch.Tensor:
        """Calculate combined loss"""
        total_loss = 0.0
        loss_dict = {}
        
        # Language modeling loss
        if 'lm_loss' in outputs and outputs['lm_loss'] is not None:
            lm_loss = outputs['lm_loss']
            total_loss += self.lm_weight * lm_loss
            loss_dict['lm_loss'] = lm_loss.item()
        
        # Task classification loss
        if 'task_loss' in outputs and outputs['task_loss'] is not None:
            task_loss = outputs['task_loss']
            total_loss += self.task_weight * task_loss
            loss_dict['task_loss'] = task_loss.item()
        
        # Load balancing loss
        if 'load_balancing_loss' in outputs:
            lb_loss = outputs['load_balancing_loss']
            total_loss += self.load_balancing_weight * lb_loss
            loss_dict['load_balancing_loss'] = lb_loss.item()
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict