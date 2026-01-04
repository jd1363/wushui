import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import r2_score
import numpy as np

def load_config(config_path):
    """加载JSON配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_loss_function(loss_name):
    """获取损失函数"""
    if hasattr(nn, loss_name):
        return getattr(nn, loss_name)()
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")

def get_optimizer(optimizer_name, params, optimizer_params):
    """获取优化器"""
    if hasattr(torch.optim, optimizer_name):
        return getattr(torch.optim, optimizer_name)(params, **optimizer_params)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

def get_scheduler(scheduler_name, optimizer, scheduler_params):
    """获取学习率调度器"""
    if hasattr(torch.optim.lr_scheduler, scheduler_name):
        return getattr(torch.optim.lr_scheduler, scheduler_name)(optimizer, **scheduler_params)
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

def plot_losses(train_losses, val_losses, save_path):
    """绘制损失曲线"""
    plt.figure(figsize=(12, 8))
    
    # 绘制总损失
    plt.subplot(2, 1, 1)
    plt.plot(train_losses['total'], label='Train Total Loss')
    plt.plot(val_losses['total'], label='Val Total Loss')
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 绘制分项损失
    plt.subplot(2, 1, 2)
    plt.plot(train_losses['data'], label='Train Data Loss')
    plt.plot(train_losses['physics'], label='Train Physics Loss')
    plt.plot(val_losses['data'], label='Val Data Loss')
    plt.plot(val_losses['physics'], label='Val Physics Loss')
    plt.title('Component Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_regression(y_true, y_pred, epoch, save_path):
    """绘制回归曲线和相似度图"""
    plt.figure(figsize=(15, 6))
    
    # 回归曲线
    plt.subplot(1, 2, 1)
    plt.scatter(y_true, y_pred, alpha=0.5)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.title(f'Regression Plot (Epoch {epoch})')
    
    # 计算R2分数
    r2 = r2_score(y_true, y_pred)
    plt.text(0.05, 0.95, f'R² = {r2:.4f}', 
             transform=plt.gca().transAxes, 
             bbox=dict(facecolor='white', alpha=0.8))
    
    # 相似度热图
    # y_pred = y_pred.squeeze()
    print("True shape:", y_true.shape)
    print("Pred shape:", y_pred.shape)

    plt.subplot(1, 2, 2)
    # similarity = np.corrcoef(y_true, y_pred)
    y_true_flat = np.asarray(y_true).squeeze()
    y_pred_flat = np.asarray(y_pred).squeeze()
    similarity = np.corrcoef(y_true_flat, y_pred_flat)

    sns.heatmap(similarity, annot=True, cmap='coolwarm',
                xticklabels=['True', 'Pred'],
                yticklabels=['True', 'Pred'])
    plt.title('Similarity Heatmap')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_checkpoint(model, optimizer, scheduler, epoch, losses, calib_params, config, filename):
    """保存检查点"""
    os.makedirs(config['training_parameters']['checkpoint_dir'], exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'losses': losses,
        'calib_params': {k: v.item() for k, v in calib_params.items()},
        'config': config
    }, filename)

def load_checkpoint(filename):
    """加载检查点"""
    if os.path.exists(filename):
        return torch.load(filename)
    return None 