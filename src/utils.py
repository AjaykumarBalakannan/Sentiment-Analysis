"""
Utility functions for RNN sentiment classification project.
"""
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime


def set_seed(seed=42):
    """Fix random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_hardware_info():
    """Get hardware information for reporting."""
    info = {
        'device': 'CPU',
        'cuda_available': torch.cuda.is_available(),
        'cpu_count': os.cpu_count(),
    }
    if torch.cuda.is_available():
        info['device'] = 'CUDA'
        info['cuda_device'] = torch.cuda.get_device_name(0)
        info['cuda_memory'] = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    return info


def plot_accuracy_f1_vs_sequence_length(results_df, save_path):
    """Plot accuracy and F1-score vs sequence length."""
    if results_df.empty:
        print("Warning: No results to plot")
        return
    
    seq_lengths = sorted(results_df['Seq Length'].unique())
    architectures = results_df['Model'].unique()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for arch in architectures:
        arch_data = results_df[results_df['Model'] == arch]
        accuracies = []
        f1_scores = []
        
        for seq_len in seq_lengths:
            seq_data = arch_data[arch_data['Seq Length'] == seq_len]
            if not seq_data.empty:
                # Take the best result for this architecture and sequence length
                best_idx = seq_data['Accuracy'].idxmax()
                accuracies.append(seq_data.loc[best_idx, 'Accuracy'])
                f1_scores.append(seq_data.loc[best_idx, 'F1'])
            else:
                accuracies.append(None)
                f1_scores.append(None)
        
        # Filter out None values for plotting
        valid_seq = [s for s, a in zip(seq_lengths, accuracies) if a is not None]
        valid_acc = [a for a in accuracies if a is not None]
        valid_f1 = [f for f in f1_scores if f is not None]
        
        if valid_acc:  # Only plot if we have valid data
            ax1.plot(valid_seq, valid_acc, marker='o', label=arch, linewidth=2)
            ax2.plot(valid_seq, valid_f1, marker='s', label=arch, linewidth=2)
    
    ax1.set_xlabel('Sequence Length', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Accuracy vs Sequence Length', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Sequence Length', fontsize=12)
    ax2.set_ylabel('F1-Score', fontsize=12)
    ax2.set_title('F1-Score vs Sequence Length', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_training_loss(train_losses_best, train_losses_worst, save_path):
    """Plot training loss vs epochs for best and worst models."""
    if not train_losses_best and not train_losses_worst:
        print("Warning: No training loss data to plot")
        return
    
    plt.figure(figsize=(10, 6))
    
    if train_losses_best:
        epochs_best = range(1, len(train_losses_best) + 1)
        plt.plot(epochs_best, train_losses_best, label='Best Model', 
                linewidth=2, marker='o', markersize=4)
    
    if train_losses_worst:
        epochs_worst = range(1, len(train_losses_worst) + 1)
        plt.plot(epochs_worst, train_losses_worst, label='Worst Model', 
                linewidth=2, marker='s', markersize=4)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Training Loss vs Epochs', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_metrics_to_csv(results, save_path):
    """Save experiment results to CSV file."""
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    print(f"Metrics saved to {save_path}")

