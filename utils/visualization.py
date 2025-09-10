"""
Visualization utilities for breast cancer classification analysis.
"""

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import os


class Visualizer:
    """Handles all visualization tasks."""
    
    def __init__(self, data):
        self.data = data
        plt.style.use('default')
    
    def plot_decision_tree(self, model, title, save_path=None):
        """Plot a decision tree."""
        plt.figure(figsize=(20, 10))
        plot_tree(
            model,
            filled=True,
            feature_names=self.data.feature_names,
            class_names=self.data.target_names,
            rounded=True,
            fontsize=8
        )
        plt.title(title, fontsize=16, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   Tree visualization saved: {save_path}")
        
        plt.show()
    
    def plot_hyperparameter_comparison(self, results, param_name, title, save_path=None):
        """Plot hyperparameter comparison."""
        if not results:
            return
            
        param_values = [r[param_name] for r in results]
        accuracies = [r['accuracy'] for r in results]
        mccs = [r['mcc'] for r in results]
        
        plt.figure(figsize=(12, 6))
        
        plt.plot(param_values, accuracies, marker='o', label='Accuracy', 
                color='blue', linewidth=2, markersize=8)
        plt.plot(param_values, mccs, marker='s', label='MCC', 
                color='red', linewidth=2, markersize=8)
        
        plt.xlabel(param_name.replace('_', ' ').title(), fontsize=12)
        plt.ylabel('Performance', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Add best performance annotations
        best_acc_idx = accuracies.index(max(accuracies))
        best_mcc_idx = mccs.index(max(mccs))
        
        plt.annotate(f'Best Accuracy: {max(accuracies):.4f}',
                    xy=(param_values[best_acc_idx], accuracies[best_acc_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.3),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   Plot saved: {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, results_dict, save_path=None):
        """Plot comparison of different models."""
        models = []
        accuracies = []
        mccs = []
        
        for model_name, results in results_dict.items():
            if 'best_model' in results:
                models.append(model_name)
                accuracies.append(results['best_model']['accuracy'])
                mccs.append(results['best_model']['mcc'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        bars1 = ax1.bar(models, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # MCC comparison
        bars2 = ax2.bar(models, mccs, color=['skyblue', 'lightgreen', 'salmon'])
        ax2.set_ylabel('Matthews Correlation Coefficient', fontsize=12)
        ax2.set_title('Model MCC Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, mcc in zip(bars2, mccs):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{mcc:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   Comparison plot saved: {save_path}")
        
        plt.show()
