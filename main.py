#!/usr/bin/env python3
"""
Breast Cancer Classification: Comparative Analysis of ML Models

This script compares the performance of Decision Trees, Random Forest, and k-NN
classifiers on the Wisconsin Breast Cancer dataset.

Author: Olivia Velte
Date: September 2025
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Add utils to path
sys.path.append(str(Path(__file__).parent / 'utils'))

from model_trainer import ModelTrainer
from visualization import Visualizer
from config_loader import load_config

warnings.filterwarnings('ignore', category=FutureWarning)


def main():
    """Main execution function."""
    print("=" * 60)
    print("BREAST CANCER CLASSIFICATION: COMPARATIVE ML ANALYSIS")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    
    # Create results directories
    os.makedirs('results/plots', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)
    
    # Load and prepare data
    print("\n1. Loading and preparing data...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Features: {len(data.feature_names)}")
    print(f"   Classes: {list(data.target_names)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )
    
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples: {X_test.shape[0]}")
    
    # Initialize trainer and visualizer
    trainer = ModelTrainer(X_train, X_test, y_train, y_test, data)
    visualizer = Visualizer(data)
    
    # Run analyses
    print("\n2. Decision Tree Analysis")
    print("-" * 30)
    dt_results = trainer.analyze_decision_trees(config['models']['decision_tree'])
    
    print("\n3. Random Forest Analysis")
    print("-" * 30)
    rf_results = trainer.analyze_random_forest(config['models']['random_forest'])
    
    print("\n4. k-NN Analysis")
    print("-" * 30)
    knn_results = trainer.analyze_knn(config['models']['knn'])
    
    # Generate visualizations
    print("\n5. Generating visualizations...")
    visualizer.plot_hyperparameter_comparison(
        dt_results['hyperparameter_results'], 
        'min_samples_split', 
        'Decision Tree Performance vs. min_samples_split',
        'results/plots/dt_hyperparameter_comparison.png'
    )
    
    visualizer.plot_hyperparameter_comparison(
        knn_results['hyperparameter_results'], 
        'n_neighbors', 
        'k-NN Performance vs. n_neighbors',
        'results/plots/knn_hyperparameter_comparison.png'
    )
    
    # Generate summary report
    print("\n6. Generating summary report...")
    generate_summary_report(dt_results, rf_results, knn_results)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("Results saved in 'results/' directory")
    print("=" * 60)


def generate_summary_report(dt_results, rf_results, knn_results):
    """Generate a comprehensive summary report."""
    report = []
    report.append("# Breast Cancer Classification: Model Comparison Report\n")
    
    report.append("## Executive Summary\n")
    report.append("This analysis compared three machine learning algorithms on the Wisconsin Breast Cancer dataset:\n")
    report.append("- Decision Trees (with hyperparameter tuning)")
    report.append("- Random Forest")
    report.append("- k-Nearest Neighbors (k-NN)\n")
    
    report.append("## Best Model Performance\n")
    
    # Find best models
    best_dt = max(dt_results['individual_results'], key=lambda x: x['accuracy'])
    best_rf = rf_results['best_model']
    best_knn = max(knn_results['individual_results'], key=lambda x: x['accuracy'])
    
    models_summary = [
        ("Decision Tree", best_dt['accuracy'], best_dt['mcc']),
        ("Random Forest", best_rf['accuracy'], best_rf['mcc']),
        ("k-NN", best_knn['accuracy'], best_knn['mcc'])
    ]
    
    report.append("| Model | Accuracy | MCC |")
    report.append("|-------|----------|-----|")
    for name, acc, mcc in models_summary:
        report.append(f"| {name} | {acc:.4f} | {mcc:.4f} |")
    
    report.append("\n## Key Findings\n")
    
    # Determine best overall model
    best_overall = max(models_summary, key=lambda x: x[1])
    report.append(f"- **Best performing model**: {best_overall[0]} (Accuracy: {best_overall[1]:.4f})")
    
    # Add hyperparameter insights
    if 'hyperparameter_results' in dt_results:
        best_hp = max(dt_results['hyperparameter_results'], key=lambda x: x['accuracy'])
        report.append(f"- **Optimal Decision Tree min_samples_split**: {best_hp['min_samples_split']}")
    
    if 'hyperparameter_results' in knn_results:
        best_knn_hp = max(knn_results['hyperparameter_results'], key=lambda x: x['accuracy'])
        report.append(f"- **Optimal k-NN neighbors**: {best_knn_hp['n_neighbors']}")
    
    report.append(f"\n## Model Details\n")
    report.append("### Decision Tree Experiments:")
    for result in dt_results['individual_results']:
        report.append(f"- {result['description']}: Accuracy = {result['accuracy']:.4f}, MCC = {result['mcc']:.4f}")
    
    report.append(f"\n### Random Forest:")
    report.append(f"- Default RF: Accuracy = {best_rf['accuracy']:.4f}, MCC = {best_rf['mcc']:.4f}")
    
    report.append(f"\n### k-NN Experiments:")
    for result in knn_results['individual_results']:
        report.append(f"- {result['description']}: Accuracy = {result['accuracy']:.4f}, MCC = {result['mcc']:.4f}")
    
    # Save report
    with open('results/analysis_report.md', 'w') as f:
        f.write('\n'.join(report))


if __name__ == "__main__":
    main()
