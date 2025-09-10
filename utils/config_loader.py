"""
Configuration loader for breast cancer classification project.
"""

import yaml
import os
from pathlib import Path


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    
    if not config_path.exists():
        # Return default configuration if file doesn't exist
        return get_default_config()
    
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    return config


def get_default_config():
    """Return default configuration."""
    return {
        'data': {
            'test_size': 0.3,
            'random_state': 42
        },
        'models': {
            'decision_tree': {
                'max_depth': 15,
                'min_samples_split': 5,
                'criteria': ['gini', 'entropy', 'log_loss'],
                'min_samples_split_range': [2, 10]
            },
            'random_forest': {
                'min_samples_leaf': 105,
                'n_estimators': 100
            },
            'knn': {
                'n_neighbors': 30,
                'metrics': ['euclidean', 'manhattan'],
                'k_range': [1, 30]
            }
        },
        'visualization': {
            'figure_size': [10, 6],
            'dpi': 300,
            'save_plots': True
        }
    }
