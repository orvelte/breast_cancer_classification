"""
Model training and evaluation utilities for breast cancer classification.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef


class ModelTrainer:
    """Handles training and evaluation of different ML models."""
    
    def __init__(self, X_train, X_test, y_train, y_test, data):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.data = data
    
    def evaluate_model(self, model, description="Model"):
        """Evaluate a trained model and return metrics."""
        y_pred = model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)
        mcc = matthews_corrcoef(self.y_test, y_pred)
        
        print(f"   {description}:")
        print(f"     Accuracy: {accuracy:.4f}")
        print(f"     MCC: {mcc:.4f}")
        
        return {
            'model': model,
            'accuracy': accuracy,
            'mcc': mcc,
            'description': description,
            'predictions': y_pred
        }
    
    def analyze_decision_trees(self, config):
        """Comprehensive Decision Tree analysis."""
        results = {'individual_results': [], 'hyperparameter_results': []}
        
        # 1. Default Decision Tree
        dt_default = DecisionTreeClassifier(random_state=42)
        dt_default.fit(self.X_train, self.y_train)
        result = self.evaluate_model(dt_default, "Default Decision Tree")
        results['individual_results'].append(result)
        
        # 2. Max depth experiment
        dt_depth = DecisionTreeClassifier(max_depth=config['max_depth'], random_state=42)
        dt_depth.fit(self.X_train, self.y_train)
        result = self.evaluate_model(dt_depth, f"Decision Tree (max_depth={config['max_depth']})")
        results['individual_results'].append(result)
        
        # 3. Min samples split experiment
        dt_split = DecisionTreeClassifier(min_samples_split=config['min_samples_split'], random_state=42)
        dt_split.fit(self.X_train, self.y_train)
        result = self.evaluate_model(dt_split, f"Decision Tree (min_samples_split={config['min_samples_split']})")
        results['individual_results'].append(result)
        
        # 4. Criterion experiments
        for criterion in config['criteria']:
            dt_criterion = DecisionTreeClassifier(criterion=criterion, random_state=42)
            dt_criterion.fit(self.X_train, self.y_train)
            result = self.evaluate_model(dt_criterion, f"Decision Tree (criterion={criterion})")
            results['individual_results'].append(result)
        
        # 5. Hyperparameter sweep for min_samples_split
        print(f"   Hyperparameter sweep (min_samples_split: {config['min_samples_split_range'][0]}-{config['min_samples_split_range'][1]}):")
        for min_split in range(config['min_samples_split_range'][0], config['min_samples_split_range'][1] + 1):
            dt_hp = DecisionTreeClassifier(min_samples_split=min_split, random_state=42)
            dt_hp.fit(self.X_train, self.y_train)
            
            y_pred = dt_hp.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            mcc = matthews_corrcoef(self.y_test, y_pred)
            
            results['hyperparameter_results'].append({
                'min_samples_split': min_split,
                'accuracy': accuracy,
                'mcc': mcc
            })
        
        return results
    
    def analyze_random_forest(self, config):
        """Random Forest analysis."""
        results = {'individual_results': []}
        
        # 1. Default Random Forest
        rf_default = RandomForestClassifier(random_state=42)
        rf_default.fit(self.X_train, self.y_train)
        result = self.evaluate_model(rf_default, "Default Random Forest")
        results['individual_results'].append(result)
        results['best_model'] = result
        
        # 2. Min samples leaf experiment
        if 'min_samples_leaf' in config:
            rf_leaf = RandomForestClassifier(
                min_samples_leaf=config['min_samples_leaf'], 
                random_state=42
            )
            rf_leaf.fit(self.X_train, self.y_train)
            result = self.evaluate_model(rf_leaf, f"Random Forest (min_samples_leaf={config['min_samples_leaf']})")
            results['individual_results'].append(result)
        
        # Store best performing model
        results['best_model'] = max(results['individual_results'], key=lambda x: x['accuracy'])
        
        return results
    
    def analyze_knn(self, config):
        """k-NN analysis with hyperparameter tuning."""
        results = {'individual_results': [], 'hyperparameter_results': []}
        
        # 1. Default k-NN
        knn_default = KNeighborsClassifier(n_neighbors=config['n_neighbors'])
        knn_default.fit(self.X_train, self.y_train)
        result = self.evaluate_model(knn_default, f"k-NN (k={config['n_neighbors']})")
        results['individual_results'].append(result)
        
        # 2. Distance metric experiments
        for metric in config['metrics']:
            knn_metric = KNeighborsClassifier(
                n_neighbors=config['n_neighbors'], 
                metric=metric
            )
            knn_metric.fit(self.X_train, self.y_train)
            result = self.evaluate_model(knn_metric, f"k-NN (k={config['n_neighbors']}, metric={metric})")
            results['individual_results'].append(result)
        
        # 3. Hyperparameter sweep for k
        print(f"   Hyperparameter sweep (k: {config['k_range'][0]}-{config['k_range'][1]}):")
        for k in range(config['k_range'][0], config['k_range'][1] + 1):
            knn_hp = KNeighborsClassifier(n_neighbors=k)
            knn_hp.fit(self.X_train, self.y_train)
            
            y_pred = knn_hp.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            mcc = matthews_corrcoef(self.y_test, y_pred)
            
            results['hyperparameter_results'].append({
                'n_neighbors': k,
                'accuracy': accuracy,
                'mcc': mcc
            })
        
        return results
