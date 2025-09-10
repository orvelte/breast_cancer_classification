# Breast Cancer Classification: Comparative ML Analysis

A systematic comparison of Decision Trees, Random Forest, and k-Nearest Neighbors classifiers on the Wisconsin Breast Cancer dataset.

## Project Overview

This project provides a comprehensive analysis of three machine learning algorithms for binary classification of breast cancer tumors (malignant vs. benign). The analysis includes hyperparameter tuning, performance evaluation using accuracy and Matthews Correlation Coefficient (MCC), and automated reporting.

## Dataset

The project uses the [Wisconsin Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) from scikit-learn:

- 569 samples with 30 features each
- Binary classification: Malignant (0) vs. Benign (1)
- Features: Real-valued measurements of cell nuclei characteristics
- No missing values

## Project Structure

```
breast-cancer-classification/
├── main.py                 # Main execution script
├── requirements.txt        # Python dependencies
├── config/
│   └── config.yaml        # Configuration parameters
├── utils/
│   ├── model_trainer.py   # Model training and evaluation
│   ├── visualization.py   # Plotting and visualization
│   └── config_loader.py   # Configuration management
└── results/
    ├── plots/             # Generated visualizations
    ├── models/            # Saved model objects
    └── analysis_report.md # Analysis report
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/orvelte/breast_cancer_classification.git
   cd breast-cancer-classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the analysis:
   ```bash
   python main.py
   ```

## Analysis Components

### Decision Tree Analysis
- Default configuration baseline performance
- Max depth tuning (depth=15) to control overfitting
- Min samples split optimization for better generalization
- Criterion comparison: Gini impurity, entropy, and log loss
- Hyperparameter sweep for min_samples_split (2-10)

### Random Forest Analysis
- Ensemble approach with multiple decision trees
- Default configuration vs. tuned parameters
- Min samples leaf optimization for leaf node control
- Individual tree visualization from the forest

### k-Nearest Neighbors (k-NN)
- Distance metric comparison: Euclidean vs. Manhattan
- Neighborhood size optimization (k=1 to k=30)
- Performance analysis across different k values

## Key Features

- **Performance Metrics**: Accuracy and Matthews Correlation Coefficient (MCC)
- **Visualizations**: Hyperparameter performance curves, model comparison charts, decision tree structure plots
- **Automated Reporting**: Executive summary with best performing models and detailed results
- **Configuration Management**: YAML-based configuration for easy parameter tuning

## Configuration

Modify `config/config.yaml` to customize parameters:

```yaml
data:
  test_size: 0.3
  random_state: 42

models:
  decision_tree:
    max_depth: 15
    criteria: ['gini', 'entropy', 'log_loss']
    min_samples_split_range: [2, 10]
  
  random_forest:
    n_estimators: 100
    min_samples_leaf: 105
  
  knn:
    n_neighbors: 30
    metrics: ['euclidean', 'manhattan']
    k_range: [1, 30]
```

## Expected Results

Typical performance results:

| Model | Accuracy | MCC |
|-------|----------|-----|
| Random Forest | 0.9649 | 0.9254 |
| Decision Tree (tuned) | 0.9415 | 0.8744 |
| k-NN (optimized) | 0.9357 | 0.8631 |

*Note: Results may vary due to randomization in model training.*

## Requirements

### Core Dependencies
- numpy >= 1.21.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.4.0
- PyYAML >= 6.0

### Optional Dependencies
- seaborn >= 0.11.0
- jupyter >= 1.0.0
- pytest >= 6.0.0

## Customization

### Adding New Models
1. Extend `ModelTrainer` class in `utils/model_trainer.py`
2. Add model configuration to `config/config.yaml`
3. Update main analysis loop in `main.py`

### Custom Visualizations
1. Add new plotting methods to `Visualizer` class
2. Call from main script or create separate visualization scripts

### Different Datasets
1. Modify data loading section in `main.py`
2. Ensure feature names and target names are properly set
3. Adjust configuration parameters as needed

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-analysis`)
3. Make your changes
4. Add tests if applicable
5. Commit your changes (`git commit -am 'Add new analysis feature'`)
6. Push to the branch (`git push origin feature/new-analysis`)
7. Create a Pull Request

## License

This project is open source and available under the MIT License.

## Support

For issues or questions:
1. Check the [Issues](https://github.com/orvelte/breast_cancer_classification/issues) page
2. Create a new issue with detailed description
3. Include error messages and system information

## Acknowledgments

- Wisconsin Breast Cancer Dataset: Dr. William H. Wolberg, University of Wisconsin
- scikit-learn: Machine learning tools
- Python community: Scientific computing libraries

---

**Author**: Olivia Velte  
**Date**: September 2025  
**Version**: 1.0.0
