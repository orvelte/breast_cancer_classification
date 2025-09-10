# Breast Cancer Classification: Comparative ML Analysis

A comprehensive machine learning analysis comparing the performance of Decision Trees, Random Forest, and k-Nearest Neighbors (k-NN) classifiers on the Wisconsin Breast Cancer dataset.

## 🎯 Project Overview

This project provides a systematic comparison of three popular machine learning algorithms for binary classification of breast cancer tumors (malignant vs. benign). The analysis includes:

- **Hyperparameter tuning** for optimal model performance
- **Comprehensive evaluation** using accuracy and Matthews Correlation Coefficient (MCC)
- **Visual analysis** of model performance and decision boundaries
- **Automated reporting** with detailed results and insights

## 📊 Dataset

The project uses the [Wisconsin Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) from scikit-learn:

- **569 samples** with 30 features each
- **Binary classification**: Malignant (0) vs. Benign (1)
- **Features**: Real-valued measurements of cell nuclei characteristics
- **No missing values** - ready for immediate analysis

## 🏗️ Project Structure

```
breast-cancer-classification/
├── main.py                 # Main execution script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── config/
│   └── config.yaml        # Configuration parameters
├── utils/
│   ├── __init__.py
│   ├── model_trainer.py   # Model training and evaluation
│   ├── visualization.py   # Plotting and visualization
│   └── config_loader.py   # Configuration management
└── results/
    ├── plots/             # Generated visualizations
    ├── models/            # Saved model objects
    └── analysis_report.md # Comprehensive analysis report
```

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. **Clone or download this repository**
   ```bash
   cd breast-cancer-classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis**
   ```bash
   python main.py
   ```

### Expected Output

The script will:
1. Load and prepare the breast cancer dataset
2. Train and evaluate multiple models
3. Generate performance visualizations
4. Create a comprehensive analysis report

Results are saved in the `results/` directory.

## 🧪 Analysis Components

### 1. Decision Tree Analysis
- **Default configuration** baseline performance
- **Max depth tuning** (depth=15) to control overfitting
- **Min samples split** optimization for better generalization
- **Criterion comparison**: Gini impurity, entropy, and log loss
- **Hyperparameter sweep** for min_samples_split (2-10)

### 2. Random Forest Analysis
- **Ensemble approach** with multiple decision trees
- **Default configuration** vs. **tuned parameters**
- **Min samples leaf** optimization for leaf node control
- **Individual tree visualization** from the forest

### 3. k-Nearest Neighbors (k-NN)
- **Distance metric comparison**: Euclidean vs. Manhattan
- **Neighborhood size optimization** (k=1 to k=30)
- **Performance analysis** across different k values

## 📈 Key Features

### Performance Metrics
- **Accuracy**: Overall correctness of predictions
- **Matthews Correlation Coefficient (MCC)**: Balanced metric for binary classification
- **Comparative analysis** across all models

### Visualizations
- **Hyperparameter performance curves**
- **Model comparison charts**
- **Decision tree structure plots**
- **Performance trend analysis**

### Automated Reporting
- **Executive summary** with best performing models
- **Detailed results** for each experiment
- **Key findings** and recommendations
- **Markdown format** for easy sharing

## ⚙️ Configuration

Modify `config/config.yaml` to customize:

```yaml
data:
  test_size: 0.3          # Train/test split ratio
  random_state: 42        # Reproducibility seed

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

## 📊 Sample Results

Based on typical runs, you can expect results similar to:

| Model | Accuracy | MCC |
|-------|----------|-----|
| **Random Forest** | 0.9649 | 0.9254 |
| **Decision Tree (tuned)** | 0.9415 | 0.8744 |
| **k-NN (optimized)** | 0.9357 | 0.8631 |

*Note: Results may vary slightly due to randomization in model training.*

## 🛠️ Customization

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

## 📋 Requirements

### Core Dependencies
- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Plotting and visualization
- **PyYAML**: Configuration file parsing

### Optional Dependencies
- **seaborn**: Enhanced statistical visualizations
- **jupyter**: Interactive notebook support
- **pytest**: Testing framework

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-analysis`)
3. Make your changes
4. Add tests if applicable
5. Commit your changes (`git commit -am 'Add new analysis feature'`)
6. Push to the branch (`git push origin feature/new-analysis`)
7. Create a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/breast-cancer-classification/issues) page
2. Create a new issue with detailed description
3. Include error messages and system information

## 🙏 Acknowledgments

- **Wisconsin Breast Cancer Dataset**: Dr. William H. Wolberg, University of Wisconsin
- **scikit-learn**: For providing excellent machine learning tools
- **Python community**: For the amazing ecosystem of scientific computing libraries

---

**Author**: Olivia Velte  
**Date**: September 2025  
**Version**: 1.0.0
