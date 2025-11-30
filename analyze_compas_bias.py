"""
COMPAS Recidivism Dataset Bias Analysis
Using AI Fairness 360 (AIF360) to analyze racial bias in risk scores
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_compas_data():
    """
    Load COMPAS dataset from AIF360
    """
    from aif360.datasets import CompasDataset
    
    # Load the COMPAS dataset
    compas_dataset = CompasDataset(
        protected_attribute_names=['race'],
        privileged_classes=[['Caucasian']],
        features_to_drop=['sex', 'age_cat', 'c_charge_degree', 'c_charge_desc']
    )
    
    return compas_dataset

def prepare_data(compas_dataset):
    """
    Split data into train/test sets
    """
    train, test = compas_dataset.split([0.7], shuffle=True, seed=42)
    return train, test

def train_model(train_dataset):
    """
    Train a logistic regression model on the training data
    """
    X_train = train_dataset.features
    y_train = train_dataset.labels.ravel()
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler

def evaluate_bias(dataset, model, scaler, dataset_name="Dataset"):
    """
    Evaluate bias metrics for a given dataset
    """
    X = dataset.features
    y_true = dataset.labels.ravel()
    
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)
    
    # Create a binary label dataset with predictions
    pred_dataset = dataset.copy()
    pred_dataset.labels = y_pred.reshape(-1, 1)
    
    # Calculate bias metrics
    metric = BinaryLabelDatasetMetric(
        dataset,
        unprivileged_groups=[{'race': 0}],
        privileged_groups=[{'race': 1}]
    )
    
    classification_metric = ClassificationMetric(
        dataset,
        pred_dataset,
        unprivileged_groups=[{'race': 0}],
        privileged_groups=[{'race': 1}]
    )
    
    return {
        'dataset_name': dataset_name,
        'base_rate': metric.base_rate(),
        'statistical_parity_difference': metric.statistical_parity_difference(),
        'equal_opportunity_difference': classification_metric.equal_opportunity_difference(),
        'average_odds_difference': classification_metric.average_odds_difference(),
        'false_positive_rate_difference': classification_metric.false_positive_rate_difference(),
        'false_negative_rate_difference': classification_metric.false_negative_rate_difference(),
        'true_positive_rate_unprivileged': classification_metric.true_positive_rate(False),
        'true_positive_rate_privileged': classification_metric.true_positive_rate(True),
        'false_positive_rate_unprivileged': classification_metric.false_positive_rate(False),
        'false_positive_rate_privileged': classification_metric.false_positive_rate(True),
    }

def visualize_bias_metrics(results_dict):
    """
    Create visualizations for bias metrics
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Extract data for visualization
    datasets = list(results_dict.keys())
    metrics = ['statistical_parity_difference', 'equal_opportunity_difference', 
               'average_odds_difference', 'false_positive_rate_difference']
    
    # 1. False Positive Rate Comparison
    ax1 = axes[0, 0]
    unpriv_fpr = [results_dict[d]['false_positive_rate_unprivileged'] for d in datasets]
    priv_fpr = [results_dict[d]['false_positive_rate_privileged'] for d in datasets]
    x = np.arange(len(datasets))
    width = 0.35
    ax1.bar(x - width/2, unpriv_fpr, width, label='Unprivileged (Non-Caucasian)', color='#e74c3c')
    ax1.bar(x + width/2, priv_fpr, width, label='Privileged (Caucasian)', color='#3498db')
    ax1.set_xlabel('Dataset')
    ax1.set_ylabel('False Positive Rate')
    ax1.set_title('False Positive Rate by Race Group')
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. True Positive Rate Comparison
    ax2 = axes[0, 1]
    unpriv_tpr = [results_dict[d]['true_positive_rate_unprivileged'] for d in datasets]
    priv_tpr = [results_dict[d]['true_positive_rate_privileged'] for d in datasets]
    ax2.bar(x - width/2, unpriv_tpr, width, label='Unprivileged (Non-Caucasian)', color='#e74c3c')
    ax2.bar(x + width/2, priv_tpr, width, label='Privileged (Caucasian)', color='#3498db')
    ax2.set_xlabel('Dataset')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('True Positive Rate by Race Group')
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Key Bias Metrics Comparison
    ax3 = axes[1, 0]
    metric_names = ['Statistical Parity\nDifference', 'Equal Opportunity\nDifference', 
                    'Average Odds\nDifference', 'FPR Difference']
    metric_values = []
    for metric in ['statistical_parity_difference', 'equal_opportunity_difference',
                     'average_odds_difference', 'false_positive_rate_difference']:
        values = [results_dict[d][metric] for d in datasets]
        metric_values.append(values)
    
    x_pos = np.arange(len(metric_names))
    for i, dataset in enumerate(datasets):
        offset = (i - len(datasets)/2 + 0.5) * width / len(datasets)
        ax3.bar(x_pos + offset, [metric_values[j][i] for j in range(len(metric_names))], 
                width/len(datasets), label=dataset, alpha=0.8)
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax3.set_xlabel('Bias Metric')
    ax3.set_ylabel('Difference (0 = Fair)')
    ax3.set_title('Bias Metrics Comparison')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(metric_names)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. FPR Disparity (Main focus)
    ax4 = axes[1, 1]
    fpr_diff = [results_dict[d]['false_positive_rate_difference'] for d in datasets]
    colors = ['#e74c3c' if diff > 0 else '#3498db' for diff in fpr_diff]
    bars = ax4.bar(datasets, fpr_diff, color=colors, alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='--', linewidth=2)
    ax4.set_xlabel('Dataset')
    ax4.set_ylabel('False Positive Rate Difference')
    ax4.set_title('False Positive Rate Disparity\n(Positive = Higher FPR for Unprivileged)')
    ax4.set_xticklabels(datasets, rotation=45, ha='right')
    ax4.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom' if height > 0 else 'top')
    
    plt.tight_layout()
    plt.savefig('bias_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("Visualizations saved to 'bias_analysis_visualizations.png'")
    plt.show()

def apply_reweighing(train_dataset):
    """
    Apply reweighing preprocessing to mitigate bias
    """
    RW = Reweighing(unprivileged_groups=[{'race': 0}],
                    privileged_groups=[{'race': 1}])
    train_dataset_reweighed = RW.fit_transform(train_dataset)
    return train_dataset_reweighed, RW

def print_metrics_summary(results_dict):
    """
    Print a summary of bias metrics
    """
    print("\n" + "="*80)
    print("BIAS ANALYSIS SUMMARY")
    print("="*80)
    
    for dataset_name, metrics in results_dict.items():
        print(f"\n{dataset_name}:")
        print(f"  Statistical Parity Difference: {metrics['statistical_parity_difference']:.4f}")
        print(f"  Equal Opportunity Difference: {metrics['equal_opportunity_difference']:.4f}")
        print(f"  Average Odds Difference: {metrics['average_odds_difference']:.4f}")
        print(f"  False Positive Rate Difference: {metrics['false_positive_rate_difference']:.4f}")
        print(f"  False Negative Rate Difference: {metrics['false_negative_rate_difference']:.4f}")
        print(f"\n  Unprivileged Group (Non-Caucasian):")
        print(f"    True Positive Rate: {metrics['true_positive_rate_unprivileged']:.4f}")
        print(f"    False Positive Rate: {metrics['false_positive_rate_unprivileged']:.4f}")
        print(f"\n  Privileged Group (Caucasian):")
        print(f"    True Positive Rate: {metrics['true_positive_rate_privileged']:.4f}")
        print(f"    False Positive Rate: {metrics['false_positive_rate_privileged']:.4f}")

def main():
    """
    Main analysis pipeline
    """
    print("Loading COMPAS dataset...")
    compas_dataset = load_compas_data()
    
    print("Preparing train/test split...")
    train, test = prepare_data(compas_dataset)
    
    print("Training baseline model...")
    model_baseline, scaler = train_model(train)
    
    print("Evaluating baseline model bias...")
    baseline_results = evaluate_bias(test, model_baseline, scaler, "Baseline")
    
    print("Applying reweighing preprocessing...")
    train_reweighed, rw_transformer = apply_reweighing(train)
    
    print("Training model with reweighing...")
    model_reweighed, scaler_reweighed = train_model(train_reweighed)
    
    print("Evaluating reweighed model bias...")
    reweighed_results = evaluate_bias(test, model_reweighed, scaler_reweighed, "After Reweighing")
    
    # Compile results
    results = {
        "Baseline": baseline_results,
        "After Reweighing": reweighed_results
    }
    
    print_metrics_summary(results)
    
    print("\nGenerating visualizations...")
    visualize_bias_metrics(results)
    
    return results

if __name__ == "__main__":
    results = main()

