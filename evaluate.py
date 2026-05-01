"""
Evaluation and Visualization Module
Comprehensive evaluation metrics and visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate and visualize model performance"""
    
    def __init__(self, output_dir='outputs', class_names=None):
        """
        Initialize evaluator
        
        Args:
            output_dir: Directory to save visualizations
            class_names: List of class names
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = class_names or [f"Class_{i}" for i in range(26)]
        self.metrics = {}
    
    def evaluate_model(self, y_true, y_pred, model_name='Model'):
        """
        Evaluate model performance
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of model
            
        Returns:
            Dictionary with metrics
        """
        logger.info(f"\nEvaluating {model_name}")
        all_labels = list(range(len(self.class_names)))
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision_macro = precision_score(y_true, y_pred, labels=all_labels, average='macro', zero_division=0)
        recall_macro = recall_score(y_true, y_pred, labels=all_labels, average='macro', zero_division=0)
        f1_macro = f1_score(y_true, y_pred, labels=all_labels, average='macro', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=range(len(self.class_names)))
        
        metrics = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'y_true': y_true,
            'y_pred': y_pred
        }
        
        self.metrics[model_name] = metrics
        
        # Print report
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision (macro): {precision_macro:.4f}")
        logger.info(f"Recall (macro): {recall_macro:.4f}")
        logger.info(f"F1-score (macro): {f1_macro:.4f}")
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, figsize=(10, 8)):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of model
            figsize: Figure size
        """
        logger.info(f"Plotting confusion matrix for {model_name}")
        
        cm = confusion_matrix(y_true, y_pred, labels=range(len(self.class_names)))
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        
        # Labels
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_xticks(range(len(self.class_names)))
        ax.set_yticks(range(len(self.class_names)))
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.set_yticklabels(self.class_names)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count')
        
        # Add text annotations (for smaller confusion matrices)
        if len(self.class_names) <= 26:
            for i in range(len(self.class_names)):
                for j in range(len(self.class_names)):
                    text = ax.text(j, i, cm[i, j],
                                  ha="center", va="center",
                                  color="white" if cm[i, j] > cm.max() / 2 else "black",
                                  fontsize=8)
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / f'confusion_matrix_{model_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def plot_training_history(self, history, model_name='CNN', figsize=(12, 4)):
        """
        Plot CNN training history
        
        Args:
            history: Keras training history object
            model_name: Name of model
            figsize: Figure size
        """
        logger.info(f"Plotting training history for {model_name}")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.set_title(f'{model_name} - Training vs Validation Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title(f'{model_name} - Training vs Validation Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / f'training_history_{model_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def plot_accuracy_comparison(self, model_accuracies, figsize=(10, 6)):
        """
        Plot accuracy comparison across models
        
        Args:
            model_accuracies: Dictionary {model_name: accuracy}
            figsize: Figure size
        """
        logger.info("Plotting accuracy comparison")
        
        models = list(model_accuracies.keys())
        accuracies = list(model_accuracies.values())
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(models, accuracies, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        
        # Labels
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Accuracy Comparison')
        ax.set_ylim([0, 1.0])
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom')
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / 'accuracy_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def plot_metrics_comparison(self, model_metrics, figsize=(12, 6)):
        """
        Plot precision, recall, F1 comparison
        
        Args:
            model_metrics: Dictionary {model_name: {metric_name: value}}
            figsize: Figure size
        """
        logger.info("Plotting metrics comparison")
        
        models = list(model_metrics.keys())
        metrics_names = ['precision_macro', 'recall_macro', 'f1_macro']
        
        x = np.arange(len(models))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=figsize)
        
        for i, metric_name in enumerate(metrics_names):
            values = [model_metrics[m].get(metric_name, 0) for m in models]
            ax.bar(x + i*width, values, width, label=metric_name.replace('_', ' ').title())
        
        ax.set_ylabel('Score')
        ax.set_title('Model Metrics Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / 'metrics_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def plot_training_time_comparison(self, training_times, figsize=(10, 6)):
        """
        Plot training time comparison
        
        Args:
            training_times: Dictionary {model_name: training_time_seconds}
            figsize: Figure size
        """
        logger.info("Plotting training time comparison")
        
        models = list(training_times.keys())
        times = list(training_times.values())
        
        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(models, times, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        
        ax.set_ylabel('Training Time (seconds)')
        ax.set_title('Model Training Time Comparison')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}s',
                   ha='center', va='bottom')
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / 'training_time_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def plot_per_class_metrics(self, y_true, y_pred, model_name, figsize=(12, 6)):
        """
        Plot per-class precision, recall, F1
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of model
            figsize: Figure size
        """
        logger.info(f"Plotting per-class metrics for {model_name}")
        
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        x = np.arange(len(self.class_names))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.bar(x - width, precision, width, label='Precision')
        ax.bar(x, recall, width, label='Recall')
        ax.bar(x + width, f1, width, label='F1-score')
        
        ax.set_ylabel('Score')
        ax.set_xlabel('Class')
        ax.set_title(f'{model_name} - Per-Class Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_names, rotation=45)
        ax.legend()
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / f'per_class_metrics_{model_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved to {save_path}")
        plt.close()
    
    def generate_report(self, results, training_times):
        """
        Generate comprehensive evaluation report
        
        Args:
            results: Dictionary {model_name: {accuracy, training_time, ...}}
            training_times: Dictionary {model_name: time}
        """
        logger.info("\n" + "="*60)
        logger.info("COMPREHENSIVE EVALUATION REPORT")
        logger.info("="*60)
        
        # Summary table
        logger.info("\nModel Performance Summary:")
        logger.info("-" * 60)
        logger.info(f"{'Model':<15} {'Accuracy':<15} {'Training Time':<15}")
        logger.info("-" * 60)
        
        for model_name, metrics in results.items():
            acc = metrics.get('accuracy', 0)
            time_taken = training_times.get(model_name, 0)
            logger.info(f"{model_name:<15} {acc:>14.4f} {time_taken:>13.2f}s")
        
        # Best model
        best_model = max(results.items(), key=lambda x: x[1].get('accuracy', 0))
        logger.info("-" * 60)
        logger.info(f"Best Model: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.4f})")
        
        # Detailed analysis
        logger.info("\n" + "="*60)
        logger.info("DETAILED ANALYSIS")
        logger.info("="*60)
        
        for model_name in results:
            metrics = results[model_name]
            logger.info(f"\n{model_name}:")
            logger.info(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
            logger.info(f"  Precision: {metrics.get('precision_macro', 0):.4f}")
            logger.info(f"  Recall: {metrics.get('recall_macro', 0):.4f}")
            logger.info(f"  F1-score: {metrics.get('f1_macro', 0):.4f}")
            logger.info(f"  Training Time: {training_times.get(model_name, 0):.2f}s")


if __name__ == "__main__":
    # Test evaluator
    evaluator = ModelEvaluator(output_dir='outputs', class_names=[chr(65+i) for i in range(26)])
    
    # Test data
    y_true = np.random.randint(0, 26, 100)
    y_pred = np.random.randint(0, 26, 100)
    
    # Evaluate
    metrics = evaluator.evaluate_model(y_true, y_pred, 'Test Model')
    
    # Plot
    evaluator.plot_confusion_matrix(y_true, y_pred, 'Test Model')
