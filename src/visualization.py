import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
import streamlit as st

class Visualizer:
    def __init__(self):
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_model_comparison(self, results_dict, metric='accuracy'):
        """Create a bar plot comparing different models"""
        models = list(results_dict.keys())
        values = [results_dict[model][metric] for model in models]
        
        fig = go.Figure(data=[
            go.Bar(
                x=models,
                y=values,
                text=[f'{v:.3f}' for v in values],
                textposition='auto',
                marker_color='lightblue'
            )
        ])
        
        fig.update_layout(
            title=f'Model Comparison - {metric.title()}',
            xaxis_title='Models',
            yaxis_title=metric.title(),
            template='plotly_white'
        )
        
        return fig
    
    def plot_confusion_matrix(self, cm, model_name, class_names=['Normal', 'COPD']):
        """Plot confusion matrix"""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax)
        
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        return fig
    
    def plot_roc_curves(self, results_dict):
        """Plot ROC curves for multiple models"""
        fig = go.Figure()
        
        for model_name, results in results_dict.items():
            if 'y_true' in results and 'probabilities' in results:
                y_true = results['y_true']
                y_proba = results['probabilities']
                
                fpr, tpr, _ = roc_curve(y_true, y_proba)
                roc_auc = auc(fpr, tpr)
                
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode='lines',
                    name=f'{model_name} (AUC = {roc_auc:.3f})',
                    line=dict(width=2)
                ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='black')
        ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            template='plotly_white',
            width=700,
            height=500
        )
        
        return fig
    
    def plot_feature_importance(self, model, feature_names, top_n=10):
        """Plot feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]
            
            fig = go.Figure(data=[
                go.Bar(
                    x=[feature_names[i] for i in indices],
                    y=[importances[i] for i in indices],
                    marker_color='lightcoral'
                )
            ])
            
            fig.update_layout(
                title='Feature Importance',
                xaxis_title='Features',
                yaxis_title='Importance',
                template='plotly_white',
                xaxis_tickangle=-45
            )
            
            return fig
        else:
            return None
    
    def plot_training_history(self, history, model_name):
        """Plot CNN training history"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy', 'Loss', 'AUC', 'Precision'),
            vertical_spacing=0.1
        )
        
        epochs = range(1, len(history.history['accuracy']) + 1)
        
        # Accuracy
        fig.add_trace(go.Scatter(x=list(epochs), y=history.history['accuracy'], 
                                mode='lines', name='Train Acc', line=dict(color='blue')), 
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=list(epochs), y=history.history['val_accuracy'], 
                                mode='lines', name='Val Acc', line=dict(color='red')), 
                      row=1, col=1)
        
        # Loss
        fig.add_trace(go.Scatter(x=list(epochs), y=history.history['loss'], 
                                mode='lines', name='Train Loss', line=dict(color='blue')), 
                      row=1, col=2)
        fig.add_trace(go.Scatter(x=list(epochs), y=history.history['val_loss'], 
                                mode='lines', name='Val Loss', line=dict(color='red')), 
                      row=1, col=2)
        
        # AUC
        if 'auc' in history.history:
            fig.add_trace(go.Scatter(x=list(epochs), y=history.history['auc'], 
                                    mode='lines', name='Train AUC', line=dict(color='blue')), 
                          row=2, col=1)
            fig.add_trace(go.Scatter(x=list(epochs), y=history.history['val_auc'], 
                                    mode='lines', name='Val AUC', line=dict(color='red')), 
                          row=2, col=1)
        
        # Precision
        if 'precision' in history.history:
            fig.add_trace(go.Scatter(x=list(epochs), y=history.history['precision'], 
                                    mode='lines', name='Train Precision', line=dict(color='blue')), 
                          row=2, col=2)
            fig.add_trace(go.Scatter(x=list(epochs), y=history.history['val_precision'], 
                                    mode='lines', name='Val Precision', line=dict(color='red')), 
                          row=2, col=2)
        
        fig.update_layout(
            title=f'Training History - {model_name}',
            template='plotly_white',
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_dataset_distribution(self, data_dict):
        """Plot dataset distribution"""
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "xy"}, {"type": "domain"}]],
            subplot_titles=("Dataset Sizes", "Class Distribution")
        )
        
        # Dataset sizes
        datasets = list(data_dict.keys())
        sizes = [len(data_dict[dataset]) for dataset in datasets]
        
        fig.add_trace(go.Bar(x=datasets, y=sizes, name="Dataset Size"), row=1, col=1)
        
        # Class distribution (assuming binary classification)
        if 'train' in data_dict:
            train_data = data_dict['train']
            if hasattr(train_data, 'value_counts'):
                class_counts = train_data.value_counts()
                fig.add_trace(go.Pie(labels=class_counts.index, values=class_counts.values,
                                    name="Class Distribution"), row=1, col=2)
        
        fig.update_layout(title="Dataset Overview", template='plotly_white')
        
        return fig
    
    def plot_prediction_confidence(self, predictions, confidences, model_name):
        """Plot prediction confidence distribution"""
        fig = go.Figure()
        
        # Separate by prediction class
        normal_conf = [conf[0] for pred, conf in zip(predictions, confidences) if pred == 0]
        copd_conf = [conf[1] for pred, conf in zip(predictions, confidences) if pred == 1]
        
        fig.add_trace(go.Histogram(x=normal_conf, name='Normal Predictions', 
                                  opacity=0.7, nbinsx=20))
        fig.add_trace(go.Histogram(x=copd_conf, name='COPD Predictions', 
                                  opacity=0.7, nbinsx=20))
        
        fig.update_layout(
            title=f'Prediction Confidence Distribution - {model_name}',
            xaxis_title='Confidence Score',
            yaxis_title='Count',
            template='plotly_white',
            barmode='overlay'
        )
        
        return fig
    
    def create_performance_radar(self, results_dict):
        """Create a radar chart comparing model performance"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig = go.Figure()
        
        for model_name, results in results_dict.items():
            values = []
            for metric in metrics:
                if metric in results:
                    values.append(results[metric])
                elif metric == 'f1_score' and 'precision' in results and 'recall' in results:
                    # Calculate F1 score
                    p, r = results['precision'], results['recall']
                    f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
                    values.append(f1)
                else:
                    values.append(0)
            
            values += values[:1]  # Close the radar chart
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill='toself',
                name=model_name
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            title="Model Performance Comparison",
            template='plotly_white'
        )
        
        return fig