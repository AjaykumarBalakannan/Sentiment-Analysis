"""
Evaluation script for RNN sentiment classification models.
"""
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm


def evaluate_model(model, test_loader, device='cpu'):
    """
    Evaluate model on test set.
    
    Args:
        model: Model to evaluate
        test_loader: DataLoader for test data
        device: Device to run on
    
    Returns:
        Dictionary with accuracy, F1-score, and detailed metrics
    """
    model.eval()
    model = model.to(device)
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = outputs.cpu().numpy()
            predictions = (outputs > 0.5).float().cpu().numpy()
            
            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    f1_macro = f1_score(all_labels, all_predictions, average='macro')
    f1_binary = f1_score(all_labels, all_predictions, average='binary')
    
    # Classification report
    report = classification_report(all_labels, all_predictions, 
                                  target_names=['Negative', 'Positive'],
                                  output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_binary': f1_binary,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'labels': all_labels,
        'probabilities': all_probs
    }


def print_evaluation_results(results):
    """Print evaluation results in a formatted way."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"F1-Score (Macro): {results['f1_macro']:.4f}")
    print(f"F1-Score (Binary): {results['f1_binary']:.4f}")
    print("\nClassification Report:")
    print("-"*60)
    
    report = results['classification_report']
    print(f"              Precision  Recall    F1-Score  Support")
    print(f"Negative      {report['0']['precision']:.4f}     {report['0']['recall']:.4f}     {report['0']['f1-score']:.4f}     {int(report['0']['support'])}")
    print(f"Positive      {report['1']['precision']:.4f}     {report['1']['recall']:.4f}     {report['1']['f1-score']:.4f}     {int(report['1']['support'])}")
    print(f"Macro Avg     {report['macro avg']['precision']:.4f}     {report['macro avg']['recall']:.4f}     {report['macro avg']['f1-score']:.4f}     {int(report['macro avg']['support'])}")
    print(f"Weighted Avg  {report['weighted avg']['precision']:.4f}     {report['weighted avg']['recall']:.4f}     {report['weighted avg']['f1-score']:.4f}     {int(report['weighted avg']['support'])}")
    
    print("\nConfusion Matrix:")
    print("-"*60)
    cm = results['confusion_matrix']
    print(f"                Predicted")
    print(f"              Negative  Positive")
    print(f"Negative        {cm[0][0]:5d}     {cm[0][1]:5d}")
    print(f"Positive        {cm[1][0]:5d}     {cm[1][1]:5d}")
    print("="*60 + "\n")

