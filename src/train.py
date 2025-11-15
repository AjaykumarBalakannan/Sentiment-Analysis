"""
Training script for RNN sentiment classification models.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import time
from tqdm import tqdm
try:
    from .models import create_model
    from .utils import set_seed
except ImportError:
    from models import create_model
    from utils import set_seed


def train_epoch(model, train_loader, criterion, optimizer, device, grad_clip=None):
    """
    Train model for one epoch.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        grad_clip: Gradient clipping value (None if not used)
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for inputs, labels in tqdm(train_loader, desc="Training", leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        # Update weights
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def train_model(model, train_loader, test_loader, num_epochs=10, optimizer_type='adam',
               lr=0.001, grad_clip=None, device='cpu', verbose=True):
    """
    Train a model.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data (for validation during training)
        num_epochs: Number of epochs
        optimizer_type: Type of optimizer ('adam', 'sgd', 'rmsprop')
        lr: Learning rate
        grad_clip: Gradient clipping value (None if not used)
        device: Device to run on
        verbose: Whether to print progress
    
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Optimizer
    if optimizer_type.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_type.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr)
    elif optimizer_type.lower() == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    
    # Training history
    history = {
        'train_loss': [],
        'epoch_times': []
    }
    
    # Training loop
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Train for one epoch
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, grad_clip)
        
        epoch_time = time.time() - epoch_start_time
        
        history['train_loss'].append(train_loss)
        history['epoch_times'].append(epoch_time)
        
        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs} - Loss: {train_loss:.4f} - Time: {epoch_time:.2f}s")
    
    return history


def evaluate_model(model, test_loader, device='cpu'):
    """
    Evaluate model on test set.
    
    Args:
        model: Model to evaluate
        test_loader: DataLoader for test data
        device: Device to run on
    
    Returns:
        Dictionary with accuracy and F1-score
    """
    model.eval()
    model = model.to(device)
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            predictions = (outputs > 0.5).float()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate accuracy
    all_predictions = torch.tensor(all_predictions)
    all_labels = torch.tensor(all_labels)
    accuracy = (all_predictions == all_labels).float().mean().item()
    
    # Calculate F1-score (macro)
    from sklearn.metrics import f1_score
    f1 = f1_score(all_labels.numpy(), all_predictions.numpy(), average='macro')
    
    return {
        'accuracy': accuracy,
        'f1': f1
    }


def run_experiment(config, train_loader, test_loader, vocab_size, device='cpu', num_epochs=10):
    """
    Run a single experiment with given configuration.
    
    Args:
        config: Dictionary with configuration parameters
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
        vocab_size: Vocabulary size
        device: Device to run on
        num_epochs: Number of training epochs
    
    Returns:
        Dictionary with results
    """
    # Set seed for reproducibility
    set_seed(42)
    
    # Create model
    model = create_model(
        vocab_size=vocab_size,
        model_type=config['model_type'],
        activation=config['activation'],
        bidirectional=(config['model_type'] == 'BidirectionalLSTM'),
        embedding_dim=config.get('embedding_dim', 100),
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.3)
    )
    
    # Train model
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=num_epochs,
        optimizer_type=config['optimizer'],
        lr=config.get('lr', 0.001),
        grad_clip=config.get('grad_clip', None),
        device=device,
        verbose=False
    )
    
    # Evaluate model
    metrics = evaluate_model(model, test_loader, device)
    
    # Calculate average epoch time
    avg_epoch_time = sum(history['epoch_times']) / len(history['epoch_times'])
    
    # Prepare results
    results = {
        'Model': config['model_type'],
        'Activation': config['activation'],
        'Optimizer': config['optimizer'],
        'Seq Length': config['seq_length'],
        'Grad Clipping': 'Yes' if config.get('grad_clip') else 'No',
        'Accuracy': metrics['accuracy'],
        'F1': metrics['f1'],
        'Epoch Time (s)': avg_epoch_time,
        'Training Loss': history['train_loss']
    }
    
    return results

