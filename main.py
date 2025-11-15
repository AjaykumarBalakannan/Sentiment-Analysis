"""
Main script to run all experiments for RNN architecture comparison.
"""
import os
import sys
import pandas as pd
import torch
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import prepare_datasets
from train import run_experiment
from utils import set_seed, save_metrics_to_csv, plot_accuracy_f1_vs_sequence_length, plot_training_loss, get_hardware_info


def generate_experiment_configs(mode='balanced'):
    """
    Generate experiment configurations.
    
    Args:
        mode: Experiment generation mode:
              - 'reduced': 13 experiments for limited compute
              - 'balanced': 29 experiments (recommended, includes all sequence lengths)
              - 'comprehensive': 33 experiments for thorough analysis
    
    Returns:
        List of configuration dictionaries
    """
    configs = []
    
    # Model architectures
    architectures = ['RNN', 'LSTM', 'BidirectionalLSTM']
    
    # Activation functions
    activations = ['sigmoid', 'relu', 'tanh']
    
    # Optimizers
    optimizers = ['Adam', 'SGD', 'RMSprop']
    
    # Gradient clipping options
    grad_clipping_options = [None, 1.0]  # None = no clipping, 1.0 = clipping at 1.0
    
    # Base configuration
    base_config = {
        'embedding_dim': 100,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.3,
        'batch_size': 32,
        'lr': 0.001
    }
    
    if mode == 'reduced':
        # Reduced experiment set (13 experiments)
        print("Generating reduced experiment set (13 experiments)...")
        
        # 1. Architecture comparison (3 experiments: one per architecture)
        for arch in architectures:
            config = base_config.copy()
            config.update({
                'model_type': arch,
                'activation': 'tanh',
                'optimizer': 'Adam',
                'seq_length': 50,
                'grad_clip': None
            })
            configs.append(config)
        
        # 2. Activation function comparison (3 experiments: sigmoid, relu, tanh)
        for activation in activations:
            config = base_config.copy()
            config.update({
                'model_type': 'LSTM',
                'activation': activation,
                'optimizer': 'Adam',
                'seq_length': 50,
                'grad_clip': None
            })
            configs.append(config)
        
        # 3. Optimizer comparison (3 experiments: Adam, SGD, RMSprop)
        for optimizer in optimizers:
            config = base_config.copy()
            config.update({
                'model_type': 'LSTM',
                'activation': 'tanh',
                'optimizer': optimizer,
                'seq_length': 50,
                'grad_clip': None
            })
            configs.append(config)
        
        # 4. Gradient clipping comparison (2 experiments: with/without)
        for grad_clip in grad_clipping_options:
            config = base_config.copy()
            config.update({
                'model_type': 'LSTM',
                'activation': 'tanh',
                'optimizer': 'Adam',
                'seq_length': 50,
                'grad_clip': grad_clip
            })
            configs.append(config)
        
        # 5. Sequence length comparison (2 experiments: short vs long)
        for seq_len in [25, 100]:
            config = base_config.copy()
            config.update({
                'model_type': 'LSTM',
                'activation': 'tanh',
                'optimizer': 'Adam',
                'seq_length': seq_len,
                'grad_clip': None
            })
            configs.append(config)
    
    elif mode == 'balanced':
        # Balanced experiment set (29 experiments)
        print("Generating balanced experiment set with all required sequence lengths (29 experiments)...")
        
        # Test with all 3 sequence lengths (25, 50, 100) as required by professor
        sequence_lengths = [25, 50, 100]
        
        # 1. Architecture comparison with 3 sequence lengths (3 archs × 3 seq_lens = 9)
        for arch in architectures:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': arch,
                    'activation': 'tanh',
                    'optimizer': 'Adam',
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # 2. Activation function comparison with 3 sequence lengths (3 activations × 3 seq_lens = 9)
        for activation in activations:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': 'LSTM',
                    'activation': activation,
                    'optimizer': 'Adam',
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # 3. Optimizer comparison with 3 sequence lengths (3 optimizers × 3 seq_lens = 9)
        for optimizer in optimizers:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': 'LSTM',
                    'activation': 'tanh',
                    'optimizer': optimizer,
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # 4. Gradient clipping comparison (2 experiments: with/without, seq_len=50)
        for grad_clip in grad_clipping_options:
            config = base_config.copy()
            config.update({
                'model_type': 'LSTM',
                'activation': 'tanh',
                'optimizer': 'Adam',
                'seq_length': 50,
                'grad_clip': grad_clip
            })
            configs.append(config)
        
        # Total: 9 + 9 + 9 + 2 = 29 experiments
    
    else:  # comprehensive
        # Comprehensive experiment set (33 experiments)
        print("Generating comprehensive experiment set (33 experiments)...")
        
        sequence_lengths = [25, 50, 100]
        
        # Experiment 1: Architecture comparison (fix other parameters)
        for arch in architectures:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': arch,
                    'activation': 'tanh',
                    'optimizer': 'Adam',
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # Experiment 2: Activation function comparison
        for activation in activations:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': 'LSTM',  # Use LSTM as base
                    'activation': activation,
                    'optimizer': 'Adam',
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # Experiment 3: Optimizer comparison
        for optimizer in optimizers:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': 'LSTM',
                    'activation': 'tanh',
                    'optimizer': optimizer,
                    'seq_length': seq_len,
                    'grad_clip': None
                })
                configs.append(config)
        
        # Experiment 4: Gradient clipping comparison
        for grad_clip in grad_clipping_options:
            for seq_len in sequence_lengths:
                config = base_config.copy()
                config.update({
                    'model_type': 'LSTM',
                    'activation': 'tanh',
                    'optimizer': 'Adam',
                    'seq_length': seq_len,
                    'grad_clip': grad_clip
                })
                configs.append(config)
    
    return configs


def main(num_epochs=10, quick_test=False, mode='balanced'):
    """
    Main function to run all experiments.
    
    Args:
        num_epochs: Number of training epochs per experiment
        quick_test: If True, run only a single experiment for quick testing
        mode: Experiment mode - 'reduced' (13), 'balanced' (29), or 'comprehensive' (33)
    """
    # Set seed for reproducibility
    set_seed(42)
    
    if quick_test:
        print("QUICK TEST MODE: Running single experiment")
        num_epochs = 2
        mode = 'balanced'  # Quick test uses its own subset
    
    # Get hardware info
    hardware_info = get_hardware_info()
    print("="*60)
    print("HARDWARE INFORMATION")
    print("="*60)
    for key, value in hardware_info.items():
        print(f"{key}: {value}")
    print("="*60 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Generate experiment configurations
    configs = generate_experiment_configs(mode=mode)
    
    # For quick test, use only a single experiment
    if quick_test:
        # Keep only LSTM with tanh, Adam, seq_length=50, no clipping
        configs = [c for c in configs if (c['model_type'] == 'LSTM' and 
                                          c['activation'] == 'tanh' and 
                                          c['optimizer'] == 'Adam' and 
                                          c['seq_length'] == 50 and 
                                          c.get('grad_clip') is None)][:1]
        print(f"Quick test mode: Running {len(configs)} experiment(s)\n")
    else:
        mode_names = {
            'reduced': 'Reduced',
            'balanced': 'Balanced',
            'comprehensive': 'Comprehensive'
        }
        print(f"{mode_names.get(mode, 'Custom')} experiment mode: Running {len(configs)} experiments\n")
    
    # Prepare datasets for each unique sequence length needed
    print("Preparing datasets...")
    unique_seq_lengths = sorted(set([c['seq_length'] for c in configs]))
    datasets = {}
    
    for seq_len in unique_seq_lengths:
        print(f"\nPreparing dataset for sequence length: {seq_len}")
        train_loader, test_loader, tokenizer, vocab_size = prepare_datasets(
            data_dir='data',
            vocab_size=10000,
            max_length=seq_len,
            batch_size=32,
            use_torchtext=False  # Load from CSV files
        )
        datasets[seq_len] = {
            'train_loader': train_loader,
            'test_loader': test_loader,
            'tokenizer': tokenizer,
            'vocab_size': vocab_size
        }
    
    # Run experiments
    print("\n" + "="*60)
    print("RUNNING EXPERIMENTS")
    print("="*60 + "\n")
    
    results = []
    best_model_train_loss = None
    worst_model_train_loss = None
    best_accuracy = -1
    worst_accuracy = 2
    
    for i, config in enumerate(configs):
        print(f"\nExperiment {i+1}/{len(configs)}")
        print(f"Model: {config['model_type']}, Activation: {config['activation']}, "
              f"Optimizer: {config['optimizer']}, Seq Length: {config['seq_length']}, "
              f"Grad Clipping: {config.get('grad_clip', 'No')}")
        
        # Get dataset for this sequence length
        seq_len = config['seq_length']
        train_loader = datasets[seq_len]['train_loader']
        test_loader = datasets[seq_len]['test_loader']
        vocab_size = datasets[seq_len]['vocab_size']
        
        # Run experiment
        try:
            result = run_experiment(
                config=config,
                train_loader=train_loader,
                test_loader=test_loader,
                vocab_size=vocab_size,
                device=device,
                num_epochs=num_epochs
            )
            
            print(f"  Accuracy: {result['Accuracy']:.4f}, F1: {result['F1']:.4f}, "
                  f"Epoch Time: {result['Epoch Time (s)']:.2f}s")
            
            # Track best and worst models
            if result['Accuracy'] > best_accuracy:
                best_accuracy = result['Accuracy']
                best_model_train_loss = result['Training Loss']
            
            if result['Accuracy'] < worst_accuracy:
                worst_accuracy = result['Accuracy']
                worst_model_train_loss = result['Training Loss']
            
            # Convert result to DataFrame row format
            result_row = {
                'Model': result['Model'],
                'Activation': result['Activation'],
                'Optimizer': result['Optimizer'],
                'Seq Length': result['Seq Length'],
                'Grad Clipping': result['Grad Clipping'],
                'Accuracy': result['Accuracy'],
                'F1': result['F1'],
                'Epoch Time (s)': result['Epoch Time (s)']
            }
            results.append(result_row)
            
        except Exception as e:
            print(f"  Error: {e}")
            continue
    
    # Save results to CSV
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    # Save metrics - merge with existing results if file exists
    metrics_path = os.path.join(results_dir, 'metrics.csv')
    if os.path.exists(metrics_path):
        print(f"Merging with existing results in {metrics_path}...")
        existing_df = pd.read_csv(metrics_path)
        new_df = pd.DataFrame(results)
        # Combine and remove duplicates (keep new results if duplicate)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        # Remove duplicates based on all config columns, keeping the last (newest)
        combined_df = combined_df.drop_duplicates(
            subset=['Model', 'Activation', 'Optimizer', 'Seq Length', 'Grad Clipping'],
            keep='last'
        )
        combined_df.to_csv(metrics_path, index=False)
        print(f"Combined results saved: {len(combined_df)} total experiments")
        results = combined_df.to_dict('records')  # Update results for plotting
    else:
        save_metrics_to_csv(results, metrics_path)
    
    # Create plots
    print("\nGenerating plots...")
    results_df = pd.DataFrame(results)
    
    # Plot 1: Accuracy/F1 vs Sequence Length
    plot_path1 = os.path.join(results_dir, 'plots', 'accuracy_f1_vs_sequence_length.png')
    os.makedirs(os.path.dirname(plot_path1), exist_ok=True)
    plot_accuracy_f1_vs_sequence_length(results_df, plot_path1)
    print(f"  Saved: {plot_path1}")
    
    # Plot 2: Training Loss vs Epochs
    plot_path2 = os.path.join(results_dir, 'plots', 'training_loss_vs_epochs.png')
    plot_training_loss(best_model_train_loss, worst_model_train_loss, plot_path2)
    print(f"  Saved: {plot_path2}")
    
    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    print(f"\nTotal experiments completed: {len(results)}")
    print(f"\nBest Accuracy: {best_accuracy:.4f}")
    print(f"Worst Accuracy: {worst_accuracy:.4f}")
    
    # Find best configuration
    if results:
        best_result = max(results, key=lambda x: x['Accuracy'])
        print("\nBest Configuration:")
        print(f"  Model: {best_result['Model']}")
        print(f"  Activation: {best_result['Activation']}")
        print(f"  Optimizer: {best_result['Optimizer']}")
        print(f"  Seq Length: {best_result['Seq Length']}")
        print(f"  Grad Clipping: {best_result['Grad Clipping']}")
        print(f"  Accuracy: {best_result['Accuracy']:.4f}")
        print(f"  F1-Score: {best_result['F1']:.4f}")
        print(f"  Epoch Time: {best_result['Epoch Time (s)']:.2f}s")
    
    print("\n" + "="*60)
    print("Experiments completed successfully!")
    print("="*60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run RNN architecture experiments for sentiment classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run balanced experiments (29 experiments) - RECOMMENDED
  python main.py --epochs 10
  
  # Run reduced experiments for limited compute (13 experiments)
  python main.py --epochs 10 --mode reduced
  
  # Run comprehensive experiments (33 experiments)
  python main.py --epochs 10 --mode comprehensive
  
  # Quick test with single experiment
  python main.py --quick-test
        """
    )
    parser.add_argument('--epochs', type=int, default=10, 
                       help='Number of training epochs per experiment (default: 10)')
    parser.add_argument('--quick-test', action='store_true',
                       help='Run quick test with single experiment (for setup verification)')
    parser.add_argument('--mode', type=str, default='balanced',
                       choices=['reduced', 'balanced', 'comprehensive'],
                       help='Experiment mode: reduced (13), balanced (29), or comprehensive (33)')
    
    args = parser.parse_args()
    
    main(num_epochs=args.epochs, quick_test=args.quick_test, mode=args.mode)

