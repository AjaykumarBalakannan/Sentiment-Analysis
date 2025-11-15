"""
Data preprocessing for IMDb movie review sentiment classification.
"""
import re
import string
import os
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# For backward compatibility - ensure we can import train_test_split
try:
    from sklearn.model_selection import train_test_split
except ImportError:
    pass


class IMDbDataset(Dataset):
    """Dataset class for IMDb movie reviews."""
    
    def __init__(self, texts, labels, tokenizer, max_length=100):
        """
        Args:
            texts: List of preprocessed text strings
            labels: List of labels (0 or 1)
            tokenizer: Tokenizer object with word_to_idx dictionary
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Convert text to sequence of token IDs
        sequence = self.tokenizer.text_to_sequence(text, self.max_length)
        
        return torch.tensor(sequence, dtype=torch.long), torch.tensor(label, dtype=torch.float)


class Tokenizer:
    """Simple tokenizer for text preprocessing."""
    
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_counts = Counter()
        self._build_vocab = True
    
    def build_vocab(self, texts):
        """Build vocabulary from texts."""
        print("Building vocabulary...")
        self.word_counts = Counter()
        
        for text in texts:
            words = text.split()
            self.word_counts.update(words)
        
        # Keep only top vocab_size words
        most_common = self.word_counts.most_common(self.vocab_size - 2)
        
        # Add special tokens
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        for word, count in most_common:
            self.word_to_idx[word] = len(self.word_to_idx)
        
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self._build_vocab = False
        print(f"Vocabulary built with {len(self.word_to_idx)} words")
    
    def text_to_sequence(self, text, max_length):
        """Convert text to sequence of token IDs."""
        words = text.split()
        sequence = []
        
        for word in words[:max_length]:
            if word in self.word_to_idx:
                sequence.append(self.word_to_idx[word])
            else:
                sequence.append(self.word_to_idx['<UNK>'])
        
        # Pad or truncate to max_length
        if len(sequence) < max_length:
            sequence.extend([self.word_to_idx['<PAD>']] * (max_length - len(sequence)))
        else:
            sequence = sequence[:max_length]
        
        return sequence


def preprocess_text(text):
    """
    Preprocess a single text string.
    - Lowercase
    - Remove punctuation and special characters
    - Keep only alphanumeric and spaces
    """
    # Lowercase
    text = text.lower()
    
    # Remove punctuation and special characters
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def load_imdb_data(data_dir='data'):
    """
    Load IMDb dataset from CSV file in the data directory.
    Expects a CSV file with 'review' and 'sentiment' columns.
    """
    
    # Look for CSV files in data directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir} directory. "
            "Please ensure the IMDb dataset CSV file is in the data/ directory."
        )
    
    # Use the first CSV file found
    csv_path = os.path.join(data_dir, csv_files[0])
    print(f"Loading IMDb dataset from {csv_files[0]}...")
    
    # Load the CSV file
    df = pd.read_csv(csv_path)
    
    # Check for required columns
    if 'review' not in df.columns:
        raise ValueError(
            f"CSV file must have 'review' column. Found columns: {df.columns.tolist()}"
        )
    
    if 'sentiment' not in df.columns:
        raise ValueError(
            f"CSV file must have 'sentiment' column. Found columns: {df.columns.tolist()}"
        )
    
    # Extract texts and labels
    texts = df['review'].astype(str).tolist()
    
    # Convert sentiment labels to binary (positive=1, negative=0)
    if df['sentiment'].dtype == 'object':
        labels = [1 if label.lower() in ['positive', 'pos'] else 0 
                 for label in df['sentiment']]
    else:
        labels = df['sentiment'].tolist()
    
    # Split into train and test sets (50/50 split as per requirements)
    # Use stratified split to maintain class distribution
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.5, random_state=42, stratify=labels
    )
    
    # Limit to 25k each as per requirements
    train_texts = train_texts[:25000]
    train_labels = train_labels[:25000]
    test_texts = test_texts[:25000]
    test_labels = test_labels[:25000]
    
    print(f"Loaded {len(train_texts)} training samples and {len(test_texts)} test samples")
    return train_texts, train_labels, test_texts, test_labels


def prepare_datasets(data_dir='data', vocab_size=10000, max_length=100, batch_size=32, 
                     use_torchtext=False):
    """
    Prepare datasets and dataloaders.
    
    Args:
        data_dir: Directory containing the dataset CSV file
        vocab_size: Vocabulary size (top N words)
        max_length: Maximum sequence length
        batch_size: Batch size for DataLoader
        use_torchtext: Not used anymore (kept for compatibility)
    
    Returns:
        train_loader: DataLoader for training
        test_loader: DataLoader for testing
        tokenizer: Fitted tokenizer
        vocab_size: Actual vocabulary size
    """
    # Load data from CSV file
    try:
        train_texts, train_labels, test_texts, test_labels = load_imdb_data(data_dir)
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Preprocess texts
    print("Preprocessing texts...")
    train_texts = [preprocess_text(text) for text in train_texts]
    test_texts = [preprocess_text(text) for text in test_texts]
    
    # Build tokenizer and vocabulary
    tokenizer = Tokenizer(vocab_size=vocab_size)
    tokenizer.build_vocab(train_texts)
    
    # Calculate statistics
    avg_train_length = np.mean([len(text.split()) for text in train_texts])
    avg_test_length = np.mean([len(text.split()) for text in test_texts])
    print(f"Average train review length: {avg_train_length:.2f} words")
    print(f"Average test review length: {avg_test_length:.2f} words")
    print(f"Vocabulary size: {len(tokenizer.word_to_idx)}")
    
    # Create datasets
    train_dataset = IMDbDataset(train_texts, train_labels, tokenizer, max_length)
    test_dataset = IMDbDataset(test_texts, test_labels, tokenizer, max_length)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, tokenizer, len(tokenizer.word_to_idx)

