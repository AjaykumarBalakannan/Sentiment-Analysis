"""
RNN model architectures for sentiment classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SentimentRNN(nn.Module):
    """RNN model for sentiment classification."""
    
    def __init__(self, vocab_size, embedding_dim=100, hidden_size=64, num_layers=2, 
                 dropout=0.3, activation='tanh', rnn_type='RNN', bidirectional=False):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_size: Size of hidden layer
            num_layers: Number of RNN layers
            dropout: Dropout rate
            activation: Activation function ('sigmoid', 'relu', 'tanh')
            rnn_type: Type of RNN ('RNN', 'LSTM')
            bidirectional: Whether to use bidirectional RNN
        """
        super(SentimentRNN, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.rnn_type = rnn_type
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # RNN layer
        # Note: PyTorch RNN only supports 'tanh' or 'relu' as nonlinearity
        # The 'activation' parameter is used for fully connected layers
        if rnn_type == 'RNN':
            rnn_activation = 'relu' if activation == 'relu' else 'tanh'
            self.rnn = nn.RNN(embedding_dim, hidden_size, num_layers, 
                             batch_first=True, dropout=dropout if num_layers > 1 else 0,
                             bidirectional=bidirectional, nonlinearity=rnn_activation)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embedding_dim, hidden_size, num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0,
                              bidirectional=bidirectional)
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
        
        # Calculate input size for fully connected layer
        fc_input_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Activation function
        if activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(fc_input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)
        
        # Output activation (sigmoid for binary classification)
        self.output_activation = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_length)
        
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        
        # RNN
        if self.rnn_type == 'RNN':
            output, hidden = self.rnn(embedded)
        else:  # LSTM
            output, (hidden, cell) = self.rnn(embedded)
        
        # Take the last output (or concatenate if bidirectional)
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            if self.rnn_type == 'RNN':
                hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
            else:  # LSTM
                hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            # Take last hidden state
            hidden = hidden[-1]  # (batch_size, hidden_size)
        
        # Apply activation to hidden state
        hidden = self.activation(hidden)
        
        # Dropout
        hidden = self.dropout(hidden)
        
        # Fully connected layers
        hidden = self.fc1(hidden)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        
        # Output layer
        output = self.fc2(hidden)
        output = self.output_activation(output)
        
        return output.squeeze()


def create_model(vocab_size, model_type='RNN', activation='tanh', bidirectional=False,
                embedding_dim=100, hidden_size=64, num_layers=2, dropout=0.3):
    """
    Factory function to create a model.
    
    Args:
        vocab_size: Size of vocabulary
        model_type: Type of model ('RNN', 'LSTM', 'BidirectionalLSTM')
        activation: Activation function ('sigmoid', 'relu', 'tanh')
        bidirectional: Whether to use bidirectional RNN
        embedding_dim: Dimension of word embeddings
        hidden_size: Size of hidden layer
        num_layers: Number of RNN layers
        dropout: Dropout rate
    
    Returns:
        Model instance
    """
    if model_type == 'BidirectionalLSTM':
        bidirectional = True
        rnn_type = 'LSTM'
    elif model_type == 'LSTM':
        bidirectional = False
        rnn_type = 'LSTM'
    else:  # RNN
        bidirectional = False
        rnn_type = 'RNN'
    
    model = SentimentRNN(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
        rnn_type=rnn_type,
        bidirectional=bidirectional
    )
    
    return model

