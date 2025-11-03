import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_sentiment = pd.DataFrame(np.load('train_sentiment.npy'))
dev_sentiment = pd.DataFrame(np.load('dev_sentiment.npy'))
meta_features_train = np.load('meta_features_train.npy')
meta_features_dev = np.load('meta_features_dev.npy')
y_train = np.load('y_train.npy')
y_dev = np.load('y_dev.npy')

class AttentionMLP(nn.Module):
    def __init__(self, input_dim=14, hidden_dims=[64, 32], output_dim=16):
        super().__init__()
        # Attention Layer
        self.attention = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.Tanh(),
            nn.Linear(32, input_dim),
            nn.Softmax(dim=1)
        )
        # MLP with BatchNorm
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.3)  # Added dropout
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, output_dim)
    
    def forward(self, x):
        attn_weights = self.attention(x)
        weighted_input = x * attn_weights
        features = self.encoder(weighted_input)
        return self.output_layer(features)

def train_mlp_with_early_stopping(model, train_sentiment, train_labels, 
                                 dev_sentiment, dev_labels, 
                                 patience=5, epochs=100, batch_size=64):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Convert ALL data to tensors FIRST
    X_train = torch.FloatTensor(train_sentiment).to(device)
    y_train = torch.LongTensor(train_labels).to(device)  # Fixed: Defined before use
    X_dev = torch.FloatTensor(dev_sentiment).to(device)
    y_dev = torch.LongTensor(dev_labels).to(device)
    
    train_loader = DataLoader(TensorDataset(X_train, y_train), 
                          batch_size=batch_size, shuffle=True)
    
    best_dev_loss = float('inf')
    epochs_no_improve = 0
    best_model_weights = model.state_dict().copy()  # Initialize with current weights

    for epoch in tqdm(range(epochs)):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:  # Now y_train is properly defined
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            dev_outputs = model(X_dev)
            dev_loss = criterion(dev_outputs, y_dev).item()
        
        # Early stopping logic
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            epochs_no_improve = 0
            best_model_weights = model.state_dict().copy()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    model.load_state_dict(best_model_weights)
    return model

# Initialize and train
mlp = AttentionMLP().to(device)
mlp = train_mlp_with_early_stopping(
    mlp, 
    train_sentiment.values, y_train,
    dev_sentiment.values, y_dev,
    patience=5, epochs=100
)

# Feature extraction (same as before)
def extract_features(model, sentiment_data):
    model.eval()
    with torch.no_grad():
        features = model(torch.FloatTensor(sentiment_data).to(device))
    return features.cpu().numpy()

X_train_sent = extract_features(mlp, train_sentiment.values)
X_dev_sent = extract_features(mlp, dev_sentiment.values)

# Combine with embeddings
import numpy as np
X_train_combined = np.concatenate([meta_features_train, X_train_sent], axis=1)
X_dev_combined = np.concatenate([meta_features_dev, X_dev_sent], axis=1)

np.save('X_train_combined.npy', X_train_combined)
np.save('X_dev_combined.npy', X_dev_combined)
