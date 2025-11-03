import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
from torch.cuda.amp import autocast, GradScaler
warnings.filterwarnings('ignore')

# Load preprocessed data
print("Loading preprocessed data...")
train_df = pd.read_csv('preprocessed_train.csv')
dev_df = pd.read_csv('preprocessed_dev.csv')

print(f"Train samples: {len(train_df)}, Dev samples: {len(dev_df)}")

# ======================
# 1. Dataset Class
# ======================
class DepressionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = min(tokenizer.model_max_length, 512)  # Cap at 512 for efficiency
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ======================
# 2. Enhanced Model Definition
# ======================
class DepressionClassifier(nn.Module):
    def __init__(self, embedding_model, num_classes=3):
        super().__init__()
        self.embedding_model = embedding_model
        self.dropout = nn.Dropout(0.3)  # Reduced from 0.58108
        
        # Enhanced classifier with intermediate layer
        self.classifier = nn.Sequential(
            nn.Linear(1024, 768),
            nn.GELU(),
            nn.LayerNorm(768),
            nn.Dropout(0.2),  # Reduced from 0.4
            nn.Linear(768, 256),  # Added intermediate layer
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        self._init_weights()
    
    def _init_weights(self):
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='leaky_relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.embedding_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_embeddings = torch.sum(last_hidden * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

# ======================
# 3. Training Setup
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize with all-roberta-large-v1
model_name = "sentence-transformers/all-roberta-large-v1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModel.from_pretrained(model_name)
model = DepressionClassifier(base_model).to(device)

# Compute class weights
classes = np.unique(train_df['label_encoded'])
class_weights = compute_class_weight('balanced', classes=classes, y=train_df['label_encoded'])
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
print(f"Class weights: {class_weights}")

# Loss function with class weights and reduced label smoothing
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

# DataLoaders with optimized batch size
train_dataset = DepressionDataset(train_df['text'].tolist(), train_df['label_encoded'].tolist(), tokenizer)
dev_dataset = DepressionDataset(dev_df['text'].tolist(), dev_df['label_encoded'].tolist(), tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True, num_workers=2)
dev_loader = DataLoader(dev_dataset, batch_size=16, shuffle=False, pin_memory=True, num_workers=2)

# Optimizer with improved learning rates
param_groups = [
    {'params': model.embedding_model.parameters(), 'lr': 2e-5},  # Increased from 1e-6
    {'params': model.classifier.parameters(), 'lr': 5e-4}       # Increased from 5e-6
]
optimizer = optim.AdamW(param_groups, weight_decay=0.01, eps=1e-6)

# Scheduler with cosine annealing warm restarts
scheduler = CosineAnnealingWarmRestarts(
    optimizer, 
    T_0=len(train_loader) * 2,  # Restart every 2 epochs
    T_mult=2,                   # Double the restart period each time
    eta_min=1e-7               # Minimum learning rate
)

# Mixed precision
scaler = GradScaler()

# ======================
# 4. Training Loop
# ======================
def compute_metrics(preds, labels):
    return {
        'accuracy': accuracy_score(labels, preds),
        'weighted_f1': f1_score(labels, preds, average='weighted'),
        'macro_f1': f1_score(labels, preds, average='macro'),
        'class_f1': f1_score(labels, preds, average=None)
    }

def adjust_weight_decay(optimizer, epoch, initial_wd=0.01):
    """Decay weight decay over time"""
    wd = initial_wd * (0.95 ** epoch)
    for param_group in optimizer.param_groups:
        param_group['weight_decay'] = wd

# Training parameters
num_epochs = 25
best_dev_f1 = 0
patience = 5
patience_counter = 0
train_losses = []
dev_losses = []

print("Starting training...")
for epoch in range(num_epochs):
    # Adjust weight decay
    adjust_weight_decay(optimizer, epoch)
    
    model.train()
    epoch_loss = 0
    train_preds, train_labels = [], []
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast():
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        # More aggressive gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        train_preds.extend(preds)
        train_labels.extend(labels.cpu().numpy())
        epoch_loss += loss.item()

        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{current_lr:.2e}'
        })
    
    avg_train_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    train_metrics = compute_metrics(train_preds, train_labels)

    # Evaluation
    model.eval()
    dev_preds, dev_labels = [], []
    dev_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dev_loader, desc='Evaluating', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            with autocast():
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)

            dev_loss += loss.item()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            dev_preds.extend(preds)
            dev_labels.extend(labels.cpu().numpy())

    avg_dev_loss = dev_loss / len(dev_loader)
    dev_losses.append(avg_dev_loss)
    dev_metrics = compute_metrics(dev_preds, dev_labels)

    # Print epoch summary
    print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
    print(f"Train Loss: {avg_train_loss:.4f} | Dev Loss: {avg_dev_loss:.4f}")
    print(f"Train Acc: {train_metrics['accuracy']:.4f} | Dev Acc: {dev_metrics['accuracy']:.4f}")
    print(f"Train F1: {train_metrics['weighted_f1']:.4f} | Dev F1: {dev_metrics['weighted_f1']:.4f}")
    print(f"Dev Macro F1: {dev_metrics['macro_f1']:.4f}")
    print(f"Current LR: {optimizer.param_groups[0]['lr']:.2e}")
    
    # Class-wise F1 scores
    class_names = ["not depressed", "moderate", "severe"]
    for i, (name, f1) in enumerate(zip(class_names, dev_metrics['class_f1'])):
        print(f"  {name}: {f1:.4f}")

    # Early stopping with model saving
    if dev_metrics['weighted_f1'] > best_dev_f1:
        best_dev_f1 = dev_metrics['weighted_f1']
        patience_counter = 0
        
        # Save model state
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_dev_f1': best_dev_f1,
            'train_losses': train_losses,
            'dev_losses': dev_losses
        }, 'best_roberta_depression_model.pt')
        
        print("✅ Saved new best model!")
    else:
        patience_counter += 1
        print(f"⏳ No improvement for {patience_counter}/{patience} epochs")
        
        if patience_counter >= patience:
            print(f"⏹️ Early stopping after {patience} epochs without improvement")
            break

print(f"\nTraining completed! Best Dev F1: {best_dev_f1:.4f}")

# ======================
# 5. Final Evaluation
# ======================
print("\nLoading best model for final evaluation...")
checkpoint = torch.load('best_roberta_depression_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Final evaluation on dev set
final_preds, final_labels = [], []
final_probs = []

with torch.no_grad():
    for batch in tqdm(dev_loader, desc='Final Evaluation'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        with autocast():
            outputs = model(input_ids, attention_mask)
        
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        final_preds.extend(preds)
        final_labels.extend(labels.cpu().numpy())
        final_probs.extend(probs.cpu().numpy())

final_metrics = compute_metrics(final_preds, final_labels)

print("\n" + "="*50)
print("📊 FINAL RESULTS")
print("="*50)
print(f"Final Accuracy: {final_metrics['accuracy']:.4f}")
print(f"Final Weighted F1: {final_metrics['weighted_f1']:.4f}")
print(f"Final Macro F1: {final_metrics['macro_f1']:.4f}")

print("\n📋 Detailed Classification Report:")
print(classification_report(
    final_labels,
    final_preds,
    target_names=["not depressed", "moderate", "severe"],
    digits=4
))

# Confidence analysis
final_probs = np.array(final_probs)
confidence_scores = np.max(final_probs, axis=1)
print(f"\nConfidence Statistics:")
print(f"Mean confidence: {np.mean(confidence_scores):.4f}")
print(f"Std confidence: {np.std(confidence_scores):.4f}")
print(f"Min confidence: {np.min(confidence_scores):.4f}")
print(f"Max confidence: {np.max(confidence_scores):.4f}")

# Confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(final_labels, final_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["not depressed", "moderate", "severe"],
            yticklabels=["not depressed", "moderate", "severe"])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('roberta_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Training and evaluation completed successfully!")
print(f"📁 Best model saved as: 'best_roberta_depression_model.pt'")
print(f"📊 Confusion matrix saved as: 'roberta_confusion_matrix.png'")

'''import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
from torch.cuda.amp import autocast, GradScaler
warnings.filterwarnings('ignore')

# ======================
# 1. Dataset Class
# ======================
class DepressionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = min(tokenizer.model_max_length, 512)  # Cap at 512 for efficiency
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ======================
# 2. Enhanced Model Definition
# ======================
class DepressionClassifier(nn.Module):
    def __init__(self, embedding_model, num_classes=3):
        super().__init__()
        self.embedding_model = embedding_model
        self.dropout = nn.Dropout(0.3)  # Reduced from 0.5
        
        # Enhanced classifier with intermediate layer
        self.classifier = nn.Sequential(
            nn.Linear(1024, 768),
            nn.GELU(),
            nn.LayerNorm(768),
            nn.Dropout(0.2),  # Reduced from 0.4
            nn.Linear(768, 256),  # Added intermediate layer
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        self._init_weights()
    
    def _init_weights(self):
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='leaky_relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.embedding_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_embeddings = torch.sum(last_hidden * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

# ======================
# 3. Training Setup
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize with BAAI/bge-large-en-v1.5
model_name = "BAAI/bge-large-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModel.from_pretrained(model_name)
model = DepressionClassifier(base_model).to(device)

# Compute class weights
classes = np.unique(train_df['label_encoded'])
class_weights = compute_class_weight('balanced', classes=classes, y=train_df['label_encoded'])
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
print(f"Class weights: {class_weights}")

# Loss function with class weights and reduced label smoothing
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

# DataLoaders with optimized batch size
train_dataset = DepressionDataset(train_df['text'].tolist(), train_df['label_encoded'].tolist(), tokenizer)
dev_dataset = DepressionDataset(dev_df['text'].tolist(), dev_df['label_encoded'].tolist(), tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True, num_workers=2)
dev_loader = DataLoader(dev_dataset, batch_size=16, shuffle=False, pin_memory=True, num_workers=2)

# Optimizer with improved learning rates
param_groups = [
    {'params': model.embedding_model.parameters(), 'lr': 2e-5},  # Increased from 1e-6
    {'params': model.classifier.parameters(), 'lr': 5e-4}       # Increased from 5e-6
]
optimizer = optim.AdamW(param_groups, weight_decay=0.01, eps=1e-6)

# Scheduler with cosine annealing warm restarts
scheduler = CosineAnnealingWarmRestarts(
    optimizer, 
    T_0=len(train_loader) * 2,  # Restart every 2 epochs
    T_mult=2,                   # Double the restart period each time
    eta_min=1e-7               # Minimum learning rate
)

# Mixed precision
scaler = GradScaler()

# ======================
# 4. Training Loop
# ======================
def compute_metrics(preds, labels):
    return {
        'accuracy': accuracy_score(labels, preds),
        'weighted_f1': f1_score(labels, preds, average='weighted'),
        'macro_f1': f1_score(labels, preds, average='macro'),
        'class_f1': f1_score(labels, preds, average=None)
    }

def adjust_weight_decay(optimizer, epoch, initial_wd=0.01):
    """Decay weight decay over time"""
    wd = initial_wd * (0.95 ** epoch)
    for param_group in optimizer.param_groups:
        param_group['weight_decay'] = wd

# Training parameters
num_epochs = 25
best_dev_f1 = 0
patience = 5
patience_counter = 0
train_losses = []
dev_losses = []

print("Starting training...")
for epoch in range(num_epochs):
    # Adjust weight decay
    adjust_weight_decay(optimizer, epoch)
    
    model.train()
    epoch_loss = 0
    train_preds, train_labels = [], []
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast():
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        # More aggressive gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        train_preds.extend(preds)
        train_labels.extend(labels.cpu().numpy())
        epoch_loss += loss.item()

        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{current_lr:.2e}'
        })
    
    avg_train_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    train_metrics = compute_metrics(train_preds, train_labels)

    # Evaluation
    model.eval()
    dev_preds, dev_labels = [], []
    dev_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dev_loader, desc='Evaluating', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            with autocast():
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)

            dev_loss += loss.item()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            dev_preds.extend(preds)
            dev_labels.extend(labels.cpu().numpy())

    avg_dev_loss = dev_loss / len(dev_loader)
    dev_losses.append(avg_dev_loss)
    dev_metrics = compute_metrics(dev_preds, dev_labels)

    # Print epoch summary
    print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
    print(f"Train Loss: {avg_train_loss:.4f} | Dev Loss: {avg_dev_loss:.4f}")
    print(f"Train Acc: {train_metrics['accuracy']:.4f} | Dev Acc: {dev_metrics['accuracy']:.4f}")
    print(f"Train F1: {train_metrics['weighted_f1']:.4f} | Dev F1: {dev_metrics['weighted_f1']:.4f}")
    print(f"Dev Macro F1: {dev_metrics['macro_f1']:.4f}")
    print(f"Current LR: {optimizer.param_groups[0]['lr']:.2e}")
    
    # Class-wise F1 scores
    class_names = ["not depressed", "moderate", "severe"]
    for i, (name, f1) in enumerate(zip(class_names, dev_metrics['class_f1'])):
        print(f"  {name}: {f1:.4f}")

    # Early stopping with model saving
    if dev_metrics['weighted_f1'] > best_dev_f1:
        best_dev_f1 = dev_metrics['weighted_f1']
        patience_counter = 0
        
        # Save model state
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_dev_f1': best_dev_f1,
            'train_losses': train_losses,
            'dev_losses': dev_losses
        }, 'best_bge_depression_model.pt')
        
        print("✅ Saved new best model!")
    else:
        patience_counter += 1
        print(f"⏳ No improvement for {patience_counter}/{patience} epochs")
        
        if patience_counter >= patience:
            print(f"⏹️ Early stopping after {patience} epochs without improvement")
            break

print(f"\nTraining completed! Best Dev F1: {best_dev_f1:.4f}")

# ======================
# 5. Final Evaluation
# ======================
print("\nLoading best model for final evaluation...")
checkpoint = torch.load('best_bge_depression_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Final evaluation on dev set
final_preds, final_labels = [], []
final_probs = []

with torch.no_grad():
    for batch in tqdm(dev_loader, desc='Final Evaluation'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        with autocast():
            outputs = model(input_ids, attention_mask)
        
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        final_preds.extend(preds)
        final_labels.extend(labels.cpu().numpy())
        final_probs.extend(probs.cpu().numpy())

final_metrics = compute_metrics(final_preds, final_labels)

print("\n" + "="*50)
print("📊 FINAL RESULTS")
print("="*50)
print(f"Final Accuracy: {final_metrics['accuracy']:.4f}")
print(f"Final Weighted F1: {final_metrics['weighted_f1']:.4f}")
print(f"Final Macro F1: {final_metrics['macro_f1']:.4f}")

print("\n📋 Detailed Classification Report:")
print(classification_report(
    final_labels,
    final_preds,
    target_names=["not depressed", "moderate", "severe"],
    digits=4
))

# Confidence analysis
final_probs = np.array(final_probs)
confidence_scores = np.max(final_probs, axis=1)
print(f"\nConfidence Statistics:")
print(f"Mean confidence: {np.mean(confidence_scores):.4f}")
print(f"Std confidence: {np.std(confidence_scores):.4f}")
print(f"Min confidence: {np.min(confidence_scores):.4f}")
print(f"Max confidence: {np.max(confidence_scores):.4f}")

# Confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(final_labels, final_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["not depressed", "moderate", "severe"],
            yticklabels=["not depressed", "moderate", "severe"])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_bge.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Training and evaluation completed successfully!")
print(f"📁 Best model saved as: 'best_bge_depression_model.pt'")
print(f"📊 Confusion matrix saved as: 'confusion_matrix.png'")'''
