import numpy as np
from cuml.linear_model import LogisticRegression  # GPU-accelerated
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import os
import optuna

# Disable CUML debug logs
os.environ['CUML_LOG_LEVEL'] = 'error'

X_train_combined = np.load('X_train_combined.npy')
X_dev_combined = np.load('X_dev_combined.npy')
y_train = np.load('y_train.npy')
y_dev = np.load('y_dev.npy')

# Load embeddings and labels
reduced_embeddings_a = X_train
dev_embeddings_a = X_dev
reduced_labels_a = y_train
dev_labels_a = y_dev

# Print train distribution
print("\nTrain Dataset Distribution:")
train_counts = np.bincount(reduced_labels_a.astype(int))
total_train = len(reduced_labels_a)
for label in range(len(train_counts)):
    count = train_counts[label]
    percentage = (count / total_train) * 100
    print(f"  Label {label}: {count} samples ({percentage:.1f}%)")

# Print dev distribution
print("\nDev Dataset Distribution:")
dev_counts = np.bincount(dev_labels_a.astype(int))
total_dev = len(dev_labels_a)
for label in range(len(dev_counts)):
    count = dev_counts[label]
    percentage = (count / total_dev) * 100
    print(f"  Label {label}: {count} samples ({percentage:.1f}%)")

# Optuna objective for accuracy
def objective(trial):
    params = {
        'C': trial.suggest_float('C', 1e-5, 1e3, log=True),
        'penalty': trial.suggest_categorical('penalty', ['l1', 'l2', 'none', 'elasticnet']),
        'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0) if trial.params.get('penalty', 'l2') == 'elasticnet' else 0.0,
        'fit_intercept': trial.suggest_categorical('fit_intercept', [True, False]),
        'max_iter': trial.suggest_int('max_iter', 1500, 2000),
        'tol': trial.suggest_float('tol', 1e-6, 1e-2, log=True),
        'solver': trial.suggest_categorical('solver', ['qn']),
        'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced'])
    }

    lr = LogisticRegression(**params, verbose=False)
    lr.fit(reduced_embeddings_a, reduced_labels_a)

    dev_preds = lr.predict(dev_embeddings_a)
    accuracy = accuracy_score(dev_labels_a, dev_preds)

    print(f"Trial {trial.number} - Accuracy: {accuracy:.4f}")
    trial.set_user_attr("accuracy", accuracy)

    return accuracy  # Optimizing accuracy

# Progress callback
def progress_callback(study, trial):
    acc = trial.user_attrs['accuracy']
    print(f"Completed trial {trial.number} - Accuracy: {acc:.4f}")

# Run optimization
study = optuna.create_study(direction='maximize')
with tqdm(total=100, desc="LR Tuning Progress") as pbar:
    def update_progress(study, trial):
        pbar.update(1)
        progress_callback(study, trial)
    study.optimize(objective, n_trials=100, callbacks=[update_progress])

# Best result
best_params = study.best_params
print(f"\nBest Parameters: {best_params}")
print(f"Best Accuracy: {study.best_value:.4f}")

# Train final model with best parameters
lr = LogisticRegression(
    C=best_params['C'],
    penalty=best_params['penalty'],
    l1_ratio=best_params.get('l1_ratio', 0.0),
    fit_intercept=best_params['fit_intercept'],
    max_iter=best_params['max_iter'],
    tol=best_params['tol'],
    solver=best_params['solver'],
    class_weight=best_params['class_weight'],
    verbose=False
)
lr.fit(reduced_embeddings_a, reduced_labels_a)

# Evaluate on dev set
dev_preds = lr.predict(dev_embeddings_a)
print("\nFinal Classification Report:")
print(classification_report(dev_labels_a, dev_preds))


'''import numpy as np
from cuml.svm import SVC  # GPU-accelerated SVM
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
import os
import optuna

# Disable CUML debug logs
os.environ['CUML_LOG_LEVEL'] = 'error'

reduced_embeddings_a  = X_train_combined
dev_embeddings_a  = X_dev_combined
reduced_labels_a = y_train
dev_labels_a = y_dev


# Define Optuna objective for GPU SVM
def objective(trial):
    # Hyperparameter space for SVM
    params = {
        'C': trial.suggest_float('C', 1e-2, 1e3, log=True),
        'kernel': trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid', 'linear']),
        'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
        'degree': trial.suggest_int('degree', 2, 5)  # Only relevant for 'poly'
    }

    # Train SVM on GPU
    clf = SVC(
        C=params['C'],
        kernel=params['kernel'],
        gamma=params['gamma'],
        degree=params['degree'],
        probability=False  # faster, unless probabilities needed
    )
    
    clf.fit(reduced_embeddings_a, reduced_labels_a)

    # Evaluate on dev set
    dev_preds = clf.predict(dev_embeddings_a)
    weighted_f1 = f1_score(dev_labels_a, dev_preds, average='weighted')
    accuracy = accuracy_score(dev_labels_a, dev_preds)

    print(f"Trial {trial.number} - Weighted F1: {weighted_f1:.4f}, Accuracy: {accuracy:.4f}")'

    trial.set_user_attr("accuracy", accuracy)
    report = classification_report(dev_labels_a, dev_preds, output_dict=True)
    for label in report:
        if label.isdigit():
            trial.set_user_attr(f"f1_class_{label}", report[label]['f1-score'])

    return weighted_f1

# Enhanced progress callback
def progress_callback(study, trial):
    metrics = {
        'Weighted F1': trial.value,
        'Accuracy': trial.user_attrs['accuracy']
    }
    print(f"Completed trial {trial.number} - " +
          " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()]))

# Run Optuna with progress
study = optuna.create_study(direction='maximize')
with tqdm(total=400, desc="SVM Tuning Progress") as pbar:
    def update_progress(study, trial):
        pbar.update(1)
        progress_callback(study, trial)
    study.optimize(objective, n_trials=400, callbacks=[update_progress])

# Best model analysis
best_params = study.best_params
print(f"\nBest Parameters: {best_params}")
print(f"Best Weighted F1: {study.best_value:.4f}")

# Print class-wise F1 from best trial
print("\nClass-wise F1 Scores from Best Trial:")
for label in sorted([k.split('_')[-1] for k in study.best_trial.user_attrs if k.startswith('f1_class_')]):
    print(f"  Class {label}: {study.best_trial.user_attrs[f'f1_class_{label}']:.4f}")

# Train final model with best params
final_svm = SVC(
    C=best_params['C'],
    kernel=best_params['kernel'],
    gamma=best_params['gamma'],
    degree=best_params.get('degree', 3)
)
final_svm.fit(reduced_embeddings_a, reduced_labels_a)

# Final evaluation
dev_preds = final_svm.predict(dev_embeddings_a)'
print("\nFinal Classification Report:")
print(classification_report(dev_labels_a, dev_preds)) 

import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
import optuna

# Data references
reduced_embeddings_a = X_train_combined
dev_embeddings_a = X_dev_combined
reduced_labels_a = y_train
dev_labels_a = y_dev

# Convert to LightGBM dataset
train_dataset = lgb.Dataset(reduced_embeddings_a, label=reduced_labels_a)
num_classes = len(np.unique(reduced_labels_a))

# Objective function
def lgbm_objective(trial):
    params = {
        'objective': 'multiclass' if num_classes > 2 else 'binary',
        'metric': 'multi_logloss' if num_classes > 2 else 'binary_logloss',
        'num_class': num_classes if num_classes > 2 else 1,
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'device': 'gpu',
        'gpu_platform_id': 0,
        'gpu_device_id': 0,
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 255),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }

    model = lgb.train(
        params,
        train_dataset,
        num_boost_round=trial.suggest_int('n_estimators', 100, 500),
        verbose_eval=False
    )

    preds = model.predict(dev_embeddings_a)
    pred_labels = np.argmax(preds, axis=1) if num_classes > 2 else np.round(preds)

    weighted_f1 = f1_score(dev_labels_a, pred_labels, average='weighted')
    acc = accuracy_score(dev_labels_a, pred_labels)

    print(f"Trial {trial.number} - Weighted F1: {weighted_f1:.4f}, Accuracy: {acc:.4f}")
    trial.set_user_attr("accuracy", acc)

    report = classification_report(dev_labels_a, pred_labels, output_dict=True)
    for label in report:
        if label.isdigit():
            trial.set_user_attr(f"f1_class_{label}", report[label]['f1-score'])

    return weighted_f1

# Callback
def lgbm_progress_callback(study, trial):
    print(f"Completed trial {trial.number} - "
          f"Weighted F1: {trial.value:.4f} | Accuracy: {trial.user_attrs['accuracy']:.4f}")

# Run Optuna
study = optuna.create_study(direction='maximize')
with tqdm(total=400, desc="LGBM Tuning Progress") as pbar:
    def update_lgbm_progress(study, trial):
        pbar.update(1)
        lgbm_progress_callback(study, trial)
    study.optimize(lgbm_objective, n_trials=400, callbacks=[update_lgbm_progress])

# Best trial
best_params = study.best_params
print(f"\nBest Parameters: {best_params}")
print(f"Best Weighted F1: {study.best_value:.4f}")

print("\nClass-wise F1 Scores from Best Trial:")
for label in sorted([k.split('_')[-1] for k in study.best_trial.user_attrs if k.startswith('f1_class_')]):
    print(f"  Class {label}: {study.best_trial.user_attrs[f'f1_class_{label}']:.4f}")

# Train final model
best_params.update({
    'objective': 'multiclass' if num_classes > 2 else 'binary',
    'metric': 'multi_logloss' if num_classes > 2 else 'binary_logloss',
    'num_class': num_classes if num_classes > 2 else 1,
    'boosting_type': 'gbdt',
    'verbosity': -1,
    'device': 'gpu'
})

final_model = lgb.train(
    best_params,
    train_dataset,
    num_boost_round=best_params.get('n_estimators', 200)
)

# Final predictions
final_preds = final_model.predict(dev_embeddings_a)
final_labels = np.argmax(final_preds, axis=1) if num_classes > 2 else np.round(final_preds)

print("\nFinal Classification Report:")
print(classification_report(dev_labels_a, final_labels))
'''
