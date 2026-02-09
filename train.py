# =========================
# Import required libraries
# =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn utilities for preprocessing, splitting, and evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.utils import class_weight
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
        precision_recall_curve,
        roc_curve
)
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import matthews_corrcoef

# TensorFlow / Keras for deep learning
import tensorflow as tf
from tensorflow.keras import layers, callbacks, regularizers


# =========================
# Dataset path
# =========================
DATA_PATH = "data/transaction_dataset.csv"


def main():
    # =========================
    # 1. Load dataset
    # =========================
    # Load the Ethereum fraud detection dataset into a pandas DataFrame
    df = pd.read_csv(DATA_PATH)

    # =========================
    # 2. Drop useless / identifier columns
    # =========================
    # These columns do not carry predictive information:
    # - "Unnamed: 0" : CSV index artifact
    # - "Index"      : row counter
    # - "Address"    : unique identifier (can cause memorization / leakage)
    drop_cols = ["Unnamed: 0", "Index", "Address"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # =========================
    # 3. Separate target and features
    # =========================
    # FLAG is the target:
    # 0 -> Normal account
    # 1 -> Fraudulent account
    y = df["FLAG"].astype(int)
    X = df.drop(columns=["FLAG"])

    # =========================
    # 4. Handle categorical features (ERC20 token types)
    # =========================
    # These columns contain text values (token names),
    # which neural networks cannot process directly.
    cat_cols = [
        c for c in [
            "ERC20 most sent token type",
            "ERC20_most_rec_token_type"
        ] if c in X.columns
    ]

    # Fill missing categorical values and convert to string
    for c in cat_cols:
        X[c] = X[c].fillna("NONE").astype(str)

    # One-hot encode categorical columns
    # This converts token names into binary indicator columns
    X = pd.get_dummies(X, columns=cat_cols)

    # =========================
    # 5. Ensure numeric values and handle NaN / infinity
    # =========================
    # Convert everything to numeric (non-numeric -> NaN)
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values (can break training) with NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # Impute missing values using the median (robust to outliers)
    X = X.fillna(X.median(numeric_only=True))

    # =========================
    # 6. Train / validation split (stratified)
    # =========================
    # Stratification preserves the fraud ratio in both splits
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # =========================
    # 7. Remove constant (zero-variance) features
    # =========================
    # After one-hot encoding, some columns may be constant.
    # These provide no information and can cause numerical issues.
    vt = VarianceThreshold(threshold=0.0)
    X_train = vt.fit_transform(X_train)
    X_val = vt.transform(X_val)
    
    # =========================
    # 8. Feature scaling (before feature engineering)
    # =========================
    # Standardize features to mean=0, std=1
    # This is essential for stable neural network training
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # =========================
    # 9. Handle class imbalance with class weights
    # =========================
    # Fraud is the minority class → penalize its mistakes more
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weights = {
        0: float(weights[0]),  # normal
        1: float(weights[1]) * 1.5   # fraud - boost fraud weight more
    }
    print("Class weights:", class_weights)

    # =========================
    # 10. Build improved deep learning model
    # =========================
    # Deeper MLP with skip connections and better regularization
    input_layer = layers.Input(shape=(X_train.shape[1],))
    
    # First block - wider
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(input_layer)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    
    # Second block
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)
    
    # Third block
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    
    # Fourth block
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    
    # Output layer: probability of fraud
    output = layers.Dense(1, activation="sigmoid")(x)
    
    model = tf.keras.Model(inputs=input_layer, outputs=output)

    # Optimizer with gradient clipping for numerical stability
    opt = tf.keras.optimizers.Adam(
        learning_rate=1e-3,
        clipnorm=1.0
    )

    # Compile model with binary crossentropy and comprehensive metrics
    model.compile(
        optimizer=opt,
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="auc_pr"),   # Best for imbalanced data
            tf.keras.metrics.AUC(curve="ROC", name="auc_roc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ]
    )

    # =========================
    # 11. Training callbacks
    # =========================
    # Early stopping: stop when PR-AUC stops improving
    early_stop = callbacks.EarlyStopping(
        monitor="val_auc_pr",
        mode="max",
        patience=10,
        restore_best_weights=True
    )

    # Reduce learning rate when validation loss plateaus
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7
    )
    
    # Model checkpoint to save best model
    checkpoint = callbacks.ModelCheckpoint(
        "best_fraud_model.keras",
        monitor="val_auc_pr",
        mode="max",
        save_best_only=True,
        verbose=0
    )

    # =========================
    # 12. Train the model
    # =========================
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,  # Larger batch for stability
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr, checkpoint],
        verbose=1
    )

    # =========================
    # 13. Visualize training history
    # =========================
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training and Validation Metrics Over Epochs', fontsize=16, fontweight='bold')
    
    # Plot 1: Loss
    axes[0, 0].plot(history.history['loss'], label='Training Loss', linewidth=2, color='#2E86AB')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='#A23B72')
    axes[0, 0].set_title('Loss Over Epochs', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Precision
    axes[0, 1].plot(history.history['precision'], label='Training Precision', linewidth=2, color='#2E86AB')
    axes[0, 1].plot(history.history['val_precision'], label='Validation Precision', linewidth=2, color='#A23B72')
    axes[0, 1].set_title('Precision Over Epochs', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Recall
    axes[0, 2].plot(history.history['recall'], label='Training Recall', linewidth=2, color='#2E86AB')
    axes[0, 2].plot(history.history['val_recall'], label='Validation Recall', linewidth=2, color='#A23B72')
    axes[0, 2].set_title('Recall Over Epochs', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Recall')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: ROC-AUC
    axes[1, 0].plot(history.history['auc_roc'], label='Training ROC-AUC', linewidth=2, color='#2E86AB')
    axes[1, 0].plot(history.history['val_auc_roc'], label='Validation ROC-AUC', linewidth=2, color='#A23B72')
    axes[1, 0].set_title('ROC-AUC Over Epochs', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('ROC-AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: PR-AUC
    axes[1, 1].plot(history.history['auc_pr'], label='Training PR-AUC', linewidth=2, color='#2E86AB')
    axes[1, 1].plot(history.history['val_auc_pr'], label='Validation PR-AUC', linewidth=2, color='#A23B72')
    axes[1, 1].set_title('PR-AUC Over Epochs', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('PR-AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Learning Rate
    axes[1, 2].plot(history.history['learning_rate'], linewidth=2, color='#F18F01')
    axes[1, 2].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Learning Rate')
    axes[1, 2].set_yscale('log')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("\nTraining history plots saved as 'training_history.png'")
    plt.show()

    # =========================
    # 14. Model evaluation with optimized threshold
    # =========================
    # Predict probabilities on validation set
    y_prob = model.predict(X_val, verbose=0).ravel()
    
    # Find optimal threshold using precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_val, y_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    print(f"\nOptimal threshold: {optimal_threshold:.4f}")
    print(f"Optimal F1-score: {f1_scores[optimal_idx]:.4f}")
    
    # --- Decision support: table of thresholds -> precision / recall / F1 ---
    # Build a candidate threshold list (include 0.5 and the optimal threshold)
    candidate_thresholds = np.concatenate([
        thresholds,
        [0.5, optimal_threshold, 0.0, 1.0]
    ])
    candidate_thresholds = np.unique(np.clip(candidate_thresholds, 0.0, 1.0))

    rows = []
    for t in candidate_thresholds:
        y_t = (y_prob >= t).astype(int)
        p = precision_score(y_val, y_t, average='binary', zero_division=0)
        r = recall_score(y_val, y_t, average='binary', zero_division=0)
        f1 = f1_score(y_val, y_t, average='binary', zero_division=0)
        rows.append((t, p, r, f1))

    thresh_df = pd.DataFrame(rows, columns=['threshold', 'precision', 'recall', 'f1'])
    thresh_df = thresh_df.sort_values(by='f1', ascending=False).reset_index(drop=True)

    print('\nTop thresholds by F1:')
    print(thresh_df.head(10).to_string(index=False, float_format='%.4f'))

    # Recommend thresholds by target criteria
    # Highest recall among thresholds with precision >= 0.90
    prec_target_df = thresh_df[thresh_df['precision'] >= 0.90]
    if not prec_target_df.empty:
        best_prec_thresh = prec_target_df.sort_values(by='recall', ascending=False).iloc[0]
        print(f"\nRecommended threshold with precision>=0.90: {best_prec_thresh['threshold']:.4f} "
              f"(prec={best_prec_thresh['precision']:.4f}, rec={best_prec_thresh['recall']:.4f}, f1={best_prec_thresh['f1']:.4f})")
    else:
        print("\nNo threshold found with precision>=0.90 in the candidate set.")

    # Highest precision among thresholds with recall >= 0.90
    recall_target_df = thresh_df[thresh_df['recall'] >= 0.90]
    if not recall_target_df.empty:
        best_recall_thresh = recall_target_df.sort_values(by='precision', ascending=False).iloc[0]
        print(f"Recommended threshold with recall>=0.90: {best_recall_thresh['threshold']:.4f} "
              f"(prec={best_recall_thresh['precision']:.4f}, rec={best_recall_thresh['recall']:.4f}, f1={best_recall_thresh['f1']:.4f})")
    else:
        print("No threshold found with recall>=0.90 in the candidate set.")

    # Convert probabilities to class labels using optimal threshold
    y_pred = (y_prob >= optimal_threshold).astype(int)

    # Print evaluation metrics
    print("\nClassification Report (Optimized Threshold):\n",
          classification_report(y_val, y_pred, digits=4))

    print("Confusion Matrix:\n",
          confusion_matrix(y_val, y_pred))

    print("ROC-AUC:", roc_auc_score(y_val, y_prob))
    print("PR-AUC:", average_precision_score(y_val, y_prob))

    # Macro-average precision / recall / F1 (for the optimized threshold)
    macro_p = precision_score(y_val, y_pred, average='macro', zero_division=0)
    macro_r = recall_score(y_val, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
    print(f"\nMacro avg    {macro_p:.4f}    {macro_r:.4f}    {macro_f1:.4f}")

    # Single-line overall model summary (concise, non-class-specific)
    overall_acc = accuracy_score(y_val, y_pred)
    balanced_acc = balanced_accuracy_score(y_val, y_pred)
    roc_auc = roc_auc_score(y_val, y_prob)
    pr_auc = average_precision_score(y_val, y_prob)

    # Compute MCC here so it's available for the overall summary
    mcc = matthews_corrcoef(y_val, y_pred)

    print("\nOverall model summary:")
    print(f"Accuracy: {overall_acc:.4f}, Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro Precision: {macro_p:.4f}, Macro Recall: {macro_r:.4f}, Macro F1: {macro_f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}, PR-AUC: {pr_auc:.4f}, MCC: {mcc:.4f}")
    # =========================
    # Macro-average ROC and PR curves (one-vs-rest for binary)
    # =========================
    # Prepare per-class true labels and scores
    y_prob_pos = y_prob
    y_prob_neg = 1.0 - y_prob

    pr_curves = {}
    roc_curves = {}
    ap_scores = []
    roc_auc_scores = []
    for cls in [0, 1]:
        y_true_cls = (y_val == cls).astype(int)
        y_score_cls = y_prob_pos if cls == 1 else y_prob_neg

        p, r, _ = precision_recall_curve(y_true_cls, y_score_cls)
        fpr, tpr, _ = roc_curve(y_true_cls, y_score_cls)

        pr_curves[cls] = (p, r)
        roc_curves[cls] = (fpr, tpr)

        ap = average_precision_score(y_true_cls, y_score_cls)
        try:
            roc_auc_cls = roc_auc_score(y_true_cls, y_score_cls)
        except Exception:
            roc_auc_cls = np.nan
        ap_scores.append(ap)
        roc_auc_scores.append(roc_auc_cls)

    # Macro-average AUCs (simple average of per-class AUCs)
    macro_ap = float(np.nanmean(ap_scores))
    macro_roc_auc = float(np.nanmean(roc_auc_scores))
    print(f"Macro-average PR-AUC: {macro_ap:.4f}")
    print(f"Macro-average ROC-AUC: {macro_roc_auc:.4f}")

    # Interpolate on a fixed grid to compute macro-average PR curve
    recall_grid = np.linspace(0, 1, 1000)
    precision_interps = []
    for cls in pr_curves:
        p, r = pr_curves[cls]
        # precision_recall_curve returns precision for decreasing thresholds; recall is non-decreasing
        # interp requires increasing x; ensure r is increasing
        precision_interps.append(np.interp(recall_grid, r[::-1], p[::-1]))
    macro_precision = np.mean(precision_interps, axis=0)

    # Interpolate ROC TPR on fixed FPR grid for macro-average ROC
    fpr_grid = np.linspace(0, 1, 1000)
    tpr_interps = []
    for cls in roc_curves:
        fpr, tpr = roc_curves[cls]
        tpr_interps.append(np.interp(fpr_grid, fpr, tpr))
    macro_tpr = np.mean(tpr_interps, axis=0)

    # Plot per-class and macro-average PR and ROC curves
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    # PR curves
    for cls, (p, r) in pr_curves.items():
        ax[0].plot(r, p, lw=1.5, alpha=0.6, label=f'PR curve (class {cls})')
    ax[0].plot(recall_grid, macro_precision, lw=3, color='#000000', label=f'Macro-average PR (AP={macro_ap:.3f})')
    ax[0].set_xlabel('Recall')
    ax[0].set_ylabel('Precision')
    ax[0].set_title('Precision-Recall Curves')
    ax[0].legend()
    ax[0].grid(True, alpha=0.2)

    # ROC curves
    for cls, (fpr, tpr) in roc_curves.items():
        ax[1].plot(fpr, tpr, lw=1.5, alpha=0.6, label=f'ROC curve (class {cls})')
    ax[1].plot(fpr_grid, macro_tpr, lw=3, color='#000000', label=f'Macro-average ROC (AUC={macro_roc_auc:.3f})')
    ax[1].plot([0, 1], [0, 1], linestyle='--', color='grey', alpha=0.6)
    ax[1].set_xlabel('False Positive Rate')
    ax[1].set_ylabel('True Positive Rate')
    ax[1].set_title('ROC Curves')
    ax[1].legend()
    ax[1].grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig('macro_average_curves.png', dpi=300, bbox_inches='tight')
    print("\nMacro-average PR and ROC curves saved as 'macro_average_curves.png'")
    plt.show()
    
    # =========================
    # 15. Visualize Confusion Matrix and Classification Metrics
    # =========================
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Model Evaluation: Confusion Matrix and Performance Metrics', fontsize=16, fontweight='bold')
    
    # Plot 1: Confusion Matrix Heatmap
    cm = confusion_matrix(y_val, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=axes[0],
                xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'],
                annot_kws={'size': 16, 'weight': 'bold'})
    axes[0].set_title('Confusion Matrix (Optimized Threshold)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=11)
    axes[0].set_xlabel('Predicted Label', fontsize=11)
    
    # Add text annotations for clarity
    axes[0].text(0.5, -0.15, f'True Negatives: {cm[0,0]}', ha='center', transform=axes[0].transAxes, fontsize=10)
    axes[0].text(1.5, -0.15, f'False Positives: {cm[0,1]}', ha='center', transform=axes[0].transAxes, fontsize=10, color='red')
    axes[0].text(0.5, -0.25, f'False Negatives: {cm[1,0]}', ha='center', transform=axes[0].transAxes, fontsize=10, color='red')
    axes[0].text(1.5, -0.25, f'True Positives: {cm[1,1]}', ha='center', transform=axes[0].transAxes, fontsize=10)
    
    # Plot 2: Overall Model Metrics Bar Chart (single set, non-class-specific)
    # Ensure MCC is available (computed earlier); if not, compute it here
    try:
        mcc_val = mcc
    except NameError:
        mcc_val = matthews_corrcoef(y_val, y_pred)

    # Keep only macro-averaged metrics in the chart
    overall_metrics = {
        'Accuracy': overall_acc,
        'Macro Precision': macro_p,
        'Macro Recall': macro_r,
        'Macro F1': macro_f1,
    }

    labels = list(overall_metrics.keys())
    values = [overall_metrics[k] for k in labels]

    colors = ['#2E86AB', '#A23B72', '#FFA600', '#F18F01']

    x = np.arange(len(labels))
    bars = axes[1].bar(x, values, color=colors[:len(labels)])

    axes[1].set_title('Accuracy and Macro-average Metrics', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Score', fontsize=11)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha='right')
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2., val,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_metrics.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix and metrics visualization saved as 'confusion_matrix_metrics.png'")
    plt.show()
    
    # Also show results with default 0.5 threshold for comparison
    y_pred_default = (y_prob >= 0.5).astype(int)
    print("\n" + "="*50)
    print("Classification Report (Default 0.5 Threshold):\n",
          classification_report(y_val, y_pred_default, digits=4))
    print("Confusion Matrix:\n",
          confusion_matrix(y_val, y_pred_default))


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    main()
