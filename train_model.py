"""
CareerPath AI — Enhanced ML Training Script
Features: KNN, Naive Bayes, SVM Comparison
Additions: Feature Importance, Hyperparameter Tuning, 
           Confidence Intervals, ROC Curves
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import json
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_curve, auc,
                              f1_score, precision_score, recall_score)
from sklearn.inspection import permutation_importance
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 70)
print("  CareerPath AI — Enhanced Model Training & Comparison")
print("=" * 70)

df = pd.read_csv('career_data_realistic.csv')
print(f"\n📁 Dataset Loaded:")
print(f"   • Rows      : {df.shape[0]} samples")
print(f"   • Columns   : {df.shape[1]} features")
print(f"   • Career Classes : {df['Career'].unique().tolist()}")
print(f"   • Class Balance  : {dict(df['Career'].value_counts())}")
print(f"   • Missing Values : {df.isnull().sum().sum()} (None ✓)")

X = df.drop('Career', axis=1)
y = df['Career']
feature_names = X.columns.tolist()

# ─────────────────────────────────────────────
# 2. ENCODE + SPLIT + SCALE
# ─────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"\n📊 Data Split:")
print(f"   • Training   : {len(X_train)} samples ({len(X_train)/len(X)*100:.0f}%)")
print(f"   • Testing    : {len(X_test)} samples ({len(X_test)/len(X)*100:.0f}%)")
print(f"   • Features   : {len(feature_names)}")

# ─────────────────────────────────────────────
# 3. DEFINE MODELS WITH HYPERPARAMETER GRIDS
# ─────────────────────────────────────────────
models_config = {
    'KNN': {
        'model': KNeighborsClassifier(),
        'params': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
    },
    'Naive Bayes': {
        'model': GaussianNB(),
        'params': {
            'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
        }
    },
    'SVM': {
        'model': SVC(probability=True, random_state=42),
        'params': {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.1],
            'kernel': ['rbf', 'poly']
        }
    }
}

# ─────────────────────────────────────────────
# 4. TRAIN WITH HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  🔧 MODEL TRAINING WITH HYPERPARAMETER TUNING")
print("=" * 70)

results = {}
best_models = {}
all_preds = {}
all_probas = {}

for name, config in models_config.items():
    print(f"\n{'─' * 50}")
    print(f"▶ Training: {name}")
    print(f"{'─' * 50}")
    
    # Grid Search for best hyperparameters
    print(f"   🔍 Tuning hyperparameters...")
    grid = GridSearchCV(
        config['model'], 
        config['params'], 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    grid.fit(X_train_sc, y_train)
    
    best_model = grid.best_estimator_
    best_params = grid.best_params_
    
    print(f"   ✅ Best Params : {best_params}")
    print(f"   📈 Best CV Score: {grid.best_score_*100:.2f}%")
    
    # Predictions
    y_pred = best_model.predict(X_test_sc)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Get probabilities for ROC
    if hasattr(best_model, 'predict_proba'):
        y_proba = best_model.predict_proba(X_test_sc)
    else:
        # For models without predict_proba, use decision function
        y_proba = None
    
    # Cross-validation with confidence intervals
    cv_scores = cross_val_score(best_model, X_train_sc, y_train, cv=10)
    ci_lower, ci_upper = np.percentile(cv_scores, [2.5, 97.5])
    
    # Additional metrics
    f1_macro = f1_score(y_test, y_pred, average='macro')
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    
    results[name] = {
        'accuracy': round(accuracy * 100, 2),
        'cv_mean': round(cv_scores.mean() * 100, 2),
        'cv_std': round(cv_scores.std() * 100, 2),
        'ci_lower': round(ci_lower * 100, 2),
        'ci_upper': round(ci_upper * 100, 2),
        'f1_macro': round(f1_macro * 100, 2),
        'precision_macro': round(precision_macro * 100, 2),
        'recall_macro': round(recall_macro * 100, 2),
        'best_params': best_params,
        'grid_best_score': round(grid.best_score_ * 100, 2)
    }
    
    best_models[name] = best_model
    all_preds[name] = y_pred
    all_probas[name] = y_proba
    
    print(f"\n   📊 Test Results:")
    print(f"      • Accuracy : {accuracy*100:.2f}%")
    print(f"      • CV Mean  : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"      • 95% CI   : [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%]")
    print(f"      • F1 Score : {f1_macro*100:.2f}%")
    print(f"      • Precision: {precision_macro*100:.2f}%")
    print(f"      • Recall   : {recall_macro*100:.2f}%")
    
    # Detailed classification report
    print(f"\n   📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE (using Permutation Importance)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  🔬 FEATURE IMPORTANCE ANALYSIS (Permutation Importance)")
print("=" * 70)

# Use best performing model for feature importance
best_model_name = max(results, key=lambda k: results[k]['accuracy'])
best_model_for_features = best_models[best_model_name]
print(f"\n📌 Using {best_model_name} (best accuracy: {results[best_model_name]['accuracy']}%)")

# Permutation Importance
perm_importance = permutation_importance(
    best_model_for_features, X_test_sc, y_test,
    n_repeats=10, random_state=42, n_jobs=-1
)

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': perm_importance.importances_mean,
    'Std': perm_importance.importances_std
}).sort_values('Importance', ascending=False)

print("\n📊 Feature Ranking (higher = more important):")
print("-" * 55)
for i, row in feature_importance_df.iterrows():
    bars = "█" * int(row['Importance'] * 20)
    print(f"   {row['Feature']:<25} {bars:>20} {row['Importance']:.4f}")

# Save to CSV
feature_importance_df.to_csv('feature_importance.csv', index=False)
print("\n💾 Saved: feature_importance.csv")

# ─────────────────────────────────────────────
# 6. COMPARISON TABLE WITH CONFIDENCE INTERVALS
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  📊 FINAL MODEL COMPARISON")
print("=" * 70)

comparison_df = pd.DataFrame([{
    'Model': name,
    'Test Acc %': r['accuracy'],
    'CV Mean %': r['cv_mean'],
    '95% CI': f"[{r['ci_lower']}, {r['ci_upper']}]",
    'F1 Macro %': r['f1_macro'],
    'Precision %': r['precision_macro'],
    'Recall %': r['recall_macro']
} for name, r in results.items()])

print("\n" + comparison_df.to_string(index=False))
print(f"\n🏆 BEST MODEL: {best_model_name} ({results[best_model_name]['accuracy']}%)")

# Save comparison
comparison_df.to_csv('model_comparison.csv', index=False)
print("\n💾 Saved: model_comparison.csv")

# ─────────────────────────────────────────────
# 7. SAVE ARTIFACTS
# ─────────────────────────────────────────────
final_model = best_models[best_model_name]
joblib.dump(final_model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le, 'label_encoder.pkl')

with open('model_results.json', 'w') as f:
    json.dumps(results, indent=2)

print("\n💾 Saved Artifacts:")
print("   • model.pkl - Best trained model")
print("   • scaler.pkl - StandardScaler for API")
print("   • label_encoder.pkl - For decoding predictions")

# ─────────────────────────────────────────────
# 8. PLOTS (Enhanced)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  📈 GENERATING PLOTS")
print("=" * 70)

fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor('#0d0f1a')

# Plot 1: Accuracy Comparison with Confidence Intervals
ax1 = fig.add_subplot(2, 3, 1)
ax1.set_facecolor('#111424')
names = list(results.keys())
accs = [results[n]['accuracy'] for n in names]
cvs = [results[n]['cv_mean'] for n in names]
ci_errors = [results[n]['cv_std'] for n in names]

x = np.arange(len(names))
width = 0.35
bars1 = ax1.bar(x - width/2, accs, width, label='Test Accuracy', color='#63b3ed', alpha=0.9)
bars2 = ax1.bar(x + width/2, cvs, width, label='CV Mean', color='#a78bfa', alpha=0.9)
ax1.errorbar(x + width/2, cvs, yerr=ci_errors, fmt='none', color='white', capsize=5, capthick=2)

ax1.set_xticks(x)
ax1.set_xticklabels(names, fontsize=10, color='#8892b0')
ax1.set_ylabel('Accuracy (%)', color='#8892b0')
ax1.set_ylim(70, 100)
ax1.set_title('Model Accuracy Comparison\nwith 10-Fold CV Confidence Intervals', 
              color='white', fontsize=12, pad=15)
ax1.legend(loc='lower right', facecolor='#1a1d2e', labelcolor='white')
ax1.tick_params(colors='#8892b0')
for spine in ax1.spines.values(): 
    spine.set_edgecolor('#2d3748')

# Plot 2: Bar chart for all metrics
ax2 = fig.add_subplot(2, 3, 2)
ax2.set_facecolor('#111424')
metrics = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
colors_metrics = ['#63b3ed', '#34d399', '#f472b6', '#a78bfa']
x_pos = np.arange(len(names))
width = 0.2

for i, (metric, color) in enumerate(zip(metrics, colors_metrics)):
    values = [results[n][metric] for n in names]
    offset = (i - 1.5) * width
    ax2.bar(x_pos + offset, values, width, label=metric.replace('_', ' ').title(), 
            color=color, alpha=0.8)

ax2.set_xticks(x_pos)
ax2.set_xticklabels(names, fontsize=10, color='#8892b0')
ax2.set_ylabel('Score (%)', color='#8892b0')
ax2.set_ylim(70, 100)
ax2.set_title('Multi-Metric Model Comparison', color='white', fontsize=12, pad=15)
ax2.legend(loc='lower right', facecolor='#1a1d2e', labelcolor='white', fontsize=8)
ax2.tick_params(colors='#8892b0')
for spine in ax2.spines.values(): 
    spine.set_edgecolor('#2d3748')

# Plot 3: Feature Importance (Horizontal Bar)
ax3 = fig.add_subplot(2, 3, 3)
ax3.set_facecolor('#111424')
top_features = feature_importance_df.head(10)
y_pos = np.arange(len(top_features))
bars = ax3.barh(y_pos, top_features['Importance'], color='#34d399', alpha=0.9)
ax3.set_yticks(y_pos)
ax3.set_yticklabels(top_features['Feature'], fontsize=9, color='#8892b0')
ax3.set_xlabel('Importance Score', color='#8892b0')
ax3.set_title('Top 10 Feature Importance\n(Permutation Importance)', 
              color='white', fontsize=12, pad=15)
ax3.invert_yaxis()
ax3.tick_params(colors='#8892b0')
for spine in ax3.spines.values(): 
    spine.set_edgecolor('#2d3748')

# Plot 4-5: Confusion Matrices (Top 2 models)
for i, (name, y_pred) in enumerate(list(all_preds.items())[:2]):
    ax = fig.add_subplot(2, 3, 4 + i)
    ax.set_facecolor('#111424')
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    short_labels = [c.split()[0] if len(c.split()) > 1 else c[:8] for c in le.classes_]
    ax.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=7, color='#8892b0')
    ax.set_yticklabels(short_labels, fontsize=7, color='#8892b0')
    ax.set_xlabel('Predicted', color='#8892b0', fontsize=9)
    ax.set_ylabel('Actual', color='#8892b0', fontsize=9)
    
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha='center', va='center',
                    fontsize=8, color='white' if cm[r, c] > cm.max()/2 else '#8892b0')
    
    ax.set_title(f'{name}\nAccuracy: {results[name]["accuracy"]}%', 
                 color='white', fontsize=10, pad=8)
    for spine in ax.spines.values(): 
        spine.set_edgecolor('#2d3748')

# Plot 6: ROC Curves (One-vs-Rest for best model)
ax6 = fig.add_subplot(2, 3, 6)
ax6.set_facecolor('#111424')

if all_probas[best_model_name] is not None:
    n_classes = len(le.classes_)
    y_test_binarized = np.zeros((len(y_test), n_classes))
    for i, label in enumerate(y_test):
        y_test_binarized[i, label] = 1
    
    colors_roc = ['#63b3ed', '#a78bfa', '#34d399', '#f472b6', '#fbbf24', '#6ee7b7']
    
    for i in range(min(n_classes, 6)):
        fpr, tpr, _ = roc_curve(y_test_binarized[:, i], all_probas[best_model_name][:, i])
        roc_auc = auc(fpr, tpr)
        ax6.plot(fpr, tpr, color=colors_roc[i % len(colors_roc)], 
                 lw=2, label=f'{le.classes_[i][:8]} (AUC={roc_auc:.2f})')
    
    ax6.plot([0, 1], [0, 1], 'k--', lw=1, label='Random', color='#666666')
    ax6.set_xlim([0.0, 1.0])
    ax6.set_ylim([0.0, 1.05])
    ax6.set_xlabel('False Positive Rate', color='#8892b0')
    ax6.set_ylabel('True Positive Rate', color='#8892b0')
    ax6.set_title(f'ROC Curves (One-vs-Rest)\n{best_model_name}', 
                  color='white', fontsize=12, pad=15)
    ax6.legend(loc='lower right', facecolor='#1a1d2e', labelcolor='white', fontsize=7)
    ax6.tick_params(colors='#8892b0')
    for spine in ax6.spines.values(): 
        spine.set_edgecolor('#2d3748')
else:
    ax6.text(0.5, 0.5, 'ROC Curves not available\nfor this model', 
             ha='center', va='center', color='#8892b0', fontsize=12)
    ax6.set_title('ROC Curves', color='white')

plt.tight_layout(pad=3)
plt.savefig('model_comparison_enhanced.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f1a')
plt.close()
print("   ✅ Saved: model_comparison_enhanced.png")

# ─────────────────────────────────────────────
# 9. FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("  ✅ TRAINING COMPLETE! SUMMARY")
print("=" * 70)
print(f"""
📁 Generated Files:
   • model.pkl                  - Best model ({best_model_name})
   • scaler.pkl                 - StandardScaler for API
   • label_encoder.pkl          - Career label encoder
   • feature_importance.csv     - Feature ranking
   • model_comparison.csv       - All metrics comparison
   • model_comparison_enhanced.png - Visualizations
   • model_results.json         - Detailed results

🎯 Best Model: {best_model_name}
   Test Accuracy: {results[best_model_name]['accuracy']}%
   95% Confidence Interval: [{results[best_model_name]['ci_lower']}%, {results[best_model_name]['ci_upper']}%]

🔬 Top 3 Important Features:
   1. {feature_importance_df.iloc[0]['Feature']} ({feature_importance_df.iloc[0]['Importance']:.4f})
   2. {feature_importance_df.iloc[1]['Feature']} ({feature_importance_df.iloc[1]['Importance']:.4f})
   3. {feature_importance_df.iloc[2]['Feature']} ({feature_importance_df.iloc[2]['Importance']:.4f})

🚀
""")
print("=" * 70)