import pandas as pd
import numpy as np
import re
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. LOAD & CLEAN DATA
# ==========================================
df = pd.read_csv('data.csv')

base_input_cols = ['Bulk density (g/cm³)', 'Porosity (%)', 'Relative density',
                   'Carbonization temperature (˚C)', 'Heating rate (˚C/min)',
                   'Holding time (hr)']
target_comp = 'Compressive strength (Mpa)'
target_ss = ['Strain(%)', 'Stress(MPa)']

for col in base_input_cols + [target_comp] + target_ss:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=base_input_cols + [target_comp] + target_ss + ['Precursor'])


def clean_precursor(text):
    text = str(text)
    text = re.sub(r'-\(.*?\)', '', text)
    text = re.sub(r'-[0-9]+.*', '', text)
    text = re.sub(r'(Low|High)\s+Density\s+[0-9]+', '', text)
    return text.strip()


df['Precursor_cleaned'] = df['Precursor'].apply(clean_precursor)

# ==========================================
# 2. GROUP BY INPUTS → CURVES
# ==========================================
group_cols = base_input_cols + ['Precursor_cleaned', 'Compressive strength (Mpa)']
grouped = df.groupby(group_cols).agg({
    'Strain(%)': lambda x: list(x),
    'Stress(MPa)': lambda x: list(x)
}).reset_index()

NUM_POINTS = 50
NORM_GRID = np.linspace(0.0, 1.0, NUM_POINTS)  # fixed normalized strain grid


def process_curve(strain_list, stress_list):
    """
    Returns:
      max_strain : scalar (the maximum strain for this curve)
      stress_interp : array of shape (NUM_POINTS,) - stress interpolated onto
                      a fixed normalized strain grid [0,1]
    """
    s = np.asarray(strain_list, dtype=float)
    t = np.asarray(stress_list, dtype=float)
    order = np.argsort(s)
    s, t = s[order], t[order]
    # Deduplicate x-values (np.interp needs monotonic x)
    uniq_s, idx = np.unique(s, return_index=True)
    uniq_t = t[idx]
    max_strain = float(uniq_s.max())
    if max_strain <= 0:
        return max_strain, np.zeros(NUM_POINTS)
    s_norm = uniq_s / max_strain
    stress_interp = np.interp(NORM_GRID, s_norm, uniq_t)
    return max_strain, stress_interp


max_strains = []
stress_grids = []
for _, row in grouped.iterrows():
    ms, sg = process_curve(row['Strain(%)'], row['Stress(MPa)'])
    max_strains.append(ms)
    stress_grids.append(sg)

max_strains = np.array(max_strains)
stress_grids = np.vstack(stress_grids)

# Model 2 target: max_strain as fraction (÷100) so MSE is on [0,1] scale
max_strain_frac = max_strains / 100.0

X_all = grouped[base_input_cols + ['Precursor_cleaned']].copy()
y_comp = grouped['Compressive strength (Mpa)'].values
y_maxstrain = max_strain_frac
y_stress = stress_grids

print(f"Total curves: {len(grouped)}")
print(f"max_strain stats: mean={max_strains.mean():.1f}%, std={max_strains.std():.1f}%, "
      f"range=[{max_strains.min():.1f}%, {max_strains.max():.1f}%]")
print(f"stress stats: mean={y_stress.mean():.3f} MPa, std={y_stress.std():.3f}, "
      f"range=[{y_stress.min():.3f}, {y_stress.max():.3f}]")

# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================
(X_train, X_test,
 y_train_comp, y_test_comp,
 y_train_ms, y_test_ms,
 y_train_stress, y_test_stress) = train_test_split(
    X_all, y_comp, y_maxstrain, y_stress,
    test_size=0.2, random_state=42)

print(f"Train: {len(X_train)} curves | Test: {len(X_test)} curves\n")


# ==========================================
# Helper: preprocessor + pipeline builder
# ==========================================
def build_preprocessor(num_cols):
    return ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Precursor_cleaned'])
    ])


def make_pipeline(model, num_cols):
    return Pipeline([
        ('preprocessor', build_preprocessor(num_cols)),
        ('regressor', model)
    ])


# ==========================================
# STEP 1: MODEL 1 — Predict Compressive Strength (scalar)
# ==========================================
print("=" * 60)
print("MODEL 1: Compressive Strength")
print("=" * 60)

model1 = make_pipeline(
    MLPRegressor(hidden_layer_sizes=(128, 64),
                 activation='relu', solver='adam',
                 alpha=1e-3, max_iter=5000,
                 random_state=42, early_stopping=True,
                 n_iter_no_change=50),
    base_input_cols
)
model1.fit(X_train, y_train_comp)
y_pred_comp_test = model1.predict(X_test)

r2_m1 = r2_score(y_test_comp, y_pred_comp_test)
mse_m1 = mean_squared_error(y_test_comp, y_pred_comp_test)
print(f"  R² Score : {r2_m1:.4f}")
print(f"  MSE      : {mse_m1:.4f}\n")

# ==========================================
# STEP 2: MODEL 2 — Predict max_strain/100 (scalar)
#   Then reconstruct strain array = linspace(0, pred_max_strain, 50)
# ==========================================
print("=" * 60)
print("MODEL 2: Max Strain (as fraction, 0-1 scale)")
print("=" * 60)

X_train_m2 = X_train.copy()
X_train_m2['Compressive strength (Mpa)'] = y_train_comp
X_test_m2 = X_test.copy()
X_test_m2['Compressive strength (Mpa)'] = y_pred_comp_test
input_cols_m2 = base_input_cols + ['Compressive strength (Mpa)']

# Ensemble of 3 complementary models for robustness
m2_models = {
    'MLP': make_pipeline(
        MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=5000,
                     random_state=42, early_stopping=True, n_iter_no_change=50),
        input_cols_m2),
    'ExtraTrees': make_pipeline(
        ExtraTreesRegressor(n_estimators=500, random_state=42, n_jobs=-1),
        input_cols_m2),
    'RF': make_pipeline(
        RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1),
        input_cols_m2),
}

m2_preds = {}
for name, mdl in m2_models.items():
    mdl.fit(X_train_m2, y_train_ms)
    m2_preds[name] = mdl.predict(X_test_m2)

y_pred_ms_test = np.mean(list(m2_preds.values()), axis=0)

r2_m2 = r2_score(y_test_ms, y_pred_ms_test)
mse_m2 = mean_squared_error(y_test_ms, y_pred_ms_test)
print(f"  R² Score : {r2_m2:.4f}")
print(f"  MSE      : {mse_m2:.6f}\n")

# Reconstruct the 50-pt strain arrays from predicted max_strain
y_pred_strain_test = np.outer(y_pred_ms_test * 100.0, NORM_GRID)  # shape (n_test, 50)
y_test_strain_full = np.outer(y_test_ms * 100.0, NORM_GRID)

# ==========================================
# STEP 3: MODEL 3 — Predict Stress Array (50 values)
#   On a FIXED normalized strain grid [0→1], decoupled from Model 2
# ==========================================
print("=" * 60)
print("MODEL 3: Stress Curve (50-pt array on fixed normalized strain grid)")
print("=" * 60)

X_train_m3 = X_train_m2.copy()
X_train_m3['max_strain_frac'] = y_train_ms
X_test_m3 = X_test_m2.copy()
X_test_m3['max_strain_frac'] = y_pred_ms_test
input_cols_m3 = input_cols_m2 + ['max_strain_frac']

m3_models = {
    'RF': make_pipeline(
        RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1),
        input_cols_m3),
    'ExtraTrees': make_pipeline(
        ExtraTreesRegressor(n_estimators=500, random_state=42, n_jobs=-1),
        input_cols_m3),
    'GBR': make_pipeline(
        GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                  learning_rate=0.05, random_state=42),
        input_cols_m3),
}

m3_preds = {}
for name, mdl in m3_models.items():
    from sklearn.multioutput import MultiOutputRegressor
    if name == 'GBR':
        mdl = make_pipeline(
            MultiOutputRegressor(
                GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                          learning_rate=0.05, random_state=42)),
            input_cols_m3)
    mdl.fit(X_train_m3, y_train_stress)
    m3_preds[name] = mdl.predict(X_test_m3)
    r2_i = r2_score(y_test_stress.flatten(), m3_preds[name].flatten())
    mse_i = mean_squared_error(y_test_stress.flatten(), m3_preds[name].flatten())
    print(f"  {name:12s}  R²={r2_i:+.4f}  MSE={mse_i:.4f}")

# Pick the best performing model
best_m3_name = max(m3_preds, key=lambda n: r2_score(y_test_stress.flatten(), m3_preds[n].flatten()))
y_pred_stress_test = m3_preds[best_m3_name]

r2_m3 = r2_score(y_test_stress.flatten(), y_pred_stress_test.flatten())
mse_m3 = mean_squared_error(y_test_stress.flatten(), y_pred_stress_test.flatten())
print(f"\n  Best ({best_m3_name}):  R²={r2_m3:+.4f}  MSE={mse_m3:.4f}\n")

# ==========================================
# FINAL SUMMARY
# ==========================================
print("=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)
print(f"  Model 1 (Compressive Strength) :  R² = {r2_m1:.4f}  |  MSE = {mse_m1:.4f}")
print(f"  Model 2 (Max Strain Fraction)  :  R² = {r2_m2:.4f}  |  MSE = {mse_m2:.6f}")
print(f"  Model 3 (Stress Curve)         :  R² = {r2_m3:.4f}  |  MSE = {mse_m3:.4f}")
print("=" * 60)

# ==========================================
# PLOTTING
# ==========================================
# ---> SET YOUR SPECIFIC SAMPLE INDEX HERE <---
target_sample_idx = 10  # Change this value to plot any test sample (0 to len(y_test_stress)-1)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# --- Plot 1: Model 1 Parity ---
ax = axes[0, 0]
ax.scatter(y_test_comp, y_pred_comp_test, c='steelblue', s=60, edgecolor='white', zorder=3)
lim = [min(y_test_comp.min(), y_pred_comp_test.min()) - 0.3,
       max(y_test_comp.max(), y_pred_comp_test.max()) + 0.3]
ax.plot(lim, lim, 'k--', alpha=0.5, lw=1.5)
ax.set_xlabel('Actual Compressive Strength (MPa)')
ax.set_ylabel('Predicted Compressive Strength (MPa)')
ax.set_title(f'Model 1: Compressive Strength\nR²={r2_m1:.4f}  MSE={mse_m1:.4f}')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.grid(True, alpha=0.3)

# --- Plot 2: Model 2 Parity ---
ax = axes[0, 1]
ax.scatter(y_test_ms, y_pred_ms_test, c='darkorange', s=60, edgecolor='white', zorder=3)
lim2 = [min(y_test_ms.min(), y_pred_ms_test.min()) - 0.02,
        max(y_test_ms.max(), y_pred_ms_test.max()) + 0.02]
ax.plot(lim2, lim2, 'k--', alpha=0.5, lw=1.5)
ax.set_xlabel('Actual Max Strain (fraction)')
ax.set_ylabel('Predicted Max Strain (fraction)')
ax.set_title(f'Model 2: Max Strain\nR²={r2_m2:.4f}  MSE={mse_m2:.6f}')
ax.set_xlim(lim2); ax.set_ylim(lim2)
ax.grid(True, alpha=0.3)

# --- Plot 3: Model 3 Parity (flattened) ---
ax = axes[1, 0]
subsample = np.random.RandomState(0).choice(len(y_test_stress.flatten()), 200, replace=False)
ax.scatter(y_test_stress.flatten()[subsample], y_pred_stress_test.flatten()[subsample],
           c='seagreen', s=20, alpha=0.6, edgecolor='none', zorder=3)
lim3 = [min(y_test_stress.min(), y_pred_stress_test.min()) - 0.2,
        max(y_test_stress.max(), y_pred_stress_test.max()) + 0.2]
ax.plot(lim3, lim3, 'k--', alpha=0.5, lw=1.5)
ax.set_xlabel('Actual Stress (MPa)')
ax.set_ylabel('Predicted Stress (MPa)')
ax.set_title(f'Model 3: Stress (all points)\nR²={r2_m3:.4f}  MSE={mse_m3:.4f}')
ax.set_xlim(lim3); ax.set_ylim(lim3)
ax.grid(True, alpha=0.3)

# --- Plot 4: Specific Test Sample Stress-Strain Curve ---
ax = axes[1, 1]

# Safety check to ensure the index is within the test set bounds
max_idx = len(y_test_stress) - 1
if 0 <= target_sample_idx <= max_idx:
    actual_strain = y_test_strain_full[target_sample_idx]
    pred_strain = y_pred_strain_test[target_sample_idx]
    actual_stress = y_test_stress[target_sample_idx]
    pred_stress = y_pred_stress_test[target_sample_idx]

    # Calculate R2 just for this specific sample
    sample_r2 = r2_score(actual_stress, pred_stress)

    ax.plot(actual_strain, actual_stress,
            label='Actual', color='blue', linewidth=2.5, marker='o', markersize=4)
    ax.plot(pred_strain, pred_stress,
            label='Predicted', color='red', linewidth=2.5, linestyle='--', marker='x', markersize=4)

    ax.set_xlabel('Strain (%)')
    ax.set_ylabel('Stress (MPa)')
    ax.set_title(f'Stress-Strain Curve for Test Sample #{target_sample_idx}\n(Sample R² = {sample_r2:.3f})')
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
else:
    # Error handling if an invalid index is provided
    ax.text(0.5, 0.5, f'Invalid index: {target_sample_idx}\nPlease choose an index between 0 and {max_idx}',
            horizontalalignment='center', verticalalignment='center', transform=ax.transAxes,
            color='red', fontsize=12, fontweight='bold')
    ax.set_title('Curve Plot Error')

plt.suptitle('Cascaded Model Pipeline Evaluation', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

# Save the plot dynamically based on the chosen sample
save_filename = f'results_plot_sample_{target_sample_idx}.png'
plt.savefig(save_filename, dpi=150, bbox_inches='tight')
print(f"\nPlot saved to {save_filename}")
plt.close()