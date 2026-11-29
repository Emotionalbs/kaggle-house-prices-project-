"""Reproduce the full-feature model comparison and save CV scores and plot.
Run from the project root: python reproduce_model_cv.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from house_prices_pipeline import comparison_models, make_numeric_pipeline



ROOT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / 'data/raw/train.csv')
X = train.drop(columns='SalePrice')
y = np.log1p(train['SalePrice'])
cv = KFold(n_splits=5, shuffle=True, random_state=42)
rows = []
# Limiting nested BLAS/OpenMP threads prevents oversubscription and improves reliability.
with threadpool_limits(limits=1):
    for name, model in comparison_models(X).items():
        scores = -cross_val_score(model, X, y, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=1)
        rows.append({
            'Model': name,
            'CV_RMSE_mean': float(scores.mean()),
            'CV_RMSE_std': float(scores.std()),
            'Fold_RMSEs': ','.join(f'{score:.5f}' for score in scores),
        })
        print(f'{name}: mean={scores.mean():.6f}, std={scores.std():.6f}, folds={scores}', flush=True)
comparison = pd.DataFrame(rows).sort_values('CV_RMSE_mean')
comparison.to_csv(ROOT / 'results/model_comparison_full_pipeline.csv', index=False)
# Keep the main compact comparison artifact in sync with the complete experiment.
comparison.to_csv(ROOT / 'results/model_comparison.csv', index=False)
fig, ax = plt.subplots(figsize=(9, 5.5))
comparison.sort_values('CV_RMSE_mean', ascending=True).plot.barh(x='Model', y='CV_RMSE_mean', ax=ax, legend=False)
ax.set_xlabel('RMSE on log SalePrice (5-fold CV)')
ax.set_title('Full-feature model comparison')
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(ROOT / 'results/figures/model_comparison.png', dpi=160)
fig.savefig(ROOT / 'results/figures/model_comparison_full_pipeline.png', dpi=160)
plt.close(fig)
print('\nSorted comparison:\n', comparison.to_string(index=False))
