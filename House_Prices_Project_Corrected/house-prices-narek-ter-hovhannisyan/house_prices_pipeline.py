"""Reusable preprocessing, feature engineering, and model definitions for House Prices."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor



class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create interpretable house-level features without learning from target values."""
    def fit(self, X, y=None):
        return self


    def transform(self, X):
        X = X.copy()
        X['TotalSF'] = X[['TotalBsmtSF', '1stFlrSF', '2ndFlrSF']].fillna(0).sum(axis=1)
        X['TotalBathrooms'] = (
            X['FullBath'].fillna(0) + 0.5 * X['HalfBath'].fillna(0)
            + X['BsmtFullBath'].fillna(0) + 0.5 * X['BsmtHalfBath'].fillna(0)
        )
        X['TotalPorchSF'] = X[['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'WoodDeckSF']].fillna(0).sum(axis=1)
        X['HouseAge'] = X['YrSold'] - X['YearBuilt']
        X['RemodAge'] = X['YrSold'] - X['YearRemodAdd']
        X['TotalRooms'] = X['TotRmsAbvGrd'].fillna(0) + X['FullBath'].fillna(0) + X['HalfBath'].fillna(0)
        X['HasGarage'] = (X['GarageArea'].fillna(0) > 0).astype(int)
        X['HasBasement'] = (X['TotalBsmtSF'].fillna(0) > 0).astype(int)
        return X.drop(columns='Id', errors='ignore')


def make_full_feature_pipeline(X_train, estimator, scale_numeric=True):
    """Build a full categorical/numeric preprocessing pipeline from train schema."""
    engineered = FeatureEngineer().transform(X_train)
    numeric = engineered.select_dtypes(include=np.number).columns.tolist()
    categorical = engineered.select_dtypes(exclude=np.number).columns.tolist()
    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        numeric_steps.append(('scaler', StandardScaler()))
    prep = ColumnTransformer([
        ('num', Pipeline(numeric_steps), numeric),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), categorical),
    ])
    return Pipeline([('features', FeatureEngineer()), ('preprocessor', prep), ('model', estimator)])


def make_numeric_pipeline(X_train, estimator):
    """Numeric-only diagnostic/tuning pipeline. Intended as a separate experiment."""
    engineered = FeatureEngineer().transform(X_train)
    numeric = engineered.select_dtypes(include=np.number).columns.tolist()
    prep = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    return Pipeline([('features', FeatureEngineer()), ('preprocessor', ColumnTransformer([('num', prep, numeric)])), ('model', estimator)])



def comparison_models(X_train):
    """Return the consistent model set used for the full-feature comparison."""
    return {
        'Dummy median': make_full_feature_pipeline(X_train, DummyRegressor(strategy='median')),
        'Ridge': make_full_feature_pipeline(X_train, Ridge(alpha=10, solver='lsqr')),
        'Random Forest': make_full_feature_pipeline(X_train, RandomForestRegressor(n_estimators=60, min_samples_leaf=2, max_features=0.8, n_jobs=2, random_state=42)),
        'Extra Trees': make_full_feature_pipeline(X_train, ExtraTreesRegressor(n_estimators=60, min_samples_leaf=2, max_features=0.8, n_jobs=2, random_state=42)),
        'Gradient Boosting': make_full_feature_pipeline(X_train, GradientBoostingRegressor(n_estimators=100, learning_rate=0.04, max_depth=2, loss='huber', random_state=42)),
    }
