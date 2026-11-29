# House Prices: Advanced Regression Techniques

A reproducible regression project for Kaggle's House Prices competition. The project explores the dataset, engineers interpretable features, compares models with five-fold cross-validation, inspects out-of-fold errors, and creates a local Kaggle submission file.


## Project layout

- `data/raw/`: original competition files, left unchanged
- `data/processed/`: processed exports
- `notebooks/01_EDA.ipynb`: exploration and data-quality analysis
- `notebooks/02_Models.ipynb`: reproducible model comparison, numeric-only Ridge tuning, out-of-fold diagnostics, and submission generation
- `house_prices_pipeline.py`: shared feature engineering and model pipeline definitions
- `reproduce_model_cv.py`: standalone full-feature five-fold model comparison
- `results/`: CV scores, summary JSON, figures, and OOF error diagnostics
- `submissions/`: generated prediction file
- `House_Prices_Project_Presentation.pptx`: slides with detailed presenter notes
- `House_Prices_Presentation_Speaker_Notes.docx`: presentation script and Q&A preparation


## Setup

Recommended: create and activate a virtual environment, then install dependencies:


```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```


## Reproduce the model comparison

Run from the project root:


```bash
python reproduce_model_cv.py
```

This calculates five-fold CV RMSE for Dummy Median, Ridge, Random Forest, Extra Trees, and Gradient Boosting using the full numeric and categorical feature pipeline. It writes `results/model_comparison.csv`, `results/model_comparison_full_pipeline.csv`, and comparison figures. The split is shuffled with seed 42. RMSE is measured on `log1p(SalePrice)`; lower is better. The run is deterministic for the fixed configuration, subject to library/version and platform differences.


## Run the notebooks

Start Jupyter from the project root:


```bash
jupyter notebook
```

Open the notebooks and run them top-to-bottom. The modeling notebook calls the standalone comparison script, runs a separate numeric-only Ridge tuning experiment, calculates full-feature out-of-fold diagnostics, and regenerates the submission CSV.


## Current validation results

Extra Trees produced the lowest mean five-fold CV RMSE among the tested full-feature models (0.139685). Random Forest was close (0.141804). These are validation estimates, not a Kaggle leaderboard score. The CSV has not been uploaded to Kaggle; no public score is claimed.


## Submission

`submissions/submission_extra_trees.csv` contains `Id` and `SalePrice` for all 1,459 test records. Upload it manually to Kaggle if required and record the actual leaderboard score. Never substitute a local CV score for the Kaggle score.


## Academic disclosure

AI tools assisted with coding, debugging, analysis, documentation, and presentation drafting. The project owner should verify every result, understand the implementation, and comply with the course's disclosure requirements.
