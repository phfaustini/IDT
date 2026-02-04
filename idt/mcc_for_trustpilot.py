"""
python mcc_for_trustpilot.py

It just loads the predictions for utility, which are imbalanced, and runs mcc.
"""
from glob import glob

import pandas as pd
from sklearn.metrics import matthews_corrcoef


if __name__ == "__main__":
    PROJECT_FOLDER = '/scratch/yp42/PrivacyAttack/privacy_attack'
    original_preds = glob(f'{PROJECT_FOLDER}/experiments/trustpilot*/*/target/df_original_predictions.csv')

    for df_path in original_preds:
        df = pd.read_csv(df_path)
        print(df_path.replace(PROJECT_FOLDER, ''))
        mcc = matthews_corrcoef(df['y_true_utility'], df['y_pred_utility'])
        print(mcc)
        print()
