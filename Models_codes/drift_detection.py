from scipy.stats import ks_2samp
import numpy as np

def detect_drift(train_df, new_df):

    drift_results = {}

    for col in train_df.columns:

        if col not in new_df.columns:
            continue

        if train_df[col].dtype != 'object':

            # KS Test
            stat, p_value = ks_2samp(train_df[col], new_df[col])

            # 🔥 Mean shift check
            mean_diff = abs(train_df[col].mean() - new_df[col].mean())

            # Normalize
            if train_df[col].mean() != 0:
                mean_diff = mean_diff / abs(train_df[col].mean())

            # 🔥 Combine logic
            if mean_diff > 0.2:   # 20% shift
                p_value = min(p_value, 0.01)  # force HIGH drift

            drift_results[col] = p_value

    return drift_results