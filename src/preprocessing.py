# Data for preprocessing

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

COLUMN_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
    'logged_in', 'num_compromised', 'root_shell', 'su_attempted',
    'num_root', 'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
    'label', 'difficulty'
]


def add_binary_label(df):
    """Add binary labels to define normal versus attacks 0 = Normal 1 = Attack"""
    df = df.copy()
    df['binary_label'] = (df['label'] != 'normal').astype(int)
    return df


def load_and_preprocess(
    train_path='data/raw/KDDTrain+.txt',
    test_path='data/raw/KDDTest+.txt',
    test_size=0.2,
    random_state=42
):
    """Load files, preprocess, and return train/val/test splits"""

    # Load raw data
    train_df = pd.read_csv(train_path, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, names=COLUMN_NAMES)

    # binary labels add
    train_df = add_binary_label(train_df)
    test_df = add_binary_label(test_df)

    # Combine
    n_train = len(train_df)
    combined = pd.concat([train_df, test_df], ignore_index=True)

    categorical_cols = ['protocol_type', 'service', 'flag']
    drop_cols = ['label', 'difficulty', 'binary_label']
    numeric_cols = [c for c in combined.columns if c not in categorical_cols + drop_cols]

    # One-hot encode
    combined_encoded = pd.get_dummies(combined, columns=categorical_cols)

    # Aims to standardize numberical features
    scaler = StandardScaler()
    combined_encoded[numeric_cols] = scaler.fit_transform(combined_encoded[numeric_cols])

    # SSplit into two after preprocessing
    train_encoded = combined_encoded.iloc[:n_train].copy()
    test_encoded = combined_encoded.iloc[n_train:].copy()

    X_train_full = train_encoded.drop(columns=drop_cols).values.astype('float32')
    y_train_full = train_encoded['binary_label'].values.astype('float32')

    X_test = test_encoded.drop(columns=drop_cols).values.astype('float32')
    y_test = test_encoded['binary_label'].values.astype('float32')

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=test_size,
        random_state=random_state,
        stratify=y_train_full
    )

    return X_train, X_val, X_test, y_train, y_val, y_test