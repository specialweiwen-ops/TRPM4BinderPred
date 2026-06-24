import os
import pickle
import random
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
TRAIN_FILE = 'train_mddata.xlsx'
TEST_FILE = 'test_mddata.xlsx'
OUTPUT_DIR = 'results_extratrees_final'
os.makedirs(OUTPUT_DIR, exist_ok=True)
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, 'extratrees_final_model.pkl')
TEST_PRED_SAVE_PATH = os.path.join(OUTPUT_DIR, 'extratrees_test_predictions.xlsx')
OOF_PRED_SAVE_PATH = os.path.join(OUTPUT_DIR, 'extratrees_oof_predictions.xlsx')
FEATURE_IMPORTANCE_SAVE_PATH = os.path.join(OUTPUT_DIR, 'extratrees_feature_importance.csv')
THRESHOLD_REPORT_SAVE_PATH = os.path.join(OUTPUT_DIR, 'threshold_selection_from_oof.csv')
SUMMARY_REPORT_SAVE_PATH = os.path.join(OUTPUT_DIR, 'training_summary_report.xlsx')
N_SPLITS = 5
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_SET = set(AMINO_ACIDS)
AA_PROPERTIES = {'hydrophobicity_KD': {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}, 'charge': {'A': 0, 'C': 0, 'D': -1, 'E': -1, 'F': 0, 'G': 0, 'H': 0.5, 'I': 0, 'K': 1, 'L': 0, 'M': 0, 'N': 0, 'P': 0, 'Q': 0, 'R': 1, 'S': 0, 'T': 0, 'V': 0, 'W': 0, 'Y': 0}, 'size': {'A': 31.5, 'C': 55.4, 'D': 60.6, 'E': 72.3, 'F': 98.9, 'G': 0.0, 'H': 84.0, 'I': 102.0, 'K': 115.5, 'L': 102.0, 'M': 97.7, 'N': 75.7, 'P': 51.5, 'Q': 87.3, 'R': 109.1, 'S': 44.2, 'T': 51.3, 'V': 92.8, 'W': 124.5, 'Y': 117.5}}
AA_GROUPS = {'hydrophobic': set('ACFILMVWY'), 'polar': set('DEHKNQRST'), 'positive': set('HKR'), 'negative': set('DE'), 'aromatic': set('FWY'), 'aliphatic': set('ILV'), 'tiny': set('AGS'), 'small': set('AGSVTCDN')}

def clean_dataframe(df, name):
    df = df.copy()
    if 'sequence' not in df.columns:
        raise ValueError(f'{name} is missing the sequence column.')
    if 'label' not in df.columns:
        raise ValueError(f'{name} is missing the label column.')
    df['sequence'] = df['sequence'].astype(str).str.upper().str.strip()
    df['label'] = df['label'].astype(int)
    df = df[(df['sequence'].str.len() == 12) & df['sequence'].apply(lambda x: set(x).issubset(AA_SET))].copy()
    df = df.drop_duplicates(subset=['sequence']).reset_index(drop=True)
    return df

def check_train_test_overlap(df_train, df_test):
    train_seqs = set(df_train['sequence'])
    test_seqs = set(df_test['sequence'])
    overlap = train_seqs & test_seqs
    if len(overlap) > 0:
        overlap_df = pd.DataFrame({'overlap_sequence': list(overlap)})
        overlap_path = os.path.join(OUTPUT_DIR, 'train_test_overlap_sequences.xlsx')
        overlap_df.to_excel(overlap_path, index=False)
        raise ValueError(f'Training and test datasets contain duplicate sequences. Overlapping sequences were saved to {overlap_path}.')

def extract_features(sequence):
    seq = str(sequence).upper().strip()
    if len(seq) != 12:
        raise ValueError(f'Sequence length is not 12: {seq}')
    if not set(seq).issubset(AA_SET):
        raise ValueError(f'Invalid amino acid found in sequence: {seq}')
    features = {}
    length = len(seq)
    aa_counts = Counter(seq)
    for aa in AMINO_ACIDS:
        features[f'freq_{aa}'] = aa_counts.get(aa, 0) / length
    for group_name, group_aas in AA_GROUPS.items():
        count = sum((aa_counts.get(aa, 0) for aa in group_aas))
        features[f'{group_name}_ratio'] = count / length
    for prop_name, prop_dict in AA_PROPERTIES.items():
        values = np.array([prop_dict[aa] for aa in seq], dtype=float)
        features[f'{prop_name}_mean'] = np.mean(values)
        features[f'{prop_name}_std'] = np.std(values)
        features[f'{prop_name}_min'] = np.min(values)
        features[f'{prop_name}_max'] = np.max(values)
    for i, aa in enumerate(seq):
        pos = i + 1
        for target_aa in AMINO_ACIDS:
            features[f'pos_{pos}_{target_aa}'] = 1.0 if aa == target_aa else 0.0
    nterm = seq[:3]
    cterm = seq[-3:]
    for aa in AMINO_ACIDS:
        features[f'nterm3_{aa}'] = nterm.count(aa) / 3
        features[f'cterm3_{aa}'] = cterm.count(aa) / 3
    pos_count = sum((aa_counts.get(aa, 0) for aa in AA_GROUPS['positive']))
    neg_count = sum((aa_counts.get(aa, 0) for aa in AA_GROUPS['negative']))
    features['net_charge'] = pos_count - neg_count
    features['charge_imbalance'] = abs(pos_count - neg_count) / length
    unique_aas = len(set(seq))
    features['unique_ratio'] = unique_aas / length
    freqs = [aa_counts.get(aa, 0) / length for aa in AMINO_ACIDS if aa_counts.get(aa, 0) > 0]
    entropy = -sum((f * np.log2(f) for f in freqs if f > 0))
    features['shannon_entropy'] = entropy
    dipeptide_counts = Counter()
    for i in range(length - 1):
        dipeptide_counts[seq[i:i + 2]] += 1
    common_dipeptides = ['RK', 'KR', 'RR', 'KK', 'RE', 'ER', 'KE', 'EK', 'DE', 'ED', 'FW', 'WY', 'YF', 'IL', 'LI', 'IV', 'VI', 'LV', 'VL']
    for dp in common_dipeptides:
        features[f'dp_{dp}'] = dipeptide_counts.get(dp, 0) / (length - 1)
    hydro_values = np.array([AA_PROPERTIES['hydrophobicity_KD'][aa] for aa in seq], dtype=float)
    angles = np.linspace(0, 2 * np.pi, length, endpoint=False)
    hm_x = np.sum(hydro_values * np.cos(angles))
    hm_y = np.sum(hydro_values * np.sin(angles))
    features['hydrophobic_moment'] = np.sqrt(hm_x ** 2 + hm_y ** 2) / length
    return features

def build_feature_matrix(sequences, feature_columns=None):
    feature_list = [extract_features(seq) for seq in sequences]
    X = pd.DataFrame(feature_list)
    if feature_columns is None:
        feature_columns = sorted(X.columns)
    X = X.reindex(columns=feature_columns, fill_value=0)
    return (X, feature_columns)

def calculate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true).astype(int)
    y_prob = np.array(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred, zero_division=0)
    sp = tn / (tn + fp) if tn + fp > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    if len(np.unique(y_true)) == 2:
        auroc = roc_auc_score(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)
    else:
        auroc = np.nan
        auprc = np.nan
    return {'threshold': threshold, 'acc': acc, 'sn': sn, 'sp': sp, 'precision': precision, 'f1': f1, 'mcc': mcc, 'auroc': auroc, 'auprc': auprc, 'cm': cm, 'y_pred': y_pred}

def select_threshold_from_oof(y_true, y_prob):
    records = []
    for threshold in np.arange(0.1, 0.91, 0.001):
        metrics = calculate_metrics(y_true, y_prob, threshold)
        records.append({'threshold': threshold, 'acc': metrics['acc'], 'sn': metrics['sn'], 'sp': metrics['sp'], 'precision': metrics['precision'], 'f1': metrics['f1'], 'mcc': metrics['mcc'], 'auroc': metrics['auroc'], 'auprc': metrics['auprc']})
    report_df = pd.DataFrame(records)
    report_df = report_df.sort_values(by=['mcc', 'acc', 'f1'], ascending=[False, False, False]).reset_index(drop=True)
    best_threshold = float(report_df.loc[0, 'threshold'])
    return (best_threshold, report_df)

def create_extratrees_model():
    model = ExtraTreesClassifier(n_estimators=800, max_features='log2', min_samples_split=2, min_samples_leaf=1, random_state=SEED, n_jobs=-1, class_weight=None)
    return model

def run_internal_cv(X_train, y_train):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_records = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)
        model = create_extratrees_model()
        model.fit(X_tr_s, y_tr)
        prob_val = model.predict_proba(X_val_s)[:, 1]
        oof_prob[val_idx] = prob_val
        fold_metrics_05 = calculate_metrics(y_val, prob_val, threshold=0.5)
        fold_records.append({'fold': fold, 'n_train': len(train_idx), 'n_val': len(val_idx), 'acc_thr_0.5': fold_metrics_05['acc'], 'sn_thr_0.5': fold_metrics_05['sn'], 'sp_thr_0.5': fold_metrics_05['sp'], 'mcc_thr_0.5': fold_metrics_05['mcc'], 'f1_thr_0.5': fold_metrics_05['f1'], 'auroc': fold_metrics_05['auroc'], 'auprc': fold_metrics_05['auprc']})
    fold_report_df = pd.DataFrame(fold_records)
    best_threshold, threshold_report_df = select_threshold_from_oof(y_true=y_train, y_prob=oof_prob)
    oof_metrics = calculate_metrics(y_true=y_train, y_prob=oof_prob, threshold=best_threshold)
    fold_report_path = os.path.join(OUTPUT_DIR, 'internal_cv_fold_report.csv')
    fold_report_df.to_csv(fold_report_path, index=False)
    threshold_report_df.to_csv(THRESHOLD_REPORT_SAVE_PATH, index=False)
    return (oof_prob, best_threshold, fold_report_df, threshold_report_df, oof_metrics)

def main():
    df_train = pd.read_excel(TRAIN_FILE)
    df_test = pd.read_excel(TEST_FILE)
    df_train = clean_dataframe(df_train, 'Training dataset')
    df_test = clean_dataframe(df_test, 'Independent test dataset')
    check_train_test_overlap(df_train, df_test)
    y_train = df_train['label'].values.astype(int)
    y_test = df_test['label'].values.astype(int)
    X_train, feature_columns = build_feature_matrix(df_train['sequence'].values, feature_columns=None)
    X_test, _ = build_feature_matrix(df_test['sequence'].values, feature_columns=feature_columns)
    oof_prob, best_threshold, fold_report_df, threshold_report_df, oof_metrics = run_internal_cv(X_train=X_train, y_train=y_train)
    oof_df = df_train.copy()
    oof_df['oof_prob'] = oof_prob
    oof_df['oof_pred_label'] = (oof_prob >= best_threshold).astype(int)
    oof_df.to_excel(OOF_PRED_SAVE_PATH, index=False)
    final_scaler = StandardScaler()
    X_train_s = final_scaler.fit_transform(X_train)
    X_test_s = final_scaler.transform(X_test)
    final_model = create_extratrees_model()
    final_model.fit(X_train_s, y_train)
    test_prob = final_model.predict_proba(X_test_s)[:, 1]
    test_metrics = calculate_metrics(y_true=y_test, y_prob=test_prob, threshold=best_threshold)
    test_pred_df = df_test.copy()
    test_pred_df['pred_prob'] = test_prob
    test_pred_df['pred_label'] = test_metrics['y_pred']
    test_pred_df.to_excel(TEST_PRED_SAVE_PATH, index=False)
    feature_importance_df = pd.DataFrame({'feature': feature_columns, 'importance': final_model.feature_importances_}).sort_values('importance', ascending=False)
    feature_importance_df.to_csv(FEATURE_IMPORTANCE_SAVE_PATH, index=False)
    model_package = {'model': final_model, 'scaler': final_scaler, 'feature_columns': feature_columns, 'threshold': best_threshold, 'seed': SEED, 'train_file': TRAIN_FILE, 'test_file': TEST_FILE, 'n_splits': N_SPLITS, 'oof_metrics': {'acc': oof_metrics['acc'], 'sn': oof_metrics['sn'], 'sp': oof_metrics['sp'], 'precision': oof_metrics['precision'], 'f1': oof_metrics['f1'], 'mcc': oof_metrics['mcc'], 'auroc': oof_metrics['auroc'], 'auprc': oof_metrics['auprc'], 'confusion_matrix': oof_metrics['cm'].tolist()}, 'test_metrics': {'acc': test_metrics['acc'], 'sn': test_metrics['sn'], 'sp': test_metrics['sp'], 'precision': test_metrics['precision'], 'f1': test_metrics['f1'], 'mcc': test_metrics['mcc'], 'auroc': test_metrics['auroc'], 'auprc': test_metrics['auprc'], 'confusion_matrix': test_metrics['cm'].tolist()}}
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(model_package, f)
    summary_rows = [{'stage': 'OOF internal CV', 'threshold': best_threshold, 'acc': oof_metrics['acc'], 'sn': oof_metrics['sn'], 'sp': oof_metrics['sp'], 'precision': oof_metrics['precision'], 'f1': oof_metrics['f1'], 'mcc': oof_metrics['mcc'], 'auroc': oof_metrics['auroc'], 'auprc': oof_metrics['auprc'], 'tn': oof_metrics['cm'][0, 0], 'fp': oof_metrics['cm'][0, 1], 'fn': oof_metrics['cm'][1, 0], 'tp': oof_metrics['cm'][1, 1]}, {'stage': 'Independent test', 'threshold': best_threshold, 'acc': test_metrics['acc'], 'sn': test_metrics['sn'], 'sp': test_metrics['sp'], 'precision': test_metrics['precision'], 'f1': test_metrics['f1'], 'mcc': test_metrics['mcc'], 'auroc': test_metrics['auroc'], 'auprc': test_metrics['auprc'], 'tn': test_metrics['cm'][0, 0], 'fp': test_metrics['cm'][0, 1], 'fn': test_metrics['cm'][1, 0], 'tp': test_metrics['cm'][1, 1]}]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_excel(SUMMARY_REPORT_SAVE_PATH, index=False)
    print(f'Threshold: {best_threshold:.3f}')
    print(f"ACC: {test_metrics['acc']:.4f}")
    print(f"SN: {test_metrics['sn']:.4f}")
    print(f"SP: {test_metrics['sp']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"F1: {test_metrics['f1']:.4f}")
    print(f"MCC: {test_metrics['mcc']:.4f}")
    print(f"AUROC: {test_metrics['auroc']:.4f}")
    print(f"AUPRC: {test_metrics['auprc']:.4f}")

def predict(sequence_or_sequences, model_path=MODEL_SAVE_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    with open(model_path, 'rb') as f:
        saved = pickle.load(f)
    model = saved['model']
    scaler = saved['scaler']
    feature_columns = saved['feature_columns']
    threshold = saved['threshold']
    if isinstance(sequence_or_sequences, str):
        sequences = [sequence_or_sequences]
    else:
        sequences = list(sequence_or_sequences)
    sequences = [str(seq).upper().strip() for seq in sequences]
    X, _ = build_feature_matrix(sequences, feature_columns=feature_columns)
    X_s = scaler.transform(X)
    probs = model.predict_proba(X_s)[:, 1]
    preds = (probs >= threshold).astype(int)
    return (probs, preds)
if __name__ == '__main__':
    main()
