"""Veri doğrulama, özellik oluşturma ve zamana göre anomali tespiti."""
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
import io
import zipfile
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

REQUIRED = ['timestamp', 'machine', 'production_count', 'scrap_count', 'downtime_minutes', 'shift_minutes']
FEATURES = ['production_count', 'scrap_rate', 'downtime_rate', 'production_per_running_minute']


def read_production_csv(raw: bytes, sep: str = ',', decimal: str = '.') -> pd.DataFrame:
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError('CSV en fazla 10 MB olabilir.')
    return pd.read_csv(io.BytesIO(raw), sep=sep, decimal=decimal, encoding='utf-8-sig',
                       converters={'machine': str})


def _reject_records(invalid: pd.Series, message: str) -> None:
    positions = np.flatnonzero(invalid.to_numpy(dtype=bool))
    if positions.size:
        sample = ', '.join(str(position + 1) for position in positions[:5])
        raise ValueError(f'{message} Veri kayıt numaraları: {sample} (toplam {positions.size}).')


def validate_data(frame: pd.DataFrame) -> pd.DataFrame:
    return _validate_records(frame, min_records=60)


def _validate_records(frame: pd.DataFrame, min_records: int) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError('Eksik kolonlar: ' + ', '.join(missing))
    if len(frame) < min_records:
        raise ValueError(f'En az {min_records} kayıt gerekli.')
    if len(frame) > 100_000:
        raise ValueError('İlk sürüm en fazla 100.000 kayıt destekler.')
    df = frame.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', errors='coerce', utc=True)
    _reject_records(df['timestamp'].isna(), 'Geçersiz veya eksik tarih var; ISO 8601 tarih kullanın.')
    machine_names = df['machine'].astype('string').str.strip()
    _reject_records(machine_names.fillna('').eq(''), 'Makine adı boş olamaz.')
    df['machine'] = machine_names.astype(str)
    for col in REQUIRED[2:]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        _reject_records(~np.isfinite(df[col]) | df[col].isna() | (df[col] < 0),
                        f'{col}: sonlu ve sıfır veya pozitif sayılar gerekli.')
    for col in ['production_count', 'scrap_count']:
        _reject_records(df[col] % 1 != 0, f'{col}: adetler tam sayı olmalı.')
    _reject_records(df['shift_minutes'] <= 0, 'Vardiya süresi sıfırdan büyük olmalı.')
    _reject_records(df['scrap_count'] > df['production_count'], 'Hatalı ürün adedi üretim adedini aşamaz.')
    _reject_records(df['downtime_minutes'] > df['shift_minutes'], 'Duruş süresi vardiya süresini aşamaz.')
    _reject_records(df['downtime_minutes'].eq(df['shift_minutes']) & df['production_count'].gt(0),
                    'Vardiyanın tamamı duruşken üretim adedi sıfır olmalı.')
    _reject_records(df.duplicated(['timestamp', 'machine'], keep=False),
                    'Aynı tarih ve makine için yinelenen kayıt var.')
    if 'is_anomaly' in df:
        df['is_anomaly'] = pd.to_numeric(df['is_anomaly'], errors='coerce')
        _reject_records(~df['is_anomaly'].isin([0, 1]),
                        'is_anomaly yalnızca 0 veya 1 olmalı; etiketsiz veri için kolonu kaldırın.')
    return df.sort_values(['timestamp', 'machine']).reset_index(drop=True)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x['production_count'] = df['production_count']
    # Sıfır üretimde hata adedi doğrulama gereği sıfırdır.
    x['scrap_rate'] = df['scrap_count'] / df['production_count'].clip(lower=1)
    x['downtime_rate'] = df['downtime_minutes'] / df['shift_minutes']
    running = df['shift_minutes'] - df['downtime_minutes']
    x['production_per_running_minute'] = df['production_count'] / running.mask(running == 0, 1)
    return x[FEATURES]


def machine_metrics(test: pd.DataFrame) -> dict:
    by_machine = {}
    for machine, group in test.groupby('machine', sort=True):
        precision, recall, f1, _ = precision_recall_fscore_support(
            group['is_anomaly'], group['predicted_anomaly'], average='binary', zero_division=0)
        by_machine[str(machine)] = {
            'records': len(group), 'positive_labels': int(group['is_anomaly'].sum()),
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
        }
    return by_machine


@dataclass
class Analysis:
    train: pd.DataFrame
    test: pd.DataFrame
    train_features: pd.DataFrame
    model: IsolationForest
    machine_models: dict[str, IsolationForest]
    model_scope: str
    fallback_machines: list[str]
    metrics: dict | None
    unseen_machines: list[str]


def analyze(frame: pd.DataFrame, contamination: float = 0.08, train_ratio: float = 0.7,
            model_scope: str = 'shared') -> Analysis:
    if not 0 < contamination <= 0.5:
        raise ValueError('contamination 0 ile 0.5 arasında olmalı (0 hariç).')
    if not 0.5 <= train_ratio <= 0.85:
        raise ValueError('Eğitim oranı 0.5–0.85 arasında olmalı.')
    if model_scope not in {'shared', 'per_machine'}:
        raise ValueError('model_scope shared veya per_machine olmalı.')
    df = validate_data(frame)
    times = df['timestamp'].drop_duplicates().sort_values()
    if len(times) < 10:
        raise ValueError('En az 10 farklı zaman noktası gerekli.')
    cutoff = times.iloc[min(len(times) - 1, max(1, int(len(times) * train_ratio)))]
    train = df[df['timestamp'] < cutoff].copy()
    test = df[df['timestamp'] >= cutoff].copy()
    if len(train) < 30 or len(test) < 10:
        raise ValueError('Zaman ayrımı sonrası en az 30 eğitim, 10 test kaydı gerekli.')
    train_x = feature_frame(train)
    # Tarih, makine adı ve is_anomaly etiketi model özelliklerine dahil edilmez.
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
    model.fit(train_x)
    machine_models = {}
    if model_scope == 'per_machine':
        for machine, group in train.groupby('machine', sort=True):
            if len(group) >= 30:
                machine_models[str(machine)] = IsolationForest(
                    n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
                machine_models[str(machine)].fit(feature_frame(group))
    fallback_machines = sorted(set(test['machine']) - set(machine_models)) if model_scope == 'per_machine' else []
    test = _score_records(test, model, machine_models)
    metrics = None
    if 'is_anomaly' in test:
        y, p = test['is_anomaly'], test['predicted_anomaly']
        precision, recall, f1, _ = precision_recall_fscore_support(y, p, average='binary', zero_division=0)
        metrics = {'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
                   'confusion_matrix': confusion_matrix(y, p, labels=[0, 1]).tolist(),
                   'positive_labels': int(y.sum()), 'negative_labels': int((y == 0).sum()),
                   'by_machine': machine_metrics(test)}
    unseen = sorted(set(test['machine']) - set(train['machine']))
    return Analysis(train, test, train_x, model, machine_models, model_scope,
                    fallback_machines, metrics, unseen)


def score_new_records(result: Analysis, frame: pd.DataFrame) -> pd.DataFrame:
    """Score records after the training period with the fitted models."""
    records = _validate_records(frame, min_records=1)
    if records['timestamp'].le(result.train['timestamp'].max()).any():
        raise ValueError('Puanlanacak tüm kayıtlar son eğitim zamanından sonra olmalı.')
    return _score_records(records, result.model, result.machine_models)


def _score_records(records: pd.DataFrame, model: IsolationForest,
                   machine_models: dict[str, IsolationForest]) -> pd.DataFrame:
    features = feature_frame(records)
    uses_machine_model = records['machine'].isin(machine_models)
    records['scoring_model_scope'] = np.where(uses_machine_model, 'per_machine', 'shared')
    records['anomaly_score'] = np.nan
    shared_features = features.loc[~uses_machine_model]
    if not shared_features.empty:
        records.loc[shared_features.index, 'anomaly_score'] = -model.decision_function(shared_features)
    for machine, group in records.loc[uses_machine_model].groupby('machine', sort=True):
        records.loc[group.index, 'anomaly_score'] = -machine_models[machine].decision_function(
            features.loc[group.index])
    records['predicted_anomaly'] = records['anomaly_score'].gt(0).astype(int)
    records[FEATURES[1:]] = features[FEATURES[1:]]
    return records


def record_context(result: Analysis, index: int) -> dict:
    row = result.test.loc[index]
    uses_machine_model = row['machine'] in result.machine_models
    baseline = result.train_features
    if uses_machine_model:
        baseline = baseline.loc[result.train['machine'].eq(row['machine'])]
    values = feature_frame(result.test.loc[[index]]).iloc[0]
    features = {}
    for key in FEATURES:
        value = float(values[key])
        lower = float(baseline[key].quantile(.1))
        upper = float(baseline[key].quantile(.9))
        features[key] = {
            'value': value,
            'training_median': float(baseline[key].median()),
            'training_p10': lower,
            'training_p90': upper,
            'range_status': 'below' if value < lower else 'above' if value > upper else 'within',
        }
    return {
        'machine': str(row['machine']), 'timestamp': row['timestamp'].isoformat(),
        'predicted_anomaly': bool(row['predicted_anomaly']),
        'anomaly_score': float(row['anomaly_score']),
        'scoring_model_scope': 'per_machine' if uses_machine_model else 'shared',
        'baseline_scope': 'same_machine' if uses_machine_model else 'all_training_machines',
        'baseline_record_count': len(baseline),
        'features': features,
    }


def export_csv(df: pd.DataFrame) -> bytes:
    """Elektronik tablo formülü olarak yorumlanabilecek metinleri etkisizleştir."""
    out = df.copy()
    for col in out.select_dtypes(include=['object', 'string']).columns:
        out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@', '\t', '\r', '\n')) else v)
    return out.to_csv(index=False).encode('utf-8-sig')


def export_report(result: Analysis, metadata: dict | None = None) -> bytes:
    """Package test results, evaluation metrics, and run settings for sharing."""
    report = io.BytesIO()
    with zipfile.ZipFile(report, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('test_results.csv', export_csv(result.test))
        archive.writestr('metrics.json', json.dumps(result.metrics, ensure_ascii=False, indent=2))
        archive.writestr('run_metadata.json', json.dumps(metadata or {}, ensure_ascii=False, indent=2))
    return report.getvalue()
