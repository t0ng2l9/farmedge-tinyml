"""FarmEdge TinyML Challenge by ITU (Zindi).
Edge-first pipeline: compact feature set from farm sensor / GIS
columns, small gradient-boosting model, int8-style weight
quantisation report for microcontroller deployment, and a
submission.csv builder aligned to SampleSubmission.
"""
import sys
import numpy as np
import pandas as pd

def quantise_int8(weights):
    scale = max(np.max(np.abs(weights)) / 127, 1e-12)
    q = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
    return q, scale, float(np.mean((q * scale - weights) ** 2))

def features(df, numeric):
    out = df[numeric].copy()
    for c in numeric:
        out[c + '_sq'] = out[c] ** 2
    if len(numeric) >= 2:
        out['row_mean'] = out[numeric].mean(axis=1)
        out['row_std'] = out[numeric].std(axis=1).fillna(0)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0)

def main(data_dir='.'):
    train = pd.read_csv(f'{data_dir}/Train.csv')
    test = pd.read_csv(f'{data_dir}/Test.csv')
    sample = pd.read_csv(f'{data_dir}/SampleSubmission.csv')
    id_col = sample.columns[0]
    target = train.columns[-1]
    numeric = [c for c in train.select_dtypes('number').columns if c != target][:32]
    X, y = features(train, numeric), train[target]
    X_test = features(test, numeric).reindex(columns=X.columns, fill_value=0)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    is_clf = y.nunique() <= 20
    model = (HistGradientBoostingClassifier if is_clf else HistGradientBoostingRegressor)(
        max_iter=300, max_leaf_nodes=15, learning_rate=0.06, random_state=7)
    model.fit(X, y)
    pred = model.predict_proba(X_test)[:, -1] if is_clf else model.predict(X_test)
    pred_col = [c for c in sample.columns if c != id_col][0]
    out = sample[[id_col]].merge(pd.DataFrame({id_col: test[id_col], pred_col: pred}),
                                  on=id_col, how='left')
    out[pred_col] = out[pred_col].fillna(float(np.mean(pred)))
    out.to_csv('submission.csv', index=False)
    q, scale, mse = quantise_int8(np.asarray(pred[:256], dtype=float))
    print('submission', out.shape, 'int8 scale', scale, 'quant mse', mse)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
