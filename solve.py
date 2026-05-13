import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

train = pd.read_csv("train.csv")
test  = pd.read_csv("test_x.csv")

TARGET = "bilissel_performans_skoru"
ID     = "id"

X = train.drop(columns=[ID, TARGET])
y = train[TARGET]
X_test = test.drop(columns=[ID])

cat_cols = X.select_dtypes(include="object").columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    combined = pd.concat([X[col], X_test[col]], axis=0).astype(str)
    le.fit(combined)
    X[col]      = le.transform(X[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

X      = X.fillna(X.median())
X_test = X_test.fillna(X_test.median())

N_SPLITS = 5
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_xgb  = np.zeros(len(X))
oof_lgb  = np.zeros(len(X))
pred_xgb = np.zeros(len(X_test))
pred_lgb = np.zeros(len(X_test))

xgb_params = dict(
    n_estimators=1000, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    tree_method="hist", device="cuda",
    early_stopping_rounds=50, eval_metric="rmse"
)

lgb_params = dict(
    n_estimators=1000, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    device="gpu", verbose=-1
)

print(f"Eğitim başlıyor — {N_SPLITS} fold")

for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    try:
        model_xgb = xgb.XGBRegressor(**xgb_params)
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    except Exception:
        xgb_params["device"] = "cpu"
        model_xgb = xgb.XGBRegressor(**xgb_params)
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    oof_xgb[val_idx]  = model_xgb.predict(X_val)
    pred_xgb         += model_xgb.predict(X_test) / N_SPLITS

    try:
        model_lgb = lgb.LGBMRegressor(**lgb_params)
        model_lgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    except Exception:
        lgb_params["device"] = "cpu"
        model_lgb = lgb.LGBMRegressor(**lgb_params)
        model_lgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])

    oof_lgb[val_idx]  = model_lgb.predict(X_val)
    pred_lgb         += model_lgb.predict(X_test) / N_SPLITS

    rmse_xgb = np.sqrt(np.mean((oof_xgb[val_idx] - y_val) ** 2))
    rmse_lgb = np.sqrt(np.mean((oof_lgb[val_idx] - y_val) ** 2))
    print(f"  Fold {fold+1} | XGB RMSE: {rmse_xgb:.4f} | LGB RMSE: {rmse_lgb:.4f}")

oof_blend = (oof_xgb + oof_lgb) / 2
print(f"\nGenel OOF RMSE (blend): {np.sqrt(np.mean((oof_blend - y)**2)):.4f}")

final_pred = (pred_xgb + pred_lgb) / 2
sub = pd.DataFrame({"id": test[ID], TARGET: final_pred})
sub.to_csv("submission.csv", index=False)
print(f"\nsubmission.csv kaydedildi ({len(sub)} satır)")
