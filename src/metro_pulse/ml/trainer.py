"""Real-data LightGBM + Temporal MLP ensemble training and evaluation."""

from pathlib import Path
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metro_pulse.core.config import settings
from metro_pulse.ml.loader import MetroDataLoader

MODEL_VERSION = "2.0"

LGBM_FEATURE_COLS = [
    "station_cat",
    "line_code",
    "time_idx",
    "is_weekend",
    "dow",
    "month",
    "prof_pax",
    "wkend_ratio",
    "alighting_ratio",
    "lag_1h",
    "lag_2h",
    "time_sin",
    "time_cos",
]

CATEGORICAL_COLS = ["station_cat", "line_code"]

MLP_FEATURE_COLS = [
    "line_code",
    "time_idx",
    "is_weekend",
    "dow",
    "month",
    "log_prof",
    "wkend_ratio",
    "alighting_ratio",
    "log_lag1",
    "log_lag2",
    "time_sin",
    "time_cos",
]

TARGET_COL = "pax"


def add_mlp_transforms(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_prof"] = np.log1p(np.maximum(0.0, out["prof_pax"].values))
    out["log_lag1"] = np.log1p(np.maximum(0.0, out["lag_1h"].values))
    out["log_lag2"] = np.log1p(np.maximum(0.0, out["lag_2h"].values))
    return out


class MetroDemandTrainer:
    def __init__(self, artifact_path: Path = settings.model_artifact_path):
        self.artifact_path = artifact_path
        self.lgbm_model: LGBMRegressor | None = None
        self.mlp_model: Pipeline | None = None
        self.ensemble_weights: Tuple[float, float] = (0.80, 0.20)
        self.feature_importance_pct: Dict[str, float] = {}
        self.metrics: Dict[str, float] = {}
        self.station_vocab: Dict[str, int] = {}

    def _evaluate_autoregressive_rollout(
        self,
        test_df: pd.DataFrame,
        w_lgb: float,
        w_mlp: float,
    ) -> Dict[str, float]:
        """실제 추론과 동일하게 t=0..19 시간대를 순차 롤아웃(자기회귀 lag 적용)하여 일반화 성능 평가."""
        assert self.lgbm_model is not None and self.mlp_model is not None

        df_eval = test_df.sort_values(["line", "station", "dt", "time_idx"]).copy()
        n_rows = len(df_eval)
        preds_ens = np.zeros(n_rows, dtype=float)

        # 시간대(0..19) 단위로 벡터화 배치 롤아웃
        time_indices = df_eval["time_idx"].values
        prev1 = np.zeros(n_rows, dtype=float)
        prev2 = np.zeros(n_rows, dtype=float)

        # 그룹 경계 (동일 날짜·역 시퀀스 유지: 각 날짜*역은 20개 연속 행)
        # 정렬되어 있고 20개 슬롯이 모두 존재하므로 t_idx별 마스크로 순차 업데이트
        for t_idx in range(20):
            mask = time_indices == t_idx
            if not np.any(mask):
                continue
            sub = df_eval.loc[mask].copy()
            if t_idx >= 1:
                sub["lag_1h"] = prev1[mask]
            else:
                sub["lag_1h"] = 0.0
            if t_idx >= 2:
                sub["lag_2h"] = prev2[mask]
            else:
                sub["lag_2h"] = 0.0

            sub_mlp = add_mlp_transforms(sub)
            p_lgb = np.maximum(0.0, self.lgbm_model.predict(sub[LGBM_FEATURE_COLS]))
            p_mlp = np.maximum(0.0, np.expm1(self.mlp_model.predict(sub_mlp[MLP_FEATURE_COLS])))
            p_step = w_lgb * p_lgb + w_mlp * p_mlp
            preds_ens[mask] = p_step

            # 다음 시간대로 예측값 전달 (인덱스 시프트)
            idx_positions = np.where(mask)[0]
            if t_idx + 1 < 20:
                next_pos = idx_positions + 1
                valid_next = next_pos[next_pos < n_rows]
                prev1[valid_next] = p_step[: len(valid_next)]
            if t_idx + 2 < 20:
                next2_pos = idx_positions + 2
                valid_next2 = next2_pos[next2_pos < n_rows]
                prev2[valid_next2] = p_step[: len(valid_next2)]

        nz_mask = df_eval[TARGET_COL].values > 0
        y_true = df_eval[TARGET_COL].values[nz_mask]
        y_pred = preds_ens[nz_mask]
        wk_flag = df_eval["is_weekend"].values[nz_mask]

        wkday_m = wk_flag == 0
        wkend_m = wk_flag == 1

        return {
            "rollout_r2": round(float(r2_score(y_true, y_pred)), 4),
            "rollout_mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
            "rollout_mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
            "rollout_weekday_r2": round(float(r2_score(y_true[wkday_m], y_pred[wkday_m])), 4),
            "rollout_weekday_mae": round(float(mean_absolute_error(y_true[wkday_m], y_pred[wkday_m])), 2),
            "rollout_weekday_mape_pct": round(
                float(mean_absolute_percentage_error(y_true[wkday_m], y_pred[wkday_m]) * 100.0), 2
            ),
            "rollout_weekend_r2": round(float(r2_score(y_true[wkend_m], y_pred[wkend_m])), 4),
            "rollout_weekend_mae": round(float(mean_absolute_error(y_true[wkend_m], y_pred[wkend_m])), 2),
            "rollout_weekend_mape_pct": round(
                float(mean_absolute_percentage_error(y_true[wkend_m], y_pred[wkend_m]) * 100.0), 2
            ),
        }

    def train(self) -> Dict[str, Any]:
        """실제 2025년 일별 승하차 데이터 기반 LightGBM + Temporal MLP 앙상블 학습 및 시계열 평가."""
        loader = MetroDataLoader.get_instance()
        train_df, test_df = loader.build_real_train_test_datasets(split_date="2025-11-01")
        self.station_vocab = dict(loader.station_vocab)

        # 1) LightGBM 학습 (범주형 station_cat, line_code 명시)
        self.lgbm_model = LGBMRegressor(
            n_estimators=250,
            learning_rate=0.06,
            num_leaves=63,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.lgbm_model.fit(
            train_df[LGBM_FEATURE_COLS],
            train_df[TARGET_COL],
            categorical_feature=CATEGORICAL_COLS,
        )

        # 2) Temporal Neural Net (MLPRegressor on log1p + cyclical time & lag features)
        mlp_sample = train_df.sample(n=min(150_000, len(train_df)), random_state=42)
        mlp_train = add_mlp_transforms(mlp_sample)
        self.mlp_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=60,
                        early_stopping=True,
                        alpha=0.5,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.mlp_model.fit(mlp_train[MLP_FEATURE_COLS], np.log1p(mlp_train[TARGET_COL].values))

        # 3) 미래 시점(2025-11~12) 테스트셋 평가 (1-step & 자기회귀 20h 롤아웃)
        w_lgb, w_mlp = self.ensemble_weights
        test_nz = test_df[test_df[TARGET_COL] > 0].copy()
        test_nz_mlp = add_mlp_transforms(test_nz)

        p_lgb = np.maximum(0.0, self.lgbm_model.predict(test_nz[LGBM_FEATURE_COLS]))
        p_mlp = np.maximum(0.0, np.expm1(self.mlp_model.predict(test_nz_mlp[MLP_FEATURE_COLS])))
        p_ens = w_lgb * p_lgb + w_mlp * p_mlp
        y_true = test_nz[TARGET_COL].values

        rollout_metrics = self._evaluate_autoregressive_rollout(test_df, w_lgb, w_mlp)

        # 전역 변수 중요도 (fallback용)
        raw_imp = self.lgbm_model.feature_importances_
        tot_imp = float(sum(raw_imp)) if sum(raw_imp) > 0 else 1.0
        self.feature_importance_pct = {
            col: round(float(imp) / tot_imp * 100.0, 1)
            for col, imp in zip(LGBM_FEATURE_COLS, raw_imp)
        }

        self.metrics = {
            "r2_score": round(float(r2_score(y_true, p_ens)), 4),
            "mae": round(float(mean_absolute_error(y_true, p_ens)), 2),
            "mape_pct": round(float(mean_absolute_percentage_error(y_true, p_ens) * 100.0), 2),
            "lgbm_only_r2": round(float(r2_score(y_true, p_lgb)), 4),
            "lgbm_only_mae": round(float(mean_absolute_error(y_true, p_lgb)), 2),
            "mlp_only_r2": round(float(r2_score(y_true, p_mlp)), 4),
            "mlp_only_mae": round(float(mean_absolute_error(y_true, p_mlp)), 2),
            **rollout_metrics,
        }

        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_version": MODEL_VERSION,
            "lgbm_model": self.lgbm_model,
            "mlp_model": self.mlp_model,
            "ensemble_weights": self.ensemble_weights,
            "station_vocab": self.station_vocab,
            "feature_cols": LGBM_FEATURE_COLS,
            "mlp_feature_cols": MLP_FEATURE_COLS,
            "feature_importance_pct": self.feature_importance_pct,
            "metrics": self.metrics,
        }
        joblib.dump(payload, self.artifact_path)
        print(
            f">> [MetroDemandTrainer] v{MODEL_VERSION} 학습 완료 | "
            f"Rollout R2={self.metrics['rollout_r2']}, MAE={self.metrics['rollout_mae']}명, "
            f"MAPE={self.metrics['rollout_mape_pct']}% (주말 R2={self.metrics['rollout_weekend_r2']})"
        )
        return payload

    def load_or_train(self) -> Dict[str, Any]:
        """저장된 v2.0 아티팩트가 있으면 로드, 구버전/부재 시 새로 학습."""
        if self.artifact_path.exists():
            try:
                data = joblib.load(self.artifact_path)
                if data.get("model_version") == MODEL_VERSION and "lgbm_model" in data and "mlp_model" in data:
                    self.lgbm_model = data["lgbm_model"]
                    self.mlp_model = data["mlp_model"]
                    self.ensemble_weights = tuple(data.get("ensemble_weights", (0.80, 0.20)))
                    self.station_vocab = data.get("station_vocab", {})
                    self.feature_importance_pct = data.get("feature_importance_pct", {})
                    self.metrics = data.get("metrics", {})
                    return data
                print(">> [MetroDemandTrainer] 구버전 아티팩트 감지 -> 실데이터 v2.0 모델로 재학습 진행")
            except Exception as e:
                print(f">> [Warning] 기존 모델 아티팩트 로드 실패 ({e}), 재학습을 진행합니다.")

        return self.train()


def get_trained_bundle() -> Dict[str, Any]:
    trainer = MetroDemandTrainer()
    return trainer.load_or_train()
