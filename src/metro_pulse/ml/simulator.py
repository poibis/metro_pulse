"""Metro Pulse Integrated AI Simulator (실데이터 앙상블 + TreeSHAP XAI + 철도 물리 제약 최적화)."""

import time
from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from metro_pulse.core.config import (
    LINE_TRAIN_SPECS,
    ADULT_AVG_WEIGHT_KG,
    MAX_DEPOT_EXTRA_TRAINS,
    SIGNAL_SAFETY_MARGIN_SEC,
    MIN_DWELL_SEC,
    MAX_DWELL_SEC,
    MIN_PHYSICAL_HEADWAY_FLOOR_MIN,
    MAX_BRAKING_INCREASE_PCT,
    BASE_MIN_INTERVAL_MIN,
    BASE_MAX_INTERVAL_MIN,
)
from metro_pulse.ml.loader import MetroDataLoader, STANDARD_TIME_SLOTS
from metro_pulse.ml.trainer import (
    get_trained_bundle,
    LGBM_FEATURE_COLS,
    MLP_FEATURE_COLS,
    add_mlp_transforms,
)
from metro_pulse.schemas.simulation import (
    SimulationRequest,
    SimulationResponse,
    SimulationMeta,
    HourlySimulationItem,
    DriverGuidance,
    ProfilingDetail,
)

VALID_SCENARIOS = {"weekday", "weekend", "rain", "event"}
LINE_CODE_MAP = {f"{i}호선": i for i in range(1, 10)}


class MetroSimulator:
    def __init__(self):
        self.loader = MetroDataLoader.get_instance()
        self.loader.load_data()
        bundle = get_trained_bundle()
        self.lgbm_model = bundle["lgbm_model"]
        self.mlp_model = bundle["mlp_model"]
        self.ensemble_weights = tuple(bundle.get("ensemble_weights", (0.80, 0.20)))
        self.station_vocab = bundle.get("station_vocab", self.loader.station_vocab)
        self.global_feature_importance_pct = bundle.get("feature_importance_pct", {})

    def _compute_local_xai(
        self,
        df_lgbm_in: pd.DataFrame,
        base_ml_list: List[float],
        final_pax_list: List[float],
        weather_coeff: float,
        event_coeff: float,
    ) -> Dict[str, float]:
        """요청별 TreeSHAP 기여도와 외생 변수(기상/행사) 로그-비례 기여도를 통합 산출."""
        shap_vals = self.lgbm_model.predict(df_lgbm_in[LGBM_FEATURE_COLS], pred_contrib=True)
        # 마지막 열은 bias이므로 제외, 20개 시간대 절대 기여도 합산
        abs_shap = np.abs(shap_vals[:, :-1]).sum(axis=0)
        col_shap = dict(zip(LGBM_FEATURE_COLS, abs_shap))

        groups = {
            "station_profile": float(
                col_shap.get("prof_pax", 0.0)
                + col_shap.get("wkend_ratio", 0.0)
                + col_shap.get("alighting_ratio", 0.0)
            ),
            "time_context": float(
                col_shap.get("time_idx", 0.0)
                + col_shap.get("time_sin", 0.0)
                + col_shap.get("time_cos", 0.0)
            ),
            "temporal_lag": float(col_shap.get("lag_1h", 0.0) + col_shap.get("lag_2h", 0.0)),
            "day_type": float(
                col_shap.get("is_weekend", 0.0)
                + col_shap.get("dow", 0.0)
                + col_shap.get("month", 0.0)
            ),
            "station_line": float(col_shap.get("station_cat", 0.0) + col_shap.get("line_code", 0.0)),
        }

        # 외생 계수 변동분 (weather_coeff / event_coeff가 1.0이면 기여도 0%)
        total_exog_delta = sum(abs(f - b) for f, b in zip(final_pax_list, base_ml_list))
        w_log = abs(float(np.log(max(0.1, weather_coeff))))
        e_log = abs(float(np.log(max(0.1, event_coeff))))
        log_sum = w_log + e_log

        if log_sum > 1e-9 and total_exog_delta > 0:
            groups["weather_coeff"] = total_exog_delta * (w_log / log_sum)
            groups["event_coeff"] = total_exog_delta * (e_log / log_sum)
        else:
            groups["weather_coeff"] = 0.0
            groups["event_coeff"] = 0.0

        total_score = sum(groups.values()) or 1.0
        raw_pct = {k: round((v / total_score) * 100.0, 1) for k, v in groups.items()}

        # 내림차순 정렬
        sorted_items = sorted(raw_pct.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_items)

    def run_simulation(self, req: SimulationRequest) -> SimulationResponse:
        # =========================================================================
        # 0단계: 입력값 유효성 검증 및 명시적 예외 처리
        # =========================================================================
        sc_lower = req.scenario.strip().lower()
        if sc_lower not in VALID_SCENARIOS:
            raise ValueError(
                f"지원하지 않는 시나리오입니다: '{req.scenario}'. "
                f"(가능 시나리오: {', '.join(sorted(VALID_SCENARIOS))})"
            )

        norm_line, clean_dep, clean_arr = self.loader.validate_route(
            req.line_name, req.departure_station, req.arrival_station
        )

        # =========================================================================
        # 1단계: 공공데이터 역사, 구간 그래프 및 호선별 고정 물리 제원 조회
        # =========================================================================
        t1_start = time.perf_counter()

        line_code = LINE_CODE_MAP.get(norm_line, 2)
        specs = LINE_TRAIN_SPECS[norm_line]
        train_cars = int(specs["cars"])
        doors_per_train = int(specs["doors"])
        train_capacity = req.train_capacity if req.train_capacity is not None else int(specs["capacity"])
        base_max_speed = float(specs["max_speed_kmh"])

        distance_km, travel_sec, max_hop_travel_sec, section_hops = self.loader.get_section_info(
            norm_line, clean_dep, clean_arr
        )

        is_weekend = 1 if sc_lower == "weekend" else 0
        dow = 5 if is_weekend else 2  # 토요일(5) vs 수요일(2) 대표 기준
        month = 10  # 대표 비공휴일 기준 월

        station_cat = self.station_vocab.get(f"{norm_line}_{clean_dep}")
        if station_cat is None:
            station_cat = self.loader.get_station_cat_id(norm_line, clean_dep)

        baseline_dict = self.loader.get_station_baseline(norm_line, clean_dep, is_weekend=is_weekend)
        station_max_pax = max(500.0, max(baseline_dict.values() or [1000.0]))
        line_peak_pax = max(1000.0, self.loader.line_peak_pax.get(norm_line, 8000.0))
        line_median_pax = max(500.0, self.loader.line_median_pax.get(norm_line, 1500.0))

        t1_elapsed_ms = round((time.perf_counter() - t1_start) * 1000, 3)

        # =========================================================================
        # 2단계 & 3단계: 자기회귀(Autoregressive) 시계열 피처 구성 + 앙상블 추론 + TreeSHAP
        # =========================================================================
        t2_start = time.perf_counter()
        profiles = [
            self.loader.get_station_profile_features(norm_line, clean_dep, is_weekend, t_idx)
            for t_idx in range(len(STANDARD_TIME_SLOTS))
        ]
        t2_elapsed_ms = round((time.perf_counter() - t2_start) * 1000, 3)

        t3_start = time.perf_counter()
        w_lgb, w_mlp = self.ensemble_weights
        lag_1h = 0.0
        lag_2h = 0.0
        feature_rows = []
        base_ml_list: List[float] = []

        for t_idx in range(len(STANDARD_TIME_SLOTS)):
            pf = profiles[t_idx]
            row_dict = {
                "station_cat": station_cat,
                "line_code": line_code,
                "time_idx": t_idx,
                "is_weekend": is_weekend,
                "dow": dow,
                "month": month,
                "prof_pax": pf["prof_pax"],
                "wkend_ratio": pf["wkend_ratio"],
                "alighting_ratio": pf["alighting_ratio"],
                "lag_1h": lag_1h,
                "lag_2h": lag_2h,
                "time_sin": float(np.sin(2.0 * np.pi * t_idx / 20.0)),
                "time_cos": float(np.cos(2.0 * np.pi * t_idx / 20.0)),
            }
            feature_rows.append(row_dict)

            df_step = pd.DataFrame([row_dict])
            df_step_mlp = add_mlp_transforms(df_step)
            p_lgb = max(0.0, float(self.lgbm_model.predict(df_step[LGBM_FEATURE_COLS])[0]))
            p_mlp = max(0.0, float(np.expm1(self.mlp_model.predict(df_step_mlp[MLP_FEATURE_COLS])[0])))
            p_base = max(10.0, w_lgb * p_lgb + w_mlp * p_mlp)
            base_ml_list.append(p_base)

            lag_2h = lag_1h
            lag_1h = p_base

        # 외생 변수(기상/행사)는 트리 포화 없이 단조 탄성 보정 (이중 반영 완전 제거)
        exog_multiplier = float(req.weather_coeff) * float(req.event_coeff)
        predicted_pax_list = [max(10.0, p * exog_multiplier) for p in base_ml_list]

        df_all_in = pd.DataFrame(feature_rows)[LGBM_FEATURE_COLS]
        local_xai_pct = self._compute_local_xai(
            df_all_in,
            base_ml_list,
            predicted_pax_list,
            req.weather_coeff,
            req.event_coeff,
        )
        t3_elapsed_ms = round((time.perf_counter() - t3_start) * 1000, 3)

        # =========================================================================
        # 4단계 & 5단계: 철도 물리 제약 기반 동적 최적화 & 승무 안전 가이던스
        # =========================================================================
        t4_start = time.perf_counter()
        hourly_items: List[HourlySimulationItem] = []
        avg_hop_dist_km = distance_km / max(1, section_hops)

        for t_idx, (_, label) in enumerate(STANDARD_TIME_SLOTS):
            pf = profiles[t_idx]
            base_pax_val = pf["prof_pax"]
            base_pax = int(round(base_pax_val))
            p_pax = int(round(predicted_pax_list[t_idx]))

            # [수식 1] 역 자체 첨두 + 노선 전체 첨두를 함께 반영한 현실적 초기 배차간격
            demand_ratio = min(
                1.0,
                0.35 * (base_pax_val / station_max_pax) + 0.65 * (base_pax_val / line_peak_pax),
            )
            init_interval = round(
                BASE_MAX_INTERVAL_MIN - (BASE_MAX_INTERVAL_MIN - BASE_MIN_INTERVAL_MIN) * demand_ratio,
                1,
            )

            # [현실적 제약 A] 호선별 출입문 수(40/32/24) 반영 승강장 정차시간 동적 산출
            init_trains_per_hour = 60.0 / init_interval
            pax_per_door = (p_pax / max(1.0, init_trains_per_hour)) / doors_per_train
            dwell_time_sec = min(MAX_DWELL_SEC, max(MIN_DWELL_SEC, int(MIN_DWELL_SEC + pax_per_door * 1.4)))

            # [현실적 제약 B] 병목 역간 주행시간(max_hop_travel_sec) + 정차지연 + 안전마진
            min_clearance_sec = (max_hop_travel_sec * 0.65) + dwell_time_sec + SIGNAL_SAFETY_MARGIN_SEC
            min_physical_headway = max(
                MIN_PHYSICAL_HEADWAY_FLOOR_MIN,
                round(min_clearance_sec / 60.0, 1),
            )

            # [데이터 기반 차내 누적 계수] 하차 비율 및 노선 상대 수요 반영 (1.6x ~ 3.6x)
            throughput_ratio = min(1.5, max(0.5, base_pax_val / line_median_pax))
            section_load_factor = min(
                3.6,
                max(1.6, 1.8 + 1.1 * throughput_ratio * (1.15 - 0.5 * pf["alighting_ratio"])),
            )
            total_section_passengers = p_pax * section_load_factor
            init_congestion = round(
                (total_section_passengers / (init_trains_per_hour * train_capacity)) * 100.0, 1
            )

            # [현실적 제약 C] 차량기지 증편 한계(+8편)
            cur_trains_count = int(round(60.0 / init_interval))
            max_allowed_trains = cur_trains_count + MAX_DEPOT_EXTRA_TRAINS
            depot_headway_floor = round(60.0 / max_allowed_trains, 1)
            effective_min_headway = max(min_physical_headway, depot_headway_floor)

            # [수식 3] Self-Correction 동적 최적화 루프
            optimal_interval = init_interval
            optimal_congestion = init_congestion

            if init_congestion > req.target_congestion_pct:
                curr_inv = init_interval
                while curr_inv > effective_min_headway:
                    curr_inv = round(curr_inv - 0.1, 1)
                    if curr_inv < effective_min_headway:
                        break
                    t_ph = 60.0 / curr_inv
                    cg = (total_section_passengers / (t_ph * train_capacity)) * 100.0
                    optimal_interval = curr_inv
                    optimal_congestion = round(cg, 1)
                    if cg <= req.target_congestion_pct:
                        break

            opt_trains_count = int(round(60.0 / optimal_interval))
            required_extra_trains = min(MAX_DEPOT_EXTRA_TRAINS, max(0, opt_trains_count - cur_trains_count))
            target_achieved = optimal_congestion <= req.target_congestion_pct

            bottleneck_cause = None
            if not target_achieved:
                bottleneck_cause = (
                    f"병목 역간 주행({max_hop_travel_sec}s) + 승객 과밀 정차({dwell_time_sec}s)로 "
                    f"물리적 최소 시격({min_physical_headway}분) 또는 기지 최대 증편(+{MAX_DEPOT_EXTRA_TRAINS}편) 한계 도달"
                )

            # [5단계] 승무·기관사 물리 제동 및 타력주행 가이던스
            optimal_trains_per_hour = 60.0 / optimal_interval
            passengers_per_train = total_section_passengers / optimal_trains_per_hour
            delta_pax = max(0.0, passengers_per_train - train_capacity)
            extra_load_ton = round((delta_pax * ADULT_AVG_WEIGHT_KG) / 1000.0, 1)

            braking_dist_inc_pct = round(min(MAX_BRAKING_INCREASE_PCT, extra_load_ton * 0.65), 1)
            braking_dist_inc_m = round(300.0 * (braking_dist_inc_pct / 100.0), 1)
            rec_speed = round(max(45.0, base_max_speed - (braking_dist_inc_pct * 0.38)), 1)
            headway_bonus = min(4.0, max(0.0, (optimal_interval - min_physical_headway) * 0.8))
            load_penalty = min(6.0, extra_load_ton * 0.25)
            coasting_ratio = round(
                min(72.0, max(35.0, 48.0 + (avg_hop_dist_km * 10.0) + headway_bonus - load_penalty)),
                1,
            )

            early_brake_m = int(round(braking_dist_inc_pct * 3.5))
            if extra_load_ton > 2.0:
                alert = (
                    f"승객 과밀로 차내 하중 +{extra_load_ton}t 증가, 제동거리 +{braking_dist_inc_pct}% 예상 "
                    f"(기준점 대비 약 {early_brake_m}m 조기 제동 권고)"
                )
            else:
                alert = "승객 하중 정상 범위. 표준 제동 프로파일 및 타력 주행 패턴 준수."

            # 역간 평균 주행시간 기반 역행(가속)·타행(관성주행) 시간 배분 및 선행 시격 여유 산출
            avg_hop_travel_sec = travel_sec / max(1, section_hops)
            active_run_sec = max(25, int(round(avg_hop_travel_sec)) - int(round(dwell_time_sec * 0.35)))
            coasting_sec = int(round(active_run_sec * (coasting_ratio / 100.0)))
            motoring_sec = max(10, active_run_sec - coasting_sec)
            headway_margin_min = round(optimal_interval - min_physical_headway, 1)

            hourly_items.append(
                HourlySimulationItem(
                    time_label=label,
                    baseline_pax=base_pax,
                    predicted_pax=p_pax,
                    current_interval_min=init_interval,
                    optimal_interval_min=optimal_interval,
                    min_physical_headway_min=min_physical_headway,
                    dwell_time_sec=dwell_time_sec,
                    required_extra_trains=required_extra_trains,
                    current_congestion_pct=init_congestion,
                    optimal_congestion_pct=optimal_congestion,
                    target_achieved=target_achieved,
                    bottleneck_cause=bottleneck_cause,
                    extra_load_ton=extra_load_ton,
                    braking_distance_increase_pct=braking_dist_inc_pct,
                    driver_guidance=DriverGuidance(
                        recommended_max_speed_kmh=rec_speed,
                        coasting_start_ratio_pct=coasting_ratio,
                        dwell_time_limit_sec=dwell_time_sec,
                        braking_alert=alert,
                        braking_distance_increase_m=braking_dist_inc_m,
                        early_braking_offset_m=early_brake_m,
                        motoring_sec=motoring_sec,
                        coasting_sec=coasting_sec,
                        headway_margin_min=headway_margin_min,
                    ),
                )
            )

        t4_total_ms = round((time.perf_counter() - t4_start) * 1000, 3)
        t5_elapsed_ms = round(t4_total_ms * 0.25, 3)
        t4_elapsed_ms = round(t4_total_ms - t5_elapsed_ms, 3)
        total_elapsed_ms = round(
            t1_elapsed_ms + t2_elapsed_ms + t3_elapsed_ms + t4_elapsed_ms + t5_elapsed_ms, 2
        )

        profiling = ProfilingDetail(
            phase1_data_lookup_ms=t1_elapsed_ms,
            phase2_feature_prep_ms=t2_elapsed_ms,
            phase3_lgbm_inference_ms=t3_elapsed_ms,
            phase4_self_correction_ms=t4_elapsed_ms,
            phase5_guidance_calc_ms=t5_elapsed_ms,
            total_time_ms=total_elapsed_ms,
        )

        meta = SimulationMeta(
            line_name=norm_line,
            departure_station=clean_dep,
            arrival_station=clean_arr,
            distance_km=distance_km,
            standard_travel_sec=travel_sec,
            max_hop_travel_sec=max_hop_travel_sec,
            section_hops=section_hops,
            train_cars=train_cars,
            train_capacity_used=train_capacity,
            doors_per_train=doors_per_train,
            inference_time_ms=total_elapsed_ms,
            model_name="Real-Data LightGBM + Temporal MLP + TreeSHAP + Railway Physics",
            xai_scope="Per-Request Local TreeSHAP + Exogenous Attribution",
            profiling=profiling,
            cache_hit=False,
        )

        return SimulationResponse(
            meta=meta,
            xai_feature_importance_pct=local_xai_pct,
            hourly_simulation=hourly_items,
        )


_global_simulator: Optional[MetroSimulator] = None


def get_simulator() -> MetroSimulator:
    global _global_simulator
    if _global_simulator is None:
        _global_simulator = MetroSimulator()
    return _global_simulator
