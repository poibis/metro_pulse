"""FastAPI endpoints for Metro Pulse simulation and real-model benchmarking."""

from typing import Dict, Any
from fastapi import APIRouter, HTTPException, Query

from metro_pulse.core.config import LINE_TRAIN_SPECS
from metro_pulse.schemas.simulation import SimulationRequest, SimulationResponse
from metro_pulse.ml.simulator import get_simulator
from metro_pulse.ml.loader import MetroDataLoader
from metro_pulse.ml.benchmark import compute_full_benchmark, compare_live_simulation

router = APIRouter(tags=["Simulation"])


@router.get("/stations", response_model=Dict[str, Any])
async def get_stations():
    """사용 가능한 지하철 노선, 역 목록 및 호선별 편성 제원 반환."""
    loader = MetroDataLoader.get_instance()
    loader.load_data()
    return {
        "lines": loader.lines,
        "stations_by_line": loader.stations_by_line,
        "line_train_specs": LINE_TRAIN_SPECS,
    }


@router.post("/simulate", response_model=SimulationResponse)
async def simulate(req: SimulationRequest):
    """
    AI 수요 예측 및 관제·승무 통합 시뮬레이션 수행.
    - 실데이터 기반 LightGBM + Temporal MLP 자기회귀 수요 추론
    - 요청별 Local TreeSHAP + 외생 변수 기여도 산출
    - 목표 혼잡도 달성을 위한 배차간격 동적 최적화 (Self-Correction)
    - 호선별 편성 량수 및 승객 과밀 하중에 따른 기관사 주행 안전 가이던스 산출
    """
    try:
        sim = get_simulator()
        return sim.run_simulation(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"시뮬레이션 수행 오류: {str(e)}")


@router.get("/benchmark", response_model=Dict[str, Any])
async def get_benchmark(refresh: bool = Query(default=False, description="True 시 v1/v2/A2 실모델 평가 재실행")):
    """초기(v1.0) vs 개선(v2.0) vs 순수 ML(A2) 실모델 벤치마크 리포트 반환."""
    try:
        return compute_full_benchmark(force_refresh=refresh)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"벤치마크 수행 오류: {str(e)}")


@router.post("/benchmark/compare", response_model=Dict[str, Any])
async def benchmark_compare(req: SimulationRequest):
    """사용자 선택 역·시나리오에 대해 실제 v1.0 모델과 v2.0 모델을 실시간 병렬 추론하여 비교."""
    try:
        return compare_live_simulation(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"실시간 비교 추론 오류: {str(e)}")
