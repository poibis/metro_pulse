from pathlib import Path
from typing import Dict
from pydantic_settings import BaseSettings

# Docker 볼륨 마운트 경로(/app/data)가 존재하면 /app을 루트로 사용, 아니면 로컬 프로젝트 루트 사용
_DOCKER_ROOT = Path("/app")
if (_DOCKER_ROOT / "data").exists():
    PROJECT_ROOT = _DOCKER_ROOT
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# =============================================================================
# 철도 물리·운영 고정 전역 상수 (수기/도메인 불변 제원)
# =============================================================================
# 서울교통공사 1~8호선 실제 편성 량수 및 기준 정원(1량당 160명, 4출입문 기준)
LINE_TRAIN_SPECS: Dict[str, Dict[str, float | int]] = {
    "1호선": {"cars": 10, "capacity": 1600, "doors": 40, "max_speed_kmh": 75.0},
    "2호선": {"cars": 10, "capacity": 1600, "doors": 40, "max_speed_kmh": 75.0},
    "3호선": {"cars": 10, "capacity": 1600, "doors": 40, "max_speed_kmh": 75.0},
    "4호선": {"cars": 10, "capacity": 1600, "doors": 40, "max_speed_kmh": 75.0},
    "5호선": {"cars": 8, "capacity": 1280, "doors": 32, "max_speed_kmh": 75.0},
    "6호선": {"cars": 8, "capacity": 1280, "doors": 32, "max_speed_kmh": 75.0},
    "7호선": {"cars": 8, "capacity": 1280, "doors": 32, "max_speed_kmh": 75.0},
    "8호선": {"cars": 6, "capacity": 960, "doors": 24, "max_speed_kmh": 75.0},
}

ADULT_AVG_WEIGHT_KG: float = 65.0
MAX_DEPOT_EXTRA_TRAINS: int = 8
SIGNAL_SAFETY_MARGIN_SEC: float = 25.0
MIN_DWELL_SEC: int = 25
MAX_DWELL_SEC: int = 65
MIN_PHYSICAL_HEADWAY_FLOOR_MIN: float = 2.0
MAX_BRAKING_INCREASE_PCT: float = 30.0
BASE_MIN_INTERVAL_MIN: float = 3.5
BASE_MAX_INTERVAL_MIN: float = 9.0

# 역명 개명/표기 불일치 정규화 매핑
STATION_ALIASES: Dict[str, str] = {
    "불암산": "당고개",
    "신내역": "신내",
    "이수": "총신대입구",
}


class Settings(BaseSettings):
    app_name: str = "Metro Pulse AI Simulator"
    app_version: str = "0.2.0"
    debug: bool = False

    # Paths
    hourly_csv_path: Path = DATA_DIR / "seoul_metro_hourly.csv"
    distance_csv_path: Path = DATA_DIR / "seoul_metro_distance.csv"
    model_artifact_path: Path = ARTIFACTS_DIR / "metro_pulse_lgbm.joblib"

    # Model defaults
    default_capacity: int = 1600  # 10량 1편성 기준 정원 (호선별 자동 매핑 폴백)
    default_target_congestion: float = 130.0  # 목표 혼잡도 %

    class Config:
        env_file = ".env"
        extra = "allow"


settings = Settings()
