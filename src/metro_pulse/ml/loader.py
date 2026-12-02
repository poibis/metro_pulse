from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import heapq
import re
import zlib
import numpy as np
import pandas as pd

from metro_pulse.core.config import (
    settings,
    LINE_TRAIN_SPECS,
    STATION_ALIASES,
)

STANDARD_TIME_SLOTS = [
    ("06시이전", "06시이전"),
    ("06-07시간대", "06-07"),
    ("07-08시간대", "07-08"),
    ("08-09시간대", "08-09"),
    ("09-10시간대", "09-10"),
    ("10-11시간대", "10-11"),
    ("11-12시간대", "11-12"),
    ("12-13시간대", "12-13"),
    ("13-14시간대", "13-14"),
    ("14-15시간대", "14-15"),
    ("15-16시간대", "15-16"),
    ("16-17시간대", "16-17"),
    ("17-18시간대", "17-18"),
    ("18-19시간대", "18-19"),
    ("19-20시간대", "19-20"),
    ("20-21시간대", "20-21"),
    ("21-22시간대", "21-22"),
    ("22-23시간대", "22-23"),
    ("23-24시간대", "23-24"),
    ("24시이후", "24시이후"),
]

MAJOR_STATIONS = [
    "강남", "잠실", "홍대입구", "신도림", "신림", "구로디지털단지",
    "역삼", "삼성", "을지로입구", "시청", "서울역", "종로3가", "고속터미널",
]

# 노선 분기점 보정 (연속 행이 아닌 분기 접속 역 매핑: (line, cur_station) -> actual_prev_station)
BRANCH_PREV_OVERRIDES: Dict[Tuple[str, str], str] = {
    ("2호선", "용답"): "성수",
    ("2호선", "도림천"): "신도림",
    ("5호선", "둔촌동"): "강동",
}


def normalize_line_name(line_raw: Any) -> str:
    s = str(line_raw).strip()
    if not s:
        return ""
    return s if s.endswith("호선") else f"{s}호선"


def clean_station_name(name: str) -> str:
    """역명의 괄호 부역명/공백 제거 및 개명 역 정규화 (예: '잠실(송파구청)' -> '잠실', '불암산' -> '당고개')."""
    cleaned = re.sub(r"\(.*?\)", "", str(name)).strip()
    return STATION_ALIASES.get(cleaned, cleaned)


def stable_station_id(station: str) -> int:
    """프로세스 재시작/OS 환경과 무관하게 항상 동일한 0~999 정수 ID 반환."""
    return zlib.crc32(station.encode("utf-8")) % 1000


def parse_travel_sec(time_str: str) -> int:
    """MM:SS 형식을 초(sec)로 변환."""
    try:
        parts = str(time_str).strip().split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return 90
    except Exception:
        return 90


def read_csv_safe(path: Path) -> pd.DataFrame:
    """한글 공공데이터 CSV 인코딩 자동 감지 로드."""
    for enc in ("cp949", "utf-8-sig", "euc-kr", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception:
            continue
    raise ValueError(f"CSV 파일을 읽을 수 없습니다: {path}")


class MetroDataLoader:
    _instance: Optional["MetroDataLoader"] = None

    def __init__(self):
        self.station_baselines_all: Dict[str, Dict[str, float]] = {}
        self.station_baselines_wkday: Dict[str, Dict[str, float]] = {}
        self.station_baselines_wkend: Dict[str, Dict[str, float]] = {}
        self.station_alighting_ratio: Dict[Tuple[str, int, int], float] = {}
        self.line_peak_pax: Dict[str, float] = {}
        self.line_median_pax: Dict[str, float] = {}
        # line -> station -> list of (neighbor_station, dist_km, travel_sec)
        self.line_graphs: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = {}
        self.lines: List[str] = []
        self.stations_by_line: Dict[str, List[str]] = {}
        self.station_vocab: Dict[str, int] = {}
        self.hourly_clean_df: Optional[pd.DataFrame] = None
        self.loaded = False

    @classmethod
    def get_instance(cls) -> "MetroDataLoader":
        if cls._instance is None:
            cls._instance = MetroDataLoader()
        return cls._instance

    def load_data(self) -> None:
        """CSV 2종을 정제·파싱하여 노선 그래프와 평일/주말·하차 통계를 메모리에 캐싱."""
        if self.loaded:
            return

        self._load_distance_graph()
        self._load_hourly_csv()
        self._sort_stations()
        print(
            f">> [MetroDataLoader] 로드 완료: {len(self.lines)}개 노선, "
            f"{len(self.station_vocab)}개 역(평일/주말/하차 통계 & 구간 그래프 구축)"
        )
        self.loaded = True

    def _sort_stations(self) -> None:
        """주요 환승역/과밀역이 목록 상단에 오도록 정렬."""
        for line, st_list in self.stations_by_line.items():
            major_in_line = [s for s in MAJOR_STATIONS if s in st_list]
            others = [s for s in st_list if s not in MAJOR_STATIONS]
            self.stations_by_line[line] = major_in_line + others

    def _load_distance_graph(self) -> None:
        path = settings.distance_csv_path
        if not path.exists():
            raise FileNotFoundError(f"역간거리 CSV 파일이 존재하지 않습니다: {path}")

        df = read_csv_safe(path)
        df.columns = [str(c).strip() for c in df.columns]

        for line_raw, group in df.groupby("호선", sort=False):
            line = normalize_line_name(line_raw)
            graph: Dict[str, List[Tuple[str, float, int]]] = {}
            prev_station: Optional[str] = None

            for _, row in group.iterrows():
                station = clean_station_name(str(row["역명"]))
                dist_km = float(row.get("역간거리(km)", 0.0) or 0.0)
                travel_sec = parse_travel_sec(row.get("소요시간", "00:00"))

                graph.setdefault(station, [])

                if prev_station is not None and dist_km > 0.0 and travel_sec > 0:
                    src_station = BRANCH_PREV_OVERRIDES.get((line, station), prev_station)
                    if src_station != station:
                        graph.setdefault(src_station, [])
                        graph[src_station].append((station, dist_km, travel_sec))
                        graph[station].append((src_station, dist_km, travel_sec))

                prev_station = station

            self.line_graphs[line] = graph

    def _load_hourly_csv(self) -> None:
        path = settings.hourly_csv_path
        if not path.exists():
            raise FileNotFoundError(f"승하차 CSV 파일이 존재하지 않습니다: {path}")

        df = read_csv_safe(path)
        df.columns = [str(c).strip() for c in df.columns]

        # 수송일자 결측 행(134행 등) 제거 및 표준화
        df = df.dropna(subset=["수송일자", "호선", "역명", "승하차구분"]).copy()
        df["line"] = df["호선"].apply(normalize_line_name)
        df["station"] = df["역명"].apply(clean_station_name)
        df["gubun"] = df["승하차구분"].astype(str).str.strip()
        df["dt"] = pd.to_datetime(df["수송일자"], errors="coerce")
        df = df.dropna(subset=["dt"]).copy()

        df["month"] = df["dt"].dt.month.astype(int)
        df["dow"] = df["dt"].dt.dayofweek.astype(int)
        df["is_weekend"] = (df["dow"] >= 5).astype(int)
        df["line_code"] = df["line"].str.replace("호선", "", regex=False).astype(int)

        raw_cols = [src for src, _ in STANDARD_TIME_SLOTS if src in df.columns]
        target_labels = [dst for src, dst in STANDARD_TIME_SLOTS if src in df.columns]
        for col in raw_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # 동일 역명 개명/병합 시 일자별 합산 정규화
        df_agg = (
            df.groupby(["dt", "line", "line_code", "station", "gubun", "month", "dow", "is_weekend"], as_index=False)[raw_cols]
            .sum()
        )
        self.hourly_clean_df = df_agg

        df_board = df_agg[df_agg["gubun"] == "승차"]
        df_alight = df_agg[df_agg["gubun"] == "하차"]

        # 학습 구간(2025-01~10) 기준 통계와 전체 기준 통계 분리 가능; 추론용 기준선은 학습구간(누수 방지)으로 통일
        board_ref = df_board[df_board["dt"] < "2025-11-01"]
        alight_ref = df_alight[df_alight["dt"] < "2025-11-01"]
        if board_ref.empty:
            board_ref = df_board
            alight_ref = df_alight

        # 전체/평일/주말 역별 시간대 평균 승차 인원
        grp_all = board_ref.groupby(["line", "station"], as_index=False)[raw_cols].mean().round(1)
        grp_wkday = board_ref[board_ref["is_weekend"] == 0].groupby(["line", "station"], as_index=False)[raw_cols].mean().round(1)
        grp_wkend = board_ref[board_ref["is_weekend"] == 1].groupby(["line", "station"], as_index=False)[raw_cols].mean().round(1)

        def _populate_map(grp_df: pd.DataFrame, target_dict: Dict[str, Dict[str, float]]) -> None:
            for _, row in grp_df.iterrows():
                key = f"{row['line']}_{row['station']}"
                target_dict[key] = {lbl: float(row[src]) for src, lbl in zip(raw_cols, target_labels)}

        _populate_map(grp_all, self.station_baselines_all)
        _populate_map(grp_wkday, self.station_baselines_wkday)
        _populate_map(grp_wkend, self.station_baselines_wkend)

        # 하차 비율 계산: (line_station, is_weekend, time_idx) -> alighting / (boarding + alighting + 1)
        b_mean = board_ref.groupby(["line", "station", "is_weekend"], as_index=False)[raw_cols].mean()
        a_mean = alight_ref.groupby(["line", "station", "is_weekend"], as_index=False)[raw_cols].mean()
        ba_merged = b_mean.merge(a_mean, on=["line", "station", "is_weekend"], suffixes=("_b", "_a"), how="left").fillna(0.0)
        for _, row in ba_merged.iterrows():
            st_key = f"{row['line']}_{row['station']}"
            wk = int(row["is_weekend"])
            for t_idx, src in enumerate(raw_cols):
                b_val = float(row[f"{src}_b"])
                a_val = float(row[f"{src}_a"])
                self.station_alighting_ratio[(st_key, wk, t_idx)] = round(a_val / (b_val + a_val + 1.0), 4)

        # 노선별 시간대 피크/중앙값 (초기 시격 및 차내 누적 계수 현실화용)
        for line, sub in grp_wkday.groupby("line"):
            vals = sub[raw_cols].values.flatten()
            vals_nz = vals[vals > 0]
            self.line_peak_pax[line] = float(np.percentile(vals_nz, 98)) if len(vals_nz) > 0 else 8000.0
            self.line_median_pax[line] = float(np.median(vals_nz)) if len(vals_nz) > 0 else 1500.0

        # UI 선택 가능한 노선·역 목록 및 어휘집(station_vocab) 구축
        self.stations_by_line = {}
        all_keys = sorted(self.station_baselines_all.keys())
        self.station_vocab = {k: idx for idx, k in enumerate(all_keys)}
        for key in all_keys:
            line, station = key.split("_", 1)
            self.stations_by_line.setdefault(line, []).append(station)

        self.lines = sorted(self.stations_by_line.keys())

    def validate_route(self, line: str, dep: str, arr: Optional[str]) -> Tuple[str, str, Optional[str]]:
        """노선 및 출발/도착역 유효성 검증 (유효하지 않으면 명시적 예외 발생)."""
        self.load_data()
        norm_line = normalize_line_name(line)
        if norm_line not in LINE_TRAIN_SPECS or norm_line not in self.stations_by_line:
            raise ValueError(f"지원하지 않는 호선입니다: '{line}' (가능 노선: {', '.join(self.lines)})")

        clean_dep = clean_station_name(dep)
        dep_key = f"{norm_line}_{clean_dep}"
        if dep_key not in self.station_baselines_all:
            raise ValueError(f"'{norm_line}'에 출발역 '{dep}'의 통계 데이터가 존재하지 않습니다.")

        clean_arr = clean_station_name(arr) if arr else None
        if clean_arr is not None:
            if clean_arr == clean_dep:
                raise ValueError(f"출발역과 도착역이 동일합니다: '{clean_dep}'")
            graph = self.line_graphs.get(norm_line, {})
            if clean_arr not in graph:
                raise ValueError(f"'{norm_line}' 구간 그래프에 도착역 '{arr}'이 존재하지 않습니다.")
            if clean_dep not in graph:
                raise ValueError(f"'{norm_line}' 구간 그래프에 출발역 '{dep}'이 존재하지 않습니다.")

        return norm_line, clean_dep, clean_arr

    def get_station_cat_id(self, line: str, station: str) -> int:
        norm_line = normalize_line_name(line)
        clean_st = clean_station_name(station)
        key = f"{norm_line}_{clean_st}"
        if key not in self.station_vocab:
            raise ValueError(f"역사 어휘집에 등록되지 않은 역입니다: {key}")
        return self.station_vocab[key]

    def get_station_profile_features(
        self, line: str, station: str, is_weekend: int, time_idx: int
    ) -> Dict[str, float]:
        """특정 역/요일유형/시간대의 기준 수요, 주말비율, 하차비율 반환."""
        norm_line = normalize_line_name(line)
        clean_st = clean_station_name(station)
        key = f"{norm_line}_{clean_st}"
        if key not in self.station_baselines_all:
            raise ValueError(f"기준 수요 데이터가 없는 역입니다: {key}")

        _, label = STANDARD_TIME_SLOTS[time_idx]
        wkday_pax = self.station_baselines_wkday.get(key, self.station_baselines_all[key]).get(label, 500.0)
        wkend_pax = self.station_baselines_wkend.get(key, self.station_baselines_all[key]).get(label, wkday_pax)
        prof_pax = wkend_pax if is_weekend else wkday_pax
        wkend_ratio = (wkend_pax + 10.0) / (wkday_pax + 10.0)
        alighting_ratio = self.station_alighting_ratio.get((key, is_weekend, time_idx), 0.5)

        return {
            "prof_pax": float(prof_pax),
            "wkday_pax": float(wkday_pax),
            "wkend_pax": float(wkend_pax),
            "wkend_ratio": float(wkend_ratio),
            "alighting_ratio": float(alighting_ratio),
        }

    def get_station_baseline(self, line: str, station: str, is_weekend: Optional[int] = None) -> Dict[str, float]:
        """역사 기준 시간대별 일평균 승차 인원 반환 (평일/주말 분리, 미존재 시 예외)."""
        norm_line = normalize_line_name(line)
        clean_st = clean_station_name(station)
        key = f"{norm_line}_{clean_st}"
        if key not in self.station_baselines_all:
            raise ValueError(f"'{norm_line}'에서 '{station}' 기준 데이터를 찾을 수 없습니다.")

        if is_weekend == 0 and key in self.station_baselines_wkday:
            return self.station_baselines_wkday[key]
        if is_weekend == 1 and key in self.station_baselines_wkend:
            return self.station_baselines_wkend[key]
        return self.station_baselines_all[key]

    def get_section_info(
        self, line: str, dep: str, arr: Optional[str]
    ) -> Tuple[float, int, int, int]:
        """
        노선 그래프 기반 두 역사 간의 최단 경로 누적 거리(km), 총 소요시간(초),
        병목 단일 역간 최대 주행시간(초), 정거장 수(hops) 반환.
        """
        norm_line = normalize_line_name(line)
        clean_dep = clean_station_name(dep)
        clean_arr = clean_station_name(arr) if arr else None
        graph = self.line_graphs.get(norm_line)
        if not graph:
            raise ValueError(f"노선 그래프가 존재하지 않습니다: {norm_line}")

        if clean_dep not in graph:
            raise ValueError(f"'{norm_line}' 노선 그래프에 출발역 '{dep}'이 없습니다.")

        if not clean_arr:
            neighbors = graph[clean_dep]
            if not neighbors:
                raise ValueError(f"'{norm_line}' '{dep}'의 인접 구간 정보가 없습니다.")
            _, dist_km, sec = neighbors[0]
            return round(dist_km, 2), int(sec), int(sec), 1

        if clean_arr not in graph:
            raise ValueError(f"'{norm_line}' 노선 그래프에 도착역 '{arr}'이 없습니다.")
        if clean_dep == clean_arr:
            raise ValueError(f"출발역과 도착역이 동일합니다: '{clean_dep}'")

        # Dijkstra: (total_sec, total_dist, max_hop_sec, hops, node)
        pq: List[Tuple[int, float, int, int, str]] = [(0, 0.0, 0, 0, clean_dep)]
        best_sec: Dict[str, int] = {clean_dep: 0}

        while pq:
            cur_sec, cur_dist, max_hop, hops, node = heapq.heappop(pq)
            if node == clean_arr:
                return round(cur_dist, 2), int(cur_sec), int(max_hop), int(hops)
            if cur_sec > best_sec.get(node, 10**9):
                continue
            for nxt, edge_dist, edge_sec in graph.get(node, []):
                nxt_sec = cur_sec + edge_sec
                if nxt_sec < best_sec.get(nxt, 10**9):
                    best_sec[nxt] = nxt_sec
                    heapq.heappush(
                        pq,
                        (nxt_sec, cur_dist + edge_dist, max(max_hop, edge_sec), hops + 1, nxt),
                    )

        raise ValueError(f"'{norm_line}'에서 '{clean_dep}' -> '{clean_arr}' 경로를 찾을 수 없습니다.")

    def build_real_train_test_datasets(
        self, split_date: str = "2025-11-01"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        실제 2025년 일별 승하차 데이터(199,424행 정제분)를 시계열 순차(train < split_date, test >= split_date)로
        분할하고, 학습 구간 통계만으로 역별 프로파일·하차비율·시차(lag_1h, lag_2h) 피처를 생성.
        """
        self.load_data()
        assert self.hourly_clean_df is not None

        df_board = self.hourly_clean_df[self.hourly_clean_df["gubun"] == "승차"].copy()
        raw_cols = [src for src, _ in STANDARD_TIME_SLOTS if src in df_board.columns]
        slot_map = {src: idx for idx, (src, _) in enumerate(STANDARD_TIME_SLOTS)}

        train_b = df_board[df_board["dt"] < split_date]
        test_b = df_board[df_board["dt"] >= split_date]

        def _to_long(sub_df: pd.DataFrame) -> pd.DataFrame:
            m = sub_df.melt(
                id_vars=["dt", "line", "line_code", "station", "month", "dow", "is_weekend"],
                value_vars=raw_cols,
                var_name="slot_raw",
                value_name="pax",
            )
            m["time_idx"] = m["slot_raw"].map(slot_map).astype(int)
            m = m.sort_values(["line", "station", "dt", "time_idx"]).reset_index(drop=True)
            m["lag_1h"] = m.groupby(["line", "station", "dt"])["pax"].shift(1).fillna(0.0)
            m["lag_2h"] = m.groupby(["line", "station", "dt"])["pax"].shift(2).fillna(0.0)

            st_keys = m["line"] + "_" + m["station"]
            m["station_cat"] = st_keys.map(self.station_vocab).fillna(0).astype(int)

            # 벡터화된 프로파일 매핑 (학습 구간 기준 통계, 누수 없음)
            m["prof_pax"] = [
                self.get_station_profile_features(ln, st, wk, ti)["prof_pax"]
                for ln, st, wk, ti in zip(m["line"], m["station"], m["is_weekend"], m["time_idx"])
            ]
            m["wkend_ratio"] = [
                self.get_station_profile_features(ln, st, wk, ti)["wkend_ratio"]
                for ln, st, wk, ti in zip(m["line"], m["station"], m["is_weekend"], m["time_idx"])
            ]
            m["alighting_ratio"] = [
                self.get_station_profile_features(ln, st, wk, ti)["alighting_ratio"]
                for ln, st, wk, ti in zip(m["line"], m["station"], m["is_weekend"], m["time_idx"])
            ]
            m["time_sin"] = np.sin(2.0 * np.pi * m["time_idx"] / 20.0)
            m["time_cos"] = np.cos(2.0 * np.pi * m["time_idx"] / 20.0)
            return m

        return _to_long(train_b), _to_long(test_b)
