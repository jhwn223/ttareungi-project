#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
따릉이 대여이력 전처리 스크립트
------------------------------------------------------------
입력 : 월별 대여이력 CSV (서울 열린데이터광장)
출력 : 대여소 × 날짜 × 시간대 단위의 순유출(net flow) 테이블

순유출(net_flow) = inflow(반납) - outflow(대여)
  - 음수 : 자전거가 빠져나감 -> 부족 경향
  - 양수 : 자전거가 쌓임     -> 거치대 부족 경향
"""

import glob
from pathlib import Path
import pandas as pd
import numpy as np

# ============================= 설정 =============================
RAW_DIR     = Path("data/raw")                         # 월별 대여이력 csv를 넣는 폴더
MASTER_PATH = Path("data/master/station_master.csv")   # 대여소 마스터 (없으면 자동 건너뜀)
OUT_DIR     = Path("data/processed")

ENCODINGS = ["utf-8-sig", "cp949", "euc-kr"]  # 한국 공공데이터는 보통 cp949


# ============================= 유틸 =============================
def read_csv_smart(path):
    """인코딩을 자동으로 바꿔가며 CSV를 읽는다 (공공데이터는 cp949가 흔함)."""
    last_err = None
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            print(f"  [읽기 성공] {Path(path).name}  (encoding={enc}, rows={len(df):,})")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError) as e:
            last_err = e
    raise RuntimeError(f"읽기 실패: {path}\n  마지막 에러: {last_err}")


def find_col(df, must_include, must_exclude=None):
    """컬럼명에 키워드가 모두 포함된 컬럼을 찾는다 (공백 무시).

    공공데이터는 연/월마다 컬럼명이 미묘하게 달라서('반납대여소번호' vs '반납 대여소번호'),
    이름을 하드코딩하지 않고 키워드 매칭으로 찾는 게 안전하다.
    """
    must_exclude = must_exclude or []
    for col in df.columns:
        name = str(col).replace(" ", "")
        if all(k in name for k in must_include) and not any(x in name for x in must_exclude):
            return col
    return None


# ========================= 전처리 단계 =========================
def standardize_trips(df):
    """대여이력 원본 -> 표준 컬럼명으로 정리."""
    col_dep_time = find_col(df, ["대여", "일시"]) or find_col(df, ["대여", "일자"])
    col_ret_time = find_col(df, ["반납", "일시"]) or find_col(df, ["반납", "일자"])
    col_dep_id   = find_col(df, ["대여", "번호"], must_exclude=["자전거", "거치"])
    col_ret_id   = find_col(df, ["반납", "번호"], must_exclude=["자전거", "거치"])
    col_dep_name = find_col(df, ["대여", "대여소명"])
    col_ret_name = find_col(df, ["반납", "대여소명"])

    missing = {k: v for k, v in {
        "대여일시": col_dep_time, "반납일시": col_ret_time,
        "대여소번호": col_dep_id, "반납소번호": col_ret_id,
    }.items() if v is None}
    if missing:
        raise KeyError(
            f"필요한 컬럼을 못 찾음: {list(missing.keys())}\n  실제 컬럼: {list(df.columns)}"
        )

    out = pd.DataFrame({
        "dep_station_id":   df[col_dep_id].astype(str).str.strip(),
        "dep_station_name": df[col_dep_name] if col_dep_name else np.nan,
        "dep_time":         pd.to_datetime(df[col_dep_time], errors="coerce"),
        "ret_station_id":   df[col_ret_id].astype(str).str.strip(),
        "ret_station_name": df[col_ret_name] if col_ret_name else np.nan,
        "ret_time":         pd.to_datetime(df[col_ret_time], errors="coerce"),
    })
    return out


def build_hourly_flow(trips):
    """대여이력 -> 대여소 × 날짜 × 시간 단위 순유출."""
    # 출발(대여) 이벤트 = outflow
    dep = trips.dropna(subset=["dep_time", "dep_station_id"]).copy()
    dep["date"] = dep["dep_time"].dt.date
    dep["hour"] = dep["dep_time"].dt.hour
    outflow = (dep.groupby(["dep_station_id", "date", "hour"])
                  .size().reset_index(name="outflow")
                  .rename(columns={"dep_station_id": "station_id"}))

    # 도착(반납) 이벤트 = inflow
    arr = trips.dropna(subset=["ret_time", "ret_station_id"]).copy()
    arr["date"] = arr["ret_time"].dt.date
    arr["hour"] = arr["ret_time"].dt.hour
    inflow = (arr.groupby(["ret_station_id", "date", "hour"])
                 .size().reset_index(name="inflow")
                 .rename(columns={"ret_station_id": "station_id"}))

    # outer join: 대여만 있거나 반납만 있는 시간대도 살림
    flow = pd.merge(outflow, inflow, on=["station_id", "date", "hour"], how="outer")
    flow[["outflow", "inflow"]] = flow[["outflow", "inflow"]].fillna(0).astype(int)

    # 핵심 지표: 순유출 = 반납 - 대여  (음수 = 부족)
    flow["net_flow"] = flow["inflow"] - flow["outflow"]
    flow["weekday"]  = pd.to_datetime(flow["date"]).dt.weekday  # 0=월 ... 6=일

    return flow.sort_values(["station_id", "date", "hour"]).reset_index(drop=True)


def attach_master(flow, master_path):
    """대여소 마스터(위경도/거치대수)를 조인. 파일 없으면 그대로 반환."""
    if not Path(master_path).exists():
        print(f"  [건너뜀] 대여소 마스터 없음: {master_path}  (지도 시각화 단계에서 다시 붙이면 됨)")
        return flow

    m = read_csv_smart(master_path)
    c_id   = find_col(m, ["번호"], must_exclude=["거치"]) or find_col(m, ["ID"])
    c_name = find_col(m, ["대여소명"])
    c_lat  = find_col(m, ["위도"]) or find_col(m, ["LAT"])
    c_lon  = find_col(m, ["경도"]) or find_col(m, ["LON"]) or find_col(m, ["LOT"]) or find_col(m, ["LNG"])
    c_rack = find_col(m, ["거치대수"]) or find_col(m, ["거치대"])
    c_gu   = find_col(m, ["자치구"])

    keep = {c_id: "station_id"}
    if c_name: keep[c_name] = "station_name"
    if c_lat:  keep[c_lat]  = "lat"
    if c_lon:  keep[c_lon]  = "lon"
    if c_rack: keep[c_rack] = "rack_count"
    if c_gu:   keep[c_gu]   = "gu"

    m = m[list(keep)].rename(columns=keep)
    m["station_id"] = m["station_id"].astype(str).str.strip()
    m = m.drop_duplicates(subset=["station_id"])

    merged = flow.merge(m, on="station_id", how="left")
    matched = merged["lat"].notna().mean() if "lat" in merged else 0
    print(f"  [마스터 조인] 위경도 매칭률: {matched:.1%}")
    return merged


# ============================= 메인 =============================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"{RAW_DIR} 에 csv가 없음.\n"
            f"  서울 열린데이터광장 '공공자전거 대여이력 정보'에서 월별 csv를 받아 여기에 넣어줘."
        )

    print(f"[1/4] 원본 {len(files)}개 파일 로딩")
    raw = pd.concat([read_csv_smart(f) for f in files], ignore_index=True)

    print(f"[2/4] 컬럼 표준화 + 날짜 파싱 (총 {len(raw):,} 행)")
    trips = standardize_trips(raw)
    bad = trips["dep_time"].isna().sum()
    if bad:
        print(f"  [주의] 날짜 파싱 실패 {bad:,}행은 집계에서 제외됨")

    print("[3/4] 시간대별 순유출 집계")
    flow = build_hourly_flow(trips)

    print("[4/4] 대여소 마스터 조인")
    flow = attach_master(flow, MASTER_PATH)

    out_path = OUT_DIR / "hourly_flow.parquet"
    flow.to_parquet(out_path, index=False)
    flow.to_csv(OUT_DIR / "hourly_flow.csv", index=False, encoding="utf-8-sig")

    print(f"\n완료! -> {out_path}  ({len(flow):,} 행)")
    print("\n[미리보기]")
    print(flow.head(10).to_string(index=False))
    return flow


if __name__ == "__main__":
    main()
