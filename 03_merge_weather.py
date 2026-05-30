#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03. 날씨 데이터 결합 + 가설 검증
============================================================
목적
  - 기상청 ASOS 시간자료(서울 108지점)를 따릉이 시간별 순유출에 결합
  - "날씨가 부족에 영향을 주는가"라는 가설을 데이터로 검증

왜 이 단계가 중요한가
  - 외부 데이터를 시간 축(date+hour)으로 맞춰 붙이는 'join key 설계'를 배운다
  - 변수를 무작정 넣지 않고, 가설 -> 검증 -> 채택/기각의 과학적 절차를 따른다

핵심 개념: join key
  따릉이 = (대여소 x 날짜 x 시)  /  날씨 = (날짜 x 시), 서울 전체 공통
  -> date+hour 를 키로 left join 하면 모든 대여소의 같은 시각에 같은 날씨가 붙는다

입력
  data/processed/hourly_flow.parquet      (01,02 단계 산출물)
  data/weather/ASOS_108_시간자료.csv       (기상청에서 직접 받은 파일)
출력
  data/processed/flow_weather.parquet
"""

from pathlib import Path
import glob
import numpy as np
import pandas as pd

FLOW_PATH   = Path("data/processed/hourly_flow.parquet")
WEATHER_DIR = Path("data/weather")
OUT_PATH    = Path("data/processed/flow_weather.parquet")
ENCODINGS   = ["cp949", "utf-8-sig", "euc-kr"]


def read_csv_smart(path):
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"인코딩 판별 실패: {path}")


def find_col(df, *keywords):
    """키워드가 모두 포함된 컬럼명을 찾는다 (기상청 컬럼명이 버전마다 달라서)."""
    for c in df.columns:
        name = str(c).replace(" ", "")
        if all(k in name for k in keywords):
            return c
    return None


def load_weather():
    """기상청 ASOS 시간자료 CSV를 읽어 표준 컬럼으로 정리."""
    files = glob.glob(str(WEATHER_DIR / "*.csv"))
    if not files:
        raise FileNotFoundError(
            f"{WEATHER_DIR} 에 날씨 csv가 없음.\n"
            "  기상자료개방포털(data.kma.go.kr) -> 종관기상관측(ASOS) -> 시간자료\n"
            "  -> 서울(108), 2025-01 기간으로 받아서 여기에 넣어줘."
        )
    w = pd.concat([read_csv_smart(f) for f in files], ignore_index=True)

    # 컬럼 자동 탐색 (기상청 컬럼명: '일시','기온(°C)','강수량(mm)','풍속(m/s)','습도(%)')
    c_time   = find_col(w, "일시") or find_col(w, "일자")
    c_temp   = find_col(w, "기온")
    c_precip = find_col(w, "강수량")
    c_wind   = find_col(w, "풍속")
    c_humid  = find_col(w, "습도")
    if c_time is None or c_temp is None:
        raise KeyError(f"필수 컬럼(일시/기온)을 못 찾음. 실제 컬럼: {list(w.columns)}")

    w[c_time] = pd.to_datetime(w[c_time])
    out = pd.DataFrame({
        "date": w[c_time].dt.normalize(),
        "hour": w[c_time].dt.hour,
        "temp": pd.to_numeric(w[c_temp], errors="coerce"),
    })
    # 강수량: 기상청은 '비 안 옴'을 빈칸으로 주므로 0으로 채움 (★흔한 함정)
    out["precip"]   = pd.to_numeric(w[c_precip], errors="coerce").fillna(0) if c_precip else 0.0
    out["wind"]     = pd.to_numeric(w[c_wind],  errors="coerce") if c_wind  else np.nan
    out["humidity"] = pd.to_numeric(w[c_humid], errors="coerce") if c_humid else np.nan

    # 같은 시각 중복 제거 (관측소 1곳 기준)
    out = out.drop_duplicates(subset=["date", "hour"]).reset_index(drop=True)
    return out


def verify_hypotheses(flow):
    """가설을 데이터로 검증해 콘솔에 출력."""
    flow = flow.copy()
    flow["is_shortage"] = (flow["net_flow"] <= -3).astype(int)
    flow["is_rain"] = (flow["precip"] > 0).astype(int)

    print("\n" + "=" * 52)
    print("가설 검증 (실제 날씨 데이터일 때 의미 있음)")
    print("=" * 52)

    print("\n[가설1] 비/눈이 오면 자전거를 덜 타 부족이 완화될 것")
    g1 = flow.groupby("is_rain")["is_shortage"].mean()
    print(f"  강수 없음: {g1.get(0, float('nan')):.4f}")
    print(f"  강수 있음: {g1.get(1, float('nan')):.4f}")

    print("\n[가설2] 기온이 낮을수록 수요 감소로 부족이 줄 것")
    flow["temp_bin"] = pd.cut(flow["temp"], bins=[-30, -5, 0, 5, 30],
                              labels=["매우추움", "추움", "쌀쌀", "온화"])
    print(flow.groupby("temp_bin", observed=True)["is_shortage"].mean().round(4).to_string())

    print("\n[net_flow와 날씨 변수 상관계수]  (절댓값이 클수록 관계 강함)")
    cols = ["temp", "precip", "wind", "humidity"]
    print(flow[["net_flow"] + cols].corr()["net_flow"].drop("net_flow").round(3).to_string())
    print("\n* 상관이 0에 가까우면 그 변수는 예측에 도움이 안 된다는 신호.")


def main():
    flow = pd.read_parquet(FLOW_PATH)
    flow["date"] = pd.to_datetime(flow["date"])

    weather = load_weather()
    print(f"[날씨] {len(weather)}시간 로딩 (기온 결측 {weather['temp'].isna().mean():.1%})")

    before = len(flow)
    flow = flow.merge(weather, on=["date", "hour"], how="left")
    assert len(flow) == before, "결합 후 행 수가 바뀜 -> 날씨에 중복 시각이 있는지 확인"
    print(f"[결합] {before:,}행 유지, 날씨 결측률 {flow['temp'].isna().mean():.1%}")

    verify_hypotheses(flow)

    flow.to_parquet(OUT_PATH, index=False)
    print(f"\n저장: {OUT_PATH}")


if __name__ == "__main__":
    main()
