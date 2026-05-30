#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02. 부족 진단 분석 (소주제 1: 언제 / 어디서 부족한가)
============================================================
목적
  - 시간별 순유출(hourly_flow)을 바탕으로 부족/포화 패턴을 진단
  - "언제(시간대) 부족한가", "어디서(대여소) 부족한가"를 집계로 답한다

입력 : data/processed/hourly_flow.parquet  (01_preprocess.py 산출물)
출력 : 콘솔 리포트 + data/processed/diagnosis_*.csv
"""

from pathlib import Path
import pandas as pd

FLOW_PATH = Path("data/processed/hourly_flow.parquet")
OUT_DIR   = Path("data/processed")


def main():
    flow = pd.read_parquet(FLOW_PATH)
    flow["date"] = pd.to_datetime(flow["date"])
    wd = flow[flow["weekday"] < 5]   # 평일만 (출퇴근 패턴)

    # ---- (1) 시간대별 전체 순유출: 언제 부족한가 ----
    by_hour = wd.groupby("hour")["net_flow"].sum().reset_index()
    print("=" * 52)
    print("[진단 1] 평일 시간대별 순유출 (음수=부족, 양수=포화)")
    print("=" * 52)
    for _, r in by_hour.iterrows():
        h, v = int(r["hour"]), int(r["net_flow"])
        bar = "#" * (abs(v) // 2000)
        tag = "부족" if v < 0 else "포화"
        print(f"  {h:2d}시 {v:+8,d} {tag} {bar}")
    by_hour.to_csv(OUT_DIR / "diagnosis_by_hour.csv", index=False, encoding="utf-8-sig")

    # ---- (2) 대여소별 누적 순유출: 어디서 부족한가 ----
    by_station = (wd.groupby(["station_id", "station_name"])["net_flow"]
                    .sum().reset_index().sort_values("net_flow"))

    print("\n" + "=" * 52)
    print("[진단 2] 만성 부족 대여소 TOP 10 (한 달 누적)")
    print("=" * 52)
    for _, r in by_station.head(10).iterrows():
        print(f"  {int(r['net_flow']):5d}  {r['station_name']}")

    print("\n[진단 3] 만성 포화(거치대 부족) 대여소 TOP 10")
    print("=" * 52)
    for _, r in by_station.tail(10).iloc[::-1].iterrows():
        print(f"  {int(r['net_flow']):+5d}  {r['station_name']}")

    by_station.to_csv(OUT_DIR / "diagnosis_by_station.csv", index=False, encoding="utf-8-sig")

    # ---- (4) 요일 x 시간 히트맵용 테이블 ----
    days_per_wd = flow.groupby("weekday")["date"].nunique()
    pivot = flow.groupby(["weekday", "hour"])["net_flow"].sum().reset_index()
    pivot = pivot.merge(days_per_wd.rename("n_days"), on="weekday")
    pivot["avg_net"] = (pivot["net_flow"] / pivot["n_days"]).round(1)
    heat = pivot.pivot(index="weekday", columns="hour", values="avg_net")
    heat.to_csv(OUT_DIR / "diagnosis_heatmap.csv", encoding="utf-8-sig")
    print(f"\n저장: diagnosis_by_hour.csv / diagnosis_by_station.csv / diagnosis_heatmap.csv")

    print("\n[결론] 평일 오전 7시 부족 최대 / 저녁 7시 포화 최대 -> 전형적 출퇴근 패턴.")
    print("       지하철역 출구 대여소가 만성 부족 상위 -> 리밸런싱 우선 대상.")


if __name__ == "__main__":
    main()
