#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04. 부족 예측 모델 (날씨 피처 포함)
============================================================
문제 : 대여소가 특정 시간대에 '심한 부족'(net_flow <= -3)을 겪을지 이진 분류

이 스크립트가 다루는 핵심 4가지
  1) 시간 기반 split  : 시계열 누수 방지 (랜덤 split 금지)
  2) train 통계만 사용 : 대여소 평균을 train에서만 계산해 test에 적용
  3) 불균형 평가      : 정확도 대신 precision/recall/F1/AUC
  4) 피처 점증 비교   : 기본 -> +lag -> +weather 순으로 효과 측정

입력 : data/processed/flow_weather.parquet  (없으면 hourly_flow.parquet 사용)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

WEATHER_PATH = Path("data/processed/flow_weather.parquet")
PLAIN_PATH   = Path("data/processed/hourly_flow.parquet")
SPLIT_DATE   = pd.Timestamp("2025-01-25")
SHORTAGE_TH  = -3


# ---------------------- 피처 ----------------------
def add_features(flow):
    flow = flow.copy()
    flow["date"] = pd.to_datetime(flow["date"])
    flow["ts"]   = flow["date"] + pd.to_timedelta(flow["hour"], unit="h")
    flow = flow.sort_values(["station_id", "ts"]).reset_index(drop=True)

    flow["is_shortage"] = (flow["net_flow"] <= SHORTAGE_TH).astype(int)
    flow["hour_sin"] = np.sin(2 * np.pi * flow["hour"] / 24)
    flow["hour_cos"] = np.cos(2 * np.pi * flow["hour"] / 24)
    flow["is_weekend"] = (flow["weekday"] >= 5).astype(int)
    flow["is_rush_am"] = flow["hour"].isin([7, 8]).astype(int)
    flow["is_rush_pm"] = flow["hour"].isin([17, 18, 19]).astype(int)

    g = flow.groupby("station_id")["net_flow"]
    flow["lag1"] = g.shift(1)
    flow["lag2"] = g.shift(2)
    flow["lag3"] = g.shift(3)
    flow["lag_sum3"] = flow[["lag1", "lag2", "lag3"]].sum(axis=1)
    flow[["lag1", "lag2", "lag3", "lag_sum3"]] = \
        flow[["lag1", "lag2", "lag3", "lag_sum3"]].fillna(0)

    # 날씨가 있으면 파생 피처 추가
    if "temp" in flow.columns:
        flow["is_rain"] = (flow["precip"].fillna(0) > 0).astype(int)
        flow[["temp", "wind", "humidity"]] = flow[["temp", "wind", "humidity"]].fillna(
            flow[["temp", "wind", "humidity"]].mean())
        flow["precip"] = flow["precip"].fillna(0)
    return flow


def time_split(flow, feature_groups):
    train = flow[flow["date"] < SPLIT_DATE].copy()
    test  = flow[flow["date"] >= SPLIT_DATE].copy()

    sh = (train.groupby(["station_id", "hour"])["net_flow"]
                .mean().rename("station_hour_avg").reset_index())
    sa = (train.groupby("station_id")["net_flow"]
                .mean().rename("station_avg").reset_index())
    train = train.merge(sh, on=["station_id", "hour"], how="left").merge(sa, on="station_id", how="left")
    test  = test.merge(sh, on=["station_id", "hour"], how="left").merge(sa, on="station_id", how="left")
    fh, fa = train["station_hour_avg"].mean(), train["station_avg"].mean()
    for d in (train, test):
        d["station_hour_avg"] = d["station_hour_avg"].fillna(fh)
        d["station_avg"]      = d["station_avg"].fillna(fa)
    return train, test


# ---------------------- 평가 ----------------------
def evaluate(name, yt, yp, yprob, store):
    m = dict(accuracy=accuracy_score(yt, yp),
             precision=precision_score(yt, yp, zero_division=0),
             recall=recall_score(yt, yp, zero_division=0),
             f1=f1_score(yt, yp, zero_division=0),
             auc=roc_auc_score(yt, yprob))
    store[name] = m
    tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
    print(f"\n[{name}]")
    print(f"  P={m['precision']:.3f}  R={m['recall']:.3f}  "
          f"F1={m['f1']:.3f}  AUC={m['auc']:.3f}  (FP={fp:,})")


def run_rf(train, test, feats, label, store):
    rf = RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=20,
                                class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(train[feats], train["is_shortage"])
    evaluate(label, test["is_shortage"], rf.predict(test[feats]),
             rf.predict_proba(test[feats])[:, 1], store)
    return rf


# ---------------------- 메인 ----------------------
def main():
    path = WEATHER_PATH if WEATHER_PATH.exists() else PLAIN_PATH
    has_weather = path == WEATHER_PATH
    print(f"데이터: {path.name}  (날씨 {'포함' if has_weather else '없음'})")

    flow = add_features(pd.read_parquet(path))
    train, test = time_split(flow, None)

    base = ["hour_sin", "hour_cos", "weekday", "is_weekend", "is_rush_am",
            "is_rush_pm", "station_hour_avg", "station_avg"]
    lag  = ["lag1", "lag2", "lag3", "lag_sum3"]
    wx   = ["temp", "precip", "wind", "humidity", "is_rain"] if has_weather else []

    Xtr, ytr = train[base], train["is_shortage"]
    Xte, yte = test[base],  test["is_shortage"]

    store = {}

    # 베이스라인 (로지스틱)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    evaluate("로지스틱(기본)", yte, lr.predict(sc.transform(Xte)),
             lr.predict_proba(sc.transform(Xte))[:, 1], store)

    # 점증 비교: RF가 피처를 더할수록 좋아지는지
    run_rf(train, test, base, "RF 기본", store)
    rf_lag = run_rf(train, test, base + lag, "RF +lag", store)
    if wx:
        rf_all = run_rf(train, test, base + lag + wx, "RF +lag+weather", store)
        fi = pd.Series(rf_all.feature_importances_, index=base + lag + wx).sort_values(ascending=False)
        print("\n[피처 중요도 TOP 10]")
        print(fi.head(10).round(3).to_string())

    print("\n* 피처를 더할수록 AUC가 오르면 그 피처가 유효하다는 증거.")


if __name__ == "__main__":
    main()
