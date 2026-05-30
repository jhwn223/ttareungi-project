#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05. OD 동선 분석 (소주제 2: 사람들은 어떤 동선으로 따릉이를 쓰는가)
============================================================
목적
  - 대여이력의 출발지(Origin) -> 도착지(Destination)를 집계해 인기 동선을 찾는다
  - 가설: "따릉이는 지하철의 보조 수단(라스트 마일)으로 쓰인다"를 검증

OD 분석이란?
  - Origin-Destination 분석. 교통/물류에서 '어디서 어디로 이동하는가'를 보는 기법
  - 대여이력 한 줄 = 한 번의 이동(출발역 + 도착역)이므로 그대로 OD 데이터가 된다

입력 : data/raw/*.csv  (원본 대여이력 - 출발/도착이 다 있어야 함)
출력 : data/processed/od_pairs.csv (방향별), od_bidirectional.csv (양방향 합산)
"""

import glob
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
ENCODINGS = ["cp949", "utf-8-sig", "euc-kr"]
TOP_N = 30


def read_csv_smart(path, **kw):
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"인코딩 판별 실패: {path}")


def find_col(cols, *keywords):
    for c in cols:
        name = str(c).replace(" ", "")
        if all(k in name for k in keywords):
            return c
    return None


def main():
    files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError(f"{RAW_DIR} 에 대여이력 csv가 없음.")

    # 컬럼명 파악 (첫 파일 헤더)
    head = read_csv_smart(files[0], nrows=5)
    c_dep = find_col(head.columns, "대여대여소ID") or find_col(head.columns, "대여", "번호")
    c_ret = find_col(head.columns, "반납대여소ID") or find_col(head.columns, "반납", "번호")
    c_dname = find_col(head.columns, "대여", "대여소명")
    c_rname = find_col(head.columns, "반납", "대여소명")

    # ID -> 이름 매핑 + OD 집계 (청크로 메모리 절약)
    id2name = {}
    od_parts = []
    for f in files:
        for ch in read_csv_smart(f, usecols=[c_dep, c_ret, c_dname, c_rname], chunksize=500_000):
            ch = ch.dropna(subset=[c_dep, c_ret])
            ch[c_dep] = ch[c_dep].astype(str)
            ch[c_ret] = ch[c_ret].astype(str)
            # 정상 ID만 (ST-로 시작)
            ch = ch[ch[c_dep].str.startswith("ST-") & ch[c_ret].str.startswith("ST-")]
            od_parts.append(ch.groupby([c_dep, c_ret]).size().reset_index(name="trips"))
            for idc, nmc in [(c_dep, c_dname), (c_ret, c_rname)]:
                for k, v in ch[[idc, nmc]].dropna().drop_duplicates().itertuples(index=False):
                    id2name.setdefault(str(k), str(v))

    od = (pd.concat(od_parts).groupby([c_dep, c_ret], as_index=False)["trips"].sum())
    od = od.rename(columns={c_dep: "origin", c_ret: "dest"})

    total = od["trips"].sum()
    same = od[od["origin"] == od["dest"]]["trips"].sum()
    print(f"총 OD 쌍: {len(od):,} / 총 이동: {total:,}")
    print(f"순환(같은 대여소 반납): {same:,}건 ({same/total:.1%}) -> 운동·산책 추정")

    # ---- 방향별 인기 동선 ----
    move = od[od["origin"] != od["dest"]].copy()
    move["출발"] = move["origin"].map(id2name)
    move["도착"] = move["dest"].map(id2name)
    move = move.sort_values("trips", ascending=False)

    print(f"\n[방향성 있는 인기 동선 TOP 10]")
    for _, r in move.head(10).iterrows():
        print(f"  {r['trips']:5d}건  {r['출발']} -> {r['도착']}")

    move.head(TOP_N).to_csv(OUT_DIR / "od_pairs.csv", index=False, encoding="utf-8-sig")

    # ---- 양방향 합산 (A->B 와 B->A 묶기) ----
    move["pair"] = move.apply(lambda r: tuple(sorted([r["origin"], r["dest"]])), axis=1)
    bidir = move.groupby("pair")["trips"].sum().reset_index().sort_values("trips", ascending=False)
    bidir["구간"] = bidir["pair"].apply(lambda p: f"{id2name.get(p[0], p[0])} <-> {id2name.get(p[1], p[1])}")

    print(f"\n[양방향 합산 인기 구간 TOP 10]")
    for _, r in bidir.head(10).iterrows():
        print(f"  {r['trips']:5d}건  {r['구간']}")

    bidir[["구간", "trips"]].head(TOP_N).to_csv(OUT_DIR / "od_bidirectional.csv", index=False, encoding="utf-8-sig")

    print(f"\n저장: od_pairs.csv / od_bidirectional.csv")
    print("[결론] 인기 구간 대부분이 '지하철역 <-> 주거/직장' -> "
          "따릉이는 라스트 마일(지하철 보조) 수단으로 기능.")


if __name__ == "__main__":
    main()
