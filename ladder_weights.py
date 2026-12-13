"""매수 7단계 비율 비교: 104주선 아래 사이클마다 비율 후보가 어떤 결과를 냈는지 보여줘요.

사이클: 주봉 종가가 104주선 아래로 내려오면 시작(기준가=그 주 종가), 다시 104주선 위로 올라오면 끝.
매수: 종가가 기준가 x 0.9^k 이하가 된 주의 다음 주 시가에 k단계 매수(비용 0.1%).
평가: 사이클이 끝난 주의 종가(진행 중이면 마지막 종가). 안 쓴 예산은 현금(이자 0)으로 둬요.
"""
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest2 as b2

STEP, FEE, N = 0.10, b2.FEE, 7
CANDS = {
    "지금 (10/20/30/40/100/200/400)": [10, 20, 30, 40, 100, 200, 400],
    "균등 (각 1/7)": [1] * 7,
    "점점 증가 (1/2/3/4/5/6/7)": [1, 2, 3, 4, 5, 6, 7],
    "앞쪽 몰림 (400/200/100/40/30/20/10)": [400, 200, 100, 40, 30, 20, 10],
    "앞 4단계만 균등": [1, 1, 1, 1, 0, 0, 0],
    "깊은 3단계만 (5·6·7단계)": [0, 0, 0, 0, 1, 1, 1],
    "7단계에만": [0, 0, 0, 0, 0, 0, 1],
}
pct = b2.pct


def find_cycles(df):
    c = df["Close"].to_numpy(float)
    o = df["Open"].to_numpy(float)
    ms = df["Close"].rolling(b2.MA_S).mean().to_numpy(float)
    cycles, t, n = [], 0, len(c)
    while t < n:
        if ms[t] == ms[t] and c[t] < ms[t] and (t == 0 or c[t - 1] >= ms[t - 1] or ms[t - 1] != ms[t - 1]):
            ref, e = c[t], None
            for j in range(t + 1, n):
                if c[j] >= ms[j]:
                    e = j
                    break
            end = e if e is not None else n - 1
            lvl_hit = {}                                 # 단계 → 체결 주(인덱스)
            for j in range(t, end + 1):
                for k in range(1, N + 1):
                    if k not in lvl_hit and c[j] <= ref * (1 - STEP) ** k and j + 1 <= end:
                        lvl_hit[k] = j + 1
            cycles.append({"start": df.index[t].date(), "end": df.index[end].date(), "weeks": end - t,
                           "ref": ref, "depth": float(c[t:end + 1].min() / ref - 1), "ongoing": e is None,
                           "levels": len(lvl_hit), "hit": lvl_hit, "close_end": c[end]})
            if e is None:
                break
            t = e
        else:
            t += 1
    return cycles, o


def evaluate(cyc, opens, w):
    tot = float(sum(w))
    fr = [x / tot for x in w]
    spent = shares = 0.0
    for k, wk in enumerate(fr, start=1):
        if k in cyc["hit"] and wk > 0:
            spent += wk
            shares += wk * (1 - FEE) / opens[cyc["hit"][k]]
    value = shares * cyc["close_end"] * (1 - FEE)
    total = value + (1 - spent)
    return total - 1, spent, (value / spent - 1 if spent > 0 else float("nan"))


def run(name, df):
    cycles, opens = find_cycles(df)
    rows = []
    for cyc in cycles:
        rows.append({"cyc": cyc, "res": {k: evaluate(cyc, opens, w) for k, w in CANDS.items()}})
    return rows


def render(all_rows, notes, errors):
    L = ["# 매수 7단계 비율 비교", "", f"생성: {datetime.now(b2.KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "- 사이클: 주봉 종가가 104주선 아래로 내려오면 시작, 위로 올라오면 끝. 기준가는 시작 주 종가.",
         "- 단계 가격은 기준가 x 0.9^k (k=1~7). 체결은 신호 다음 주 시가, 비용 0.1%.",
         "- 사이클 수익률 = (산 주식의 사이클 종료 시점 가치 + 안 쓴 예산) / 예산 - 1. 안 쓴 예산은 이자 없는 현금이에요.",
         "- **사이클 수가 적어요(종목당 수 개~십수 개).** 한두 번의 큰 하락이 결과를 좌우해요. 어느 한 비율이 '정답'이라는 뜻이 아니에요.", ""]
    L += [f"- {x}" for x in notes] + [""]
    for name, rows in all_rows.items():
        L += [f"## {name}", "", "### 사이클 목록", ""]
        tbl = [[r["cyc"]["start"], r["cyc"]["end"] if not r["cyc"]["ongoing"] else "진행 중", r["cyc"]["weeks"],
                f"{r['cyc']['ref']:,.2f}", pct(r["cyc"]["depth"]), r["cyc"]["levels"]] for r in rows]
        L += b2.md_table(["시작", "끝", "기간(주)", "기준가", "최대 하락(기준가 대비)", "도달 단계"], tbl) + [""]
        if not rows:
            continue
        act = [r for r in rows if r["cyc"]["levels"] >= 1]
        L += [f"### 비율 후보별 결과 (사이클 수익률 = 예산 대비, 1단계 이상 도달한 {len(act)}개 사이클만)", "",
              "1단계(-10%)에도 못 간 사이클은 매수가 없어서 모든 비율이 같으므로 뺐어요.", ""]
        out = []
        for k in CANDS:
            if not act:
                break
            rets = np.array([r["res"][k][0] for r in act])
            used = np.array([r["res"][k][1] for r in act])
            out.append([k, len(rets), pct(rets.mean()), pct(float(np.median(rets))), pct(rets.min()), pct(rets.max()),
                        f"{used.mean() * 100:.0f}%", f"{int((rets > 0).sum())}/{len(rets)}"])
        L += b2.md_table(["비율", "사이클 수", "평균", "중앙값", "최악", "최고", "예산 평균 사용률", "수익 낸 사이클"], out) + [""]
        L += ["<details><summary>사이클별 수익률</summary>", ""]
        head = ["시작"] + list(CANDS)
        body = [[r["cyc"]["start"]] + [pct(r["res"][k][0]) for k in CANDS] for r in rows if r["cyc"]["levels"] >= 1]
        L += b2.md_table(head, body) + ["", "</details>", ""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += ["## 읽을 때 주의할 점", "",
          "- 사이클 종료(104주선 회복) 시점 종가로 평가해서, 회복 후 더 오른 부분은 포함하지 않아요.",
          "- 3배 가상 데이터는 근사값이에요. 투자 조언이 아니에요.", ""]
    return "\n".join(L)


def telegram_summary(all_rows, errors):
    lines = ["📊 매수 7단계 비율 비교 완료 (docs/ladder_weights.md)", ""]
    for name, rows in all_rows.items():
        lines.append(f"{name}: 1단계 이상 도달한 사이클 {sum(1 for r in rows if r['cyc']['levels'] >= 1)}개")
        for k in CANDS:
            rets = [r["res"][k][0] for r in rows if r["cyc"]["levels"] >= 1]
            if rets:
                lines.append(f"· {k.split(' (')[0]}: 평균 {pct(float(np.mean(rets)))}, 최악 {pct(min(rets))}")
    return "\n".join(lines + [""] + [f"❌ {x}" for x in errors])


def main():
    expected = b2.expected_week_start(datetime.now(timezone.utc))
    datasets, checks, notes, errors = b2.load_datasets(expected, "3x")
    use = {k: v for k, v in datasets.items() if k.startswith("SOXL") or k.startswith("SOX ")}
    if not use:
        b2.send_telegram("❌ 비율 비교 실패: " + " / ".join(errors))
        sys.exit(1)
    all_rows = {k: run(k, v) for k, v in use.items()}
    md = render(all_rows, notes, errors)
    os.makedirs("docs", exist_ok=True)
    with open("docs/ladder_weights.md", "w", encoding="utf-8") as fp:
        fp.write(md)
    print(md)
    b2.send_telegram(telegram_summary(all_rows, errors))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        b2.send_telegram(f"❌ 비율 비교 오류: {e}")
        raise
