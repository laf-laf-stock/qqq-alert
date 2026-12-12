"""백테스트: 100주선/200주선 분할 매수 + 과열 분할 매도 (TQQQ, SOXL).

전략 요약
  - 보유분의 일부(현금화용 20/30/50%)만 매매하고, 나머지(코어)는 계속 보유해요.
  - 매도: 과열 신호가 단계별로 켜질 때마다 현금화용 몫의 1/3씩 팔아요(단계당 사이클에 한 번).
  - 매수: 주봉 종가가 100주선 아래면 10%, 20%, 200주선 아래면 40%, 20%, 10%씩 분할 매수해요.
          다음 주 시가가 직전 주 종가보다 높으면 그 주는 건너뛰고, 그 회차는 다음 주로 넘어가요.
  - 가격이 100주선 위로 회복하면 매수 사이클이 끝나고 매도 단계가 다시 활성화돼요.

실행 가정(보수적): 신호는 주봉 종가에서 확인하고, 체결은 다음 주 시가에서 해요.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# ----------------------------- 설정 -----------------------------
TICKERS = ["TQQQ", "SOXL"]
PORTIONS = [0.20, 0.30, 0.50]                    # 현금화용(매매하는 몫) 비율
BUY_WEIGHTS = [0.10, 0.20, 0.40, 0.20, 0.10]     # 사이클 시작 시점 현금 대비 회차별 비율
BUY_MA = ["ma100", "ma100", "ma200", "ma200", "ma200"]   # 회차별 조건: 이 이평선 아래일 때만 매수
FEE = 0.001                                      # 매매 1회당 비용(수수료+슬리피지) 0.1%
MIN_HISTORY = 104                                # 이격도 분위수 계산에 필요한 최소 주 수
RSI_PERIOD = 14
KST = timezone(timedelta(hours=9))


# ----------------------------- 지표 -----------------------------
def weekly_rsi(close, period=RSI_PERIOD):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def expected_week_start(now_utc):
    """마감이 끝난 가장 최근 주의 월요일 (알림 스크립트와 같은 기준)."""
    monday = (now_utc - timedelta(days=now_utc.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0)
    if now_utc < monday + timedelta(days=4, hours=21, minutes=30):
        monday -= timedelta(days=7)
    return monday.date()


def build_features(df):
    """주봉 시가/종가 표(df)에서 전략에 필요한 지표를 계산해요."""
    c = df["Close"]
    F = {"dates": df.index,
         "open": df["Open"].to_numpy(float),
         "close": c.to_numpy(float)}
    ma200 = c.rolling(200).mean()
    F["ma100"] = c.rolling(100).mean().to_numpy(float)
    F["ma200"] = ma200.to_numpy(float)
    F["rsi"] = weekly_rsi(c).to_numpy(float)
    F["dist200"] = (c / ma200 - 1).to_numpy(float)
    F["dd52"] = (c / c.rolling(52, min_periods=1).max() - 1).to_numpy(float)

    # 이격도 분위수: 그 시점까지의 데이터만 사용해요 (미래 정보 사용 금지)
    d = F["dist200"]
    for q in (80, 90, 95):
        F[f"p{q}"] = np.full(len(d), np.nan)
    for t in range(len(d)):
        h = d[: t + 1]
        h = h[~np.isnan(h)]
        if len(h) >= MIN_HISTORY:
            for q in (80, 90, 95):
                F[f"p{q}"][t] = np.percentile(h, q)
    valid = np.where(~np.isnan(F["p80"]))[0]
    if len(valid) == 0:
        raise RuntimeError("백테스트에 쓸 데이터가 부족해요.")
    F["start"] = int(valid[0])   # 모든 지표가 준비된 첫 주 → 모든 전략이 같은 기간을 써요
    return F


# ----------------------------- 매도 규칙 -----------------------------
def ge(key, v):
    return lambda F, t: bool(F[key][t] >= v)


def le(key, v):
    return lambda F, t: bool(F[key][t] <= v)


def ge_f(key, other):
    return lambda F, t: bool(F[key][t] >= F[other][t])


def both(a, b):
    return lambda F, t: bool(a(F, t) and b(F, t))


# 각 규칙은 3단계예요. 단계가 켜질 때마다 현금화용 몫의 1/3씩 팔아요.
SELL_RULES = {
    "RSI 단계(70/75/80)": [ge("rsi", 70), ge("rsi", 75), ge("rsi", 80)],
    "이격도 상위(80/90/95%)": [ge_f("dist200", "p80"), ge_f("dist200", "p90"), ge_f("dist200", "p95")],
    "고점대비 낙폭(-20/-30/-40%)": [le("dd52", -0.20), le("dd52", -0.30), le("dd52", -0.40)],
    "과열+꺾임 조합": [both(ge("rsi", 70), ge_f("dist200", "p80")),
                      both(ge("rsi", 75), ge_f("dist200", "p90")),
                      le("dd52", -0.25)],
}


# ----------------------------- 시뮬레이션 -----------------------------
def stats(eq, dates, cash_w, buys, sells):
    eq = np.asarray(eq, float)
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"final": float(eq[-1] / eq[0]), "cagr": float(cagr), "mdd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
            "cash_avg": float(np.mean(cash_w)) if len(cash_w) else 0.0,
            "buys": buys, "sells": sells}


def buy_and_hold(F):
    i0 = F["start"]
    O, C = F["open"], F["close"]
    sh = 100.0 * (1 - FEE) / O[i0 + 1]
    eq = sh * C[i0 + 1:]
    return stats(eq, F["dates"][i0 + 1:], np.zeros(len(eq)), 0, 0)


def simulate(F, rungs, portion, log=False):
    O, C = F["open"], F["close"]
    n, i0 = len(C), F["start"]
    sh0 = 100.0 * (1 - FEE) / O[i0 + 1]          # 시작: 전액 보유
    core, tac = sh0 * (1 - portion), sh0 * portion
    cash = 0.0
    phase = "HOLD"
    fired, base = [False] * len(rungs), tac
    budget, k = 0.0, 0
    buys = sells = 0
    trades = []

    eq = [(core + tac) * C[i0 + 1] + cash]
    cash_w = [cash / eq[0]]
    for t in range(i0 + 1, n - 1):
        c, o_next = C[t], O[t + 1]
        # 1) 국면 전환 (주봉 종가 기준)
        if phase == "HOLD" and c < F["ma100"][t]:
            phase, budget, k = "BUY", cash, 0
        elif phase == "BUY" and c >= F["ma100"][t]:
            phase, fired, base = "HOLD", [False] * len(rungs), tac
        # 2) 주문 (다음 주 시가에 체결)
        if phase == "BUY":
            if k < len(BUY_WEIGHTS) and cash > 1e-9:
                ma = F[BUY_MA[k]][t]
                if ma == ma and c < ma and o_next <= c:      # 직전 종가보다 높으면 건너뜀
                    amt = min(budget * BUY_WEIGHTS[k], cash)
                    tac += amt * (1 - FEE) / o_next
                    cash -= amt
                    k += 1
                    buys += 1
                    if log:
                        trades.append((str(F["dates"][t + 1].date()), "BUY", k, o_next, amt))
        else:
            frac = 0.0
            for j, rule in enumerate(rungs):
                if not fired[j] and rule(F, t):
                    fired[j] = True
                    frac += 1.0 / len(rungs)
            if frac > 0 and tac > 1e-12:
                qty = min(tac, base * frac)
                tac -= qty
                cash += qty * o_next * (1 - FEE)
                sells += 1
                if log:
                    trades.append((str(F["dates"][t + 1].date()), "SELL", frac, o_next, qty * o_next))
        assert cash >= -1e-9 and tac >= -1e-12, "현금이나 보유 수량이 음수가 됐어요."
        v = (core + tac) * C[t + 1] + cash
        eq.append(v)
        cash_w.append(cash / v)

    res = stats(eq, F["dates"][i0 + 1:], cash_w, buys, sells)
    if log:
        res["trades"] = trades
    return res


def run_all(frames):
    results, meta = [], {}
    for ticker, df in frames.items():
        F = build_features(df)
        results.append({"ticker": ticker, "rule": "Buy & Hold", "portion": None, **buy_and_hold(F)})
        for portion in PORTIONS:
            for name, rungs in SELL_RULES.items():
                results.append({"ticker": ticker, "rule": name, "portion": portion,
                                **simulate(F, rungs, portion)})
        s = F["start"] + 1
        meta[ticker] = {"start": str(F["dates"][s].date()), "end": str(F["dates"][-1].date()),
                        "weeks": int(len(F["dates"]) - s)}
    return results, meta


# ----------------------------- 보고서 -----------------------------
def pct(x, sign=False):
    return (f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%")


def render_markdown(results, meta, errors):
    L = ["# 백테스트 결과: 100/200주선 분할 매수 + 과열 분할 매도", "",
         f"생성: {datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "## 사용한 규칙", "",
         "- **현금화용 몫**: 보유분 중 20/30/50%만 매매하고 나머지는 계속 보유해요.",
         "- **매도**: 과열 신호가 3단계로 켜질 때마다 현금화용 몫의 1/3씩 팔아요. 단계당 사이클에 한 번만 팔아요.",
         "- **매수**: 주봉 종가가 100주선 아래면 10%, 20%, 200주선 아래면 40%, 20%, 10%를 매주 분할 매수해요. "
         "(비율은 사이클 시작 시점 현금 기준)",
         "- **건너뛰기**: 다음 주 시가가 직전 주 종가보다 높으면 그 주는 사지 않고 그 회차를 다음 주로 넘겨요.",
         "- **사이클 종료**: 종가가 100주선 위로 회복하면 남은 매수를 멈추고 매도 단계를 다시 활성화해요.",
         f"- **비용**: 거래 1회당 {FEE * 100:.1f}% 반영. 세금과 현금 이자는 반영하지 않았어요.", ""]
    for ticker, m in meta.items():
        L += [f"## {ticker}  ({m['start']} ~ {m['end']}, {m['weeks']}주)", "",
              "| 매도 규칙 | 현금화용 | 최종 배수 | 연수익률 | 최대낙폭 | 평균 현금비중 | 매수 | 매도 |",
              "|---|---|---|---|---|---|---|---|"]
        rows = [r for r in results if r["ticker"] == ticker]
        bh = next(r for r in rows if r["rule"] == "Buy & Hold")
        L.append(f"| **Buy & Hold** | – | x{bh['final']:.1f} | {pct(bh['cagr'])} | {pct(bh['mdd'])} | 0% | – | – |")
        for portion in PORTIONS:
            for r in [x for x in rows if x["portion"] == portion]:
                L.append(f"| {r['rule']} | {int(portion * 100)}% | x{r['final']:.1f} | "
                         f"{pct(r['cagr'])} ({pct(r['cagr'] - bh['cagr'], True)}p) | "
                         f"{pct(r['mdd'])} ({pct(r['mdd'] - bh['mdd'], True)}p) | "
                         f"{r['cash_avg'] * 100:.0f}% | {r['buys']} | {r['sells']} |")
        strat = [x for x in rows if x["portion"] is not None]
        best = max(strat, key=lambda r: r["cagr"])
        safest = max(strat, key=lambda r: r["mdd"])
        beat = sum(1 for r in strat if r["cagr"] > bh["cagr"])
        L += ["", f"- 연수익률이 Buy & Hold보다 높은 조합: {beat}/{len(strat)}개",
              f"- 연수익률 1위: {best['rule']} / 현금화용 {int(best['portion'] * 100)}% "
              f"({pct(best['cagr'])}, 최대낙폭 {pct(best['mdd'])})",
              f"- 최대낙폭이 가장 작은 조합: {safest['rule']} / 현금화용 {int(safest['portion'] * 100)}% "
              f"({pct(safest['mdd'])}, 연수익률 {pct(safest['cagr'])})", ""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += ["## 해석할 때 주의할 점", "",
          "- 주봉 종가 기준 낙폭이라 주중에 실제로 겪는 낙폭은 더 커요.",
          "- 체결은 다음 주 시가로 가정했어요. 실제 지정가 주문은 주중 저점에서 체결되는 경우가 있어 결과가 달라질 수 있어요.",
          "- TQQQ와 SOXL은 2010년 상장이라 큰 하락 사이클이 몇 번 없어요. 표본이 작아서 과적합에 주의하세요.",
          "- 닷컴 버블이나 2008년 같은 장기 약세장은 포함되지 않았어요.",
          "- 이격도 분위수는 그 시점까지의 데이터만 써서 계산했어요(미래 정보 없음).",
          "- 이 결과는 투자 조언이 아니라 규칙을 비교하기 위한 참고 자료예요.", ""]
    return "\n".join(L)


def telegram_summary(results, meta, errors):
    lines = ["📊 백테스트 완료 (자세한 표는 저장소 docs/backtest.md)"]
    for ticker in meta:
        rows = [r for r in results if r["ticker"] == ticker]
        bh = next(r for r in rows if r["rule"] == "Buy & Hold")
        strat = [x for x in rows if x["portion"] is not None]
        best = max(strat, key=lambda r: r["cagr"])
        safest = max(strat, key=lambda r: r["mdd"])
        lines += ["", f"[{ticker}] Buy&Hold 연 {pct(bh['cagr'])} / 낙폭 {pct(bh['mdd'])}",
                  f"· 수익 1위: {best['rule']} {int(best['portion'] * 100)}% → 연 {pct(best['cagr'])} / 낙폭 {pct(best['mdd'])}",
                  f"· 낙폭 최소: {safest['rule']} {int(safest['portion'] * 100)}% → 연 {pct(safest['cagr'])} / 낙폭 {pct(safest['mdd'])}"]
    lines += [""] + [f"❌ {e}" for e in errors]
    return "\n".join(lines)


def send_telegram(text):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("텔레그램 설정이 없어 화면에만 출력합니다.\n" + text)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    with urllib.request.urlopen(url, data=data, timeout=30) as r:
        print("텔레그램 전송 결과:", r.status)


# ----------------------------- 실행 -----------------------------
def fetch(ticker, expected):
    df = yf.download(ticker, period="max", interval="1wk", auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "Close"]].dropna()
    df = df[[d.date() <= expected for d in df.index]]     # 아직 끝나지 않은 주 제외
    if len(df) < 200 + MIN_HISTORY + 20:
        raise RuntimeError("백테스트에 필요한 기간이 부족해요.")
    return df


def main():
    expected = expected_week_start(datetime.now(timezone.utc))
    frames, errors = {}, []
    for t in TICKERS:
        try:
            frames[t] = fetch(t, expected)
        except Exception as e:
            errors.append(f"{t}: {e}")
    if not frames:
        send_telegram("❌ 백테스트 실패: " + " / ".join(errors))
        sys.exit(1)

    results, meta = run_all(frames)
    md = render_markdown(results, meta, errors)
    os.makedirs("docs", exist_ok=True)
    with open("docs/backtest.md", "w", encoding="utf-8") as fp:
        fp.write(md)
    with open("docs/backtest.json", "w", encoding="utf-8") as fp:
        json.dump({"meta": meta, "results": results}, fp, ensure_ascii=False)
    print(md)
    send_telegram(telegram_summary(results, meta, errors))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        send_telegram(f"❌ 백테스트 오류: {e}")
        raise
