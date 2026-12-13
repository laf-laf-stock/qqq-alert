"""백테스트 2: 104/208주선 + 매수 규칙 비교 + 안정성 점검 + 가상 3배(NDX, SOX) + 세금.

전략 요약
  - 보유분의 일부(현금화용 20/30/50%)만 매매하고 나머지(코어)는 계속 보유해요.
  - 매도: 과열 신호가 3단계로 켜질 때마다 현금화용 몫의 1/3씩 팔아요(단계당 사이클에 한 번).
  - 매수 사이클: 주봉 종가가 104주선 아래로 내려가면 시작, 다시 104주선 위로 올라오면 끝나요.
  - 매수 규칙 (사이클 시작 시점의 현금을 예산으로 써요)
      A  시간분할   : 매주 10%-20%(104주선 아래) → 40%-20%-10%(208주선 아래). 직전 종가보다 높게 시작하면 건너뜀.
      B1 하락단계   : 사이클 시작 종가 기준, 직전 단계 가격에서 -10%씩 내려갈 때마다 10/20/30/40/100/200/400 (비율)
      B2 하락단계   : 사이클 시작 종가 기준 -10%, -20%, ... -70% 지점마다 같은 비율로 매수
      S  매도만     : 재매수 없음 (대조군. 매수 규칙이 실제로 도움이 되는지 확인용)
  - 신호는 주봉 종가에서 확인하고, 체결은 다음 주 시가에서 해요.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------- 설정 -----------------------------
MA_S, MA_L = 104, 208                 # 이동평균 주 수 (2년, 4년)
PORTIONS = [0.20, 0.30, 0.50]         # 현금화용(매매하는 몫) 비율
FEE = 0.001                           # 매매 1회당 비용(수수료+슬리피지)
RSI_PERIOD = 14
MIN_HISTORY = 104                     # 이격도 분위수 계산에 필요한 최소 주 수
QUANTS = [70, 80, 85, 90, 92, 95, 97]

A_W = [0.10, 0.20, 0.40, 0.20, 0.10]                          # 매수 규칙 A 회차별 비율
LAD_W = [w / 800.0 for w in (10, 20, 30, 40, 100, 200, 400)]  # 매수 규칙 B 단계별 비율(합 800 기준)
LAD_STEP = 0.10                                               # 단계 간격 -10%

LEVERAGE = 3.0                        # 가상 레버리지 배수
EXPENSE = 0.0095                      # 가상 레버리지 연 운용보수
DEFAULT_RF = 0.03                     # 금리 데이터를 못 받을 때 쓸 연 3%

TAX_RATE = 0.22                       # 해외주식 양도소득세율(지방세 포함)
TAX_DEDUCT_KRW = 2_500_000            # 연 기본공제
INITIAL_KRW = 100_000_000             # 시작 투자금(원)으로 가정. 환율 변동은 무시해요.

FAMS = ["RSI", "DIST", "DD", "MIX"]
VARS = ["early", "base", "late"]
BUYS = ["A", "B1", "B2", "S"]
FAM_NAMES = {"RSI": "RSI 단계", "DIST": "이격도 상위", "DD": "고점대비 낙폭", "MIX": "과열+꺾임 조합"}
VAR_NAMES = {"early": "빠르게", "base": "기본", "late": "느리게"}
BUY_NAMES = {"A": "A 시간분할", "B1": "B1 하락단계(복리)", "B2": "B2 하락단계(선형)", "S": "S 매도만"}

RSI_SETS = {"early": (65, 70, 75), "base": (70, 75, 80), "late": (75, 80, 85)}
DIST_SETS = {"early": (70, 80, 90), "base": (80, 90, 95), "late": (85, 92, 97)}
DD_SETS = {"early": (-0.15, -0.25, -0.35), "base": (-0.20, -0.30, -0.40), "late": (-0.25, -0.35, -0.45)}
MIX_SETS = {"early": ((65, 70), (70, 80), -0.20),
            "base": ((70, 80), (75, 90), -0.25),
            "late": ((75, 85), (80, 92), -0.30)}

START_DATES = [("2000-01", "2000-01-01"), ("2007-10", "2007-10-01"),
               ("2018-01", "2018-01-01"), ("2021-11", "2021-11-01")]
KST = timezone(timedelta(hours=9))

# 실행 프리셋: `python backtest2.py 3x` (기본) 또는 `python backtest2.py 2x`
PRESETS = {
    "3x": {"lev": 3.0, "real": ("TQQQ", "SOXL"), "file": "backtest2", "title": "3배: TQQQ, SOXL"},
    "2x": {"lev": 2.0, "real": ("QLD", "USD"), "file": "backtest2_2x", "title": "2배: QLD, USD"},
}


# ----------------------------- 데이터 -----------------------------
def expected_week_start(now_utc):
    """마감이 끝난 가장 최근 주의 월요일 (알림 스크립트와 같은 기준)."""
    monday = (now_utc - timedelta(days=now_utc.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0)
    if now_utc < monday + timedelta(days=4, hours=21, minutes=30):
        monday -= timedelta(days=7)
    return monday.date()


def flat_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def only_complete(df, expected):
    return df[[d.date() <= expected for d in df.index]]


def fetch_weekly(ticker, expected):
    df = yf.download(ticker, period="max", interval="1wk", auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    df = flat_columns(df)[["Open", "Close"]].dropna()
    df = only_complete(df, expected)
    if len(df) < MA_L + MIN_HISTORY + 40:
        raise RuntimeError("백테스트에 필요한 기간이 부족해요.")
    return df


def clean_daily(df):
    """일봉 시가/종가를 정리하고, 시가 품질이 나쁘면 전일 종가로 대체해요."""
    df = flat_columns(df)[["Open", "Close"]].dropna()
    df = df[(df["Open"] > 0) & (df["Close"] > 0)]
    same = float((df["Open"] == df["Close"]).mean())
    note = ""
    if same > 0.30:
        df = df.copy()
        df["Open"] = df["Close"].shift(1)
        df = df.dropna()
        note = f"시가=종가인 날이 {same:.0%}라서 시가를 전일 종가로 대체했어요(갭 효과 없음)."
    return df, note


def fetch_daily(symbol):
    df = yf.download(symbol, period="max", interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"{symbol} 일봉을 가져오지 못했어요.")
    return clean_daily(df)


def fetch_rf():
    """미국 3개월 국채금리(^IRX)로 가상 레버리지의 조달비용을 계산해요. 실패하면 None."""
    try:
        df = flat_columns(yf.download("^IRX", period="max", interval="1d", progress=False))
        s = df["Close"].dropna() / 100.0
        return s if len(s) > 100 else None
    except Exception:
        return None


def make_leveraged(under, rf_annual=None, lev=None, expense=EXPENSE):
    """기초지수 일봉 → 매일 리셋되는 레버리지 일봉(시가/종가). 조달비용과 보수를 차감해요."""
    lev = LEVERAGE if lev is None else lev
    c, o = under["Close"], under["Open"]
    r = c.pct_change()
    if rf_annual is not None:
        rf = rf_annual.reindex(c.index).ffill().bfill().fillna(DEFAULT_RF)
    else:
        rf = pd.Series(DEFAULT_RF, index=c.index)
    cost = (lev - 1) * rf / 252.0 + expense / 252.0
    lr = (lev * r - cost).clip(lower=-0.95)
    lc = (1 + lr.fillna(0.0)).cumprod() * 100.0
    gap = (o / c.shift(1) - 1)
    lo = lc.shift(1) * (1 + (lev * gap).clip(lower=-0.95))
    lo = lo.fillna(lc.shift(1))
    return pd.DataFrame({"Open": lo, "Close": lc}).dropna()


def to_weekly(df):
    """일봉 → 월요일 시작 주봉(시가=첫날 시가, 종가=마지막날 종가)."""
    wk = (df.index - pd.to_timedelta(df.index.weekday, unit="D")).normalize()
    g = df.groupby(wk)
    return pd.DataFrame({"Open": g["Open"].first(), "Close": g["Close"].last()})


def check_synth(real, syn):
    ix = real.index.intersection(syn.index)
    if len(ix) < 100:
        return None
    a, b = real["Close"].loc[ix], syn["Close"].loc[ix]
    yrs = (ix[-1] - ix[0]).days / 365.25
    return {"start": str(ix[0].date()), "end": str(ix[-1].date()), "weeks": int(len(ix)),
            "corr": float(a.pct_change().corr(b.pct_change())),
            "cagr_real": float((a.iloc[-1] / a.iloc[0]) ** (1 / yrs) - 1),
            "cagr_syn": float((b.iloc[-1] / b.iloc[0]) ** (1 / yrs) - 1)}


# ----------------------------- 지표 -----------------------------
def weekly_rsi(close, period=RSI_PERIOD):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def build_features(df):
    c = df["Close"]
    F = {"dates": df.index, "open": df["Open"].to_numpy(float), "close": c.to_numpy(float)}
    F["ma_s"] = c.rolling(MA_S).mean().to_numpy(float)
    ma_l = c.rolling(MA_L).mean()
    F["ma_l"] = ma_l.to_numpy(float)
    F["rsi"] = weekly_rsi(c).to_numpy(float)
    F["dist"] = (c / ma_l - 1).to_numpy(float)
    F["dd52"] = (c / c.rolling(52, min_periods=1).max() - 1).to_numpy(float)

    # 이격도 분위수: 그 시점까지의 데이터만 사용해요 (미래 정보 사용 금지)
    d = F["dist"]
    n = len(d)
    for q in QUANTS:
        F[f"p{q}"] = np.full(n, np.nan)
    for t in range(n):
        h = d[: t + 1]
        h = h[~np.isnan(h)]
        if len(h) >= MIN_HISTORY:
            for q, v in zip(QUANTS, np.percentile(h, QUANTS)):
                F[f"p{q}"][t] = v
    valid = np.where(~np.isnan(F["p80"]))[0]
    if len(valid) == 0:
        raise RuntimeError("백테스트에 쓸 데이터가 부족해요.")
    F["start"] = int(valid[0])
    F["years"] = np.array([x.year for x in df.index])
    F["dates64"] = df.index.values.astype("datetime64[D]")
    for k in ("open", "close", "ma_s", "ma_l", "years"):   # 파이썬 리스트가 반복문에서 더 빨라요
        F[k + "_l"] = F[k].tolist()
    return F


def rung_masks(F, fam, var):
    """매도 3단계 신호를 주(週)별 True/False 리스트로 미리 계산해요."""
    rsi, dist, dd = F["rsi"], F["dist"], F["dd52"]
    with np.errstate(invalid="ignore"):
        if fam == "RSI":
            m = [rsi >= x for x in RSI_SETS[var]]
        elif fam == "DIST":
            m = [dist >= F[f"p{q}"] for q in DIST_SETS[var]]
        elif fam == "DD":
            m = [dd <= x for x in DD_SETS[var]]
        else:
            (r1, q1), (r2, q2), d3 = MIX_SETS[var]
            m = [(rsi >= r1) & (dist >= F[f"p{q1}"]),
                 (rsi >= r2) & (dist >= F[f"p{q2}"]),
                 dd <= d3]
    return [x.tolist() for x in m]


def var_desc(fam, var):
    if fam == "RSI":
        return "RSI " + "/".join(map(str, RSI_SETS[var]))
    if fam == "DIST":
        return "상위 " + "/".join(str(100 - q) for q in DIST_SETS[var]) + "%"
    if fam == "DD":
        return "/".join(str(int(x * 100)) for x in DD_SETS[var]) + "%"
    (r1, q1), (r2, q2), d3 = MIX_SETS[var]
    return f"RSI{r1}&상위{100 - q1}% / RSI{r2}&상위{100 - q2}% / {int(d3 * 100)}%"


# ----------------------------- 시뮬레이션 -----------------------------
def stats(eq, dates, cash_w, buys, sells):
    eq = np.asarray(eq, float)
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    final = float(eq[-1] / eq[0])
    cagr = final ** (1 / years) - 1 if final > 0 else -1.0
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"final": final, "cagr": float(cagr), "mdd": mdd, "years": years,
            "cash_avg": float(np.mean(cash_w)) if len(cash_w) else 0.0,
            "buys": buys, "sells": sells, "v0": float(eq[0])}


def annual_tax(gain_units):
    """한 해의 순양도차익(단위: 시작 100)에 대한 세금(같은 단위). 손실은 이월되지 않아요."""
    scale = INITIAL_KRW / 100.0
    return max(0.0, gain_units * scale - TAX_DEDUCT_KRW) * TAX_RATE / scale


def add_after_tax(res, final_value):
    res["final_at"] = final_value / res["v0"]
    res["cagr_at"] = res["final_at"] ** (1 / res["years"]) - 1 if res["final_at"] > 0 else -1.0


def buy_and_hold(F, i0):
    O, C = F["open"], F["close"]
    sh = 100.0 * (1 - FEE) / O[i0 + 1]
    eq = sh * C[i0 + 1:]
    res = stats(eq, F["dates"][i0 + 1:], np.zeros(len(eq)), 0, 0)
    gross = sh * C[-1] * (1 - FEE)
    add_after_tax(res, gross - annual_tax(gross - 100.0))
    return res


def simulate(F, masks, portion, buy, i0, tax=False, log=False):
    O, C, MS, ML, Y = F["open_l"], F["close_l"], F["ma_s_l"], F["ma_l_l"], F["years_l"]
    n = len(C)
    if n - i0 < 160:
        return None
    sh0 = 100.0 * (1 - FEE) / O[i0 + 1]            # 시작: 전액 보유
    core, tac = sh0 * (1 - portion), sh0 * portion
    core_cost, tac_cost = 100.0 * (1 - portion), 100.0 * portion
    cash = 0.0
    phase, fired, base = "HOLD", [False, False, False], tac
    budget, k, ref, lvl = 0.0, 0, 0.0, 0
    buys = sells = 0
    realized, tax_paid = {}, 0.0
    v0 = (core + tac) * C[i0 + 1]
    eq, cash_w = [v0], [0.0]
    trades = []
    for t in range(i0 + 1, n - 1):
        c, o_next = C[t], O[t + 1]

        # 0) 해가 바뀌면 지난해 양도세를 납부 (현금 → 현금화용 → 코어 순으로 충당)
        if tax and Y[t] != Y[t - 1]:
            due = annual_tax(realized.pop(Y[t - 1], 0.0))
            if due > 0:
                tax_paid += due
                take = min(cash, due)
                cash -= take
                need = due - take
                if need > 1e-12 and tac > 0:
                    q = min(tac, need / c)
                    tac_cost *= (tac - q) / tac
                    tac -= q
                    need -= q * c
                if need > 1e-12 and core > 0:
                    q = min(core, need / c)
                    core_cost *= (core - q) / core
                    core -= q

        # 1) 국면 전환 (주봉 종가 기준)
        ms = MS[t]
        if phase == "HOLD":
            if c < ms:
                phase, budget, k, ref, lvl = "BUY", cash, 0, c, 0
        elif c >= ms:
            phase, fired, base = "HOLD", [False, False, False], tac

        # 2) 주문 (다음 주 시가에 체결)
        if phase == "BUY":
            if buy == "A":
                if k < 5 and cash > 1e-9:
                    ma = ms if k < 2 else ML[t]
                    if ma == ma and c < ma and o_next <= c:      # 직전 종가보다 높으면 건너뜀
                        amt = min(budget * A_W[k], cash)
                        tac += amt * (1 - FEE) / o_next
                        tac_cost += amt
                        cash -= amt
                        k += 1
                        buys += 1
                        if log:
                            trades.append((F["dates"][t + 1], "BUY", k, o_next, amt, ref, c, budget))
            elif buy in ("B1", "B2"):
                while lvl < 7 and cash > 1e-9:
                    trig = ref * (1 - LAD_STEP) ** (lvl + 1) if buy == "B1" else ref * (1 - LAD_STEP * (lvl + 1))
                    if c > trig:
                        break
                    amt = min(budget * LAD_W[lvl], cash)
                    tac += amt * (1 - FEE) / o_next
                    tac_cost += amt
                    cash -= amt
                    lvl += 1
                    buys += 1
                    if log:
                        trades.append((F["dates"][t + 1], "BUY", lvl, o_next, amt, ref, c, budget))
            # buy == "S": 재매수 없음
        else:
            frac = 0.0
            for j in range(3):
                if not fired[j] and masks[j][t]:
                    fired[j] = True
                    frac += 1.0 / 3.0
            if frac > 0 and tac > 1e-12:
                qty = min(tac, base * frac)
                proceeds = qty * o_next * (1 - FEE)
                cost_rm = tac_cost * qty / tac
                tac_cost -= cost_rm
                tac -= qty
                cash += proceeds
                sells += 1
                if tax:
                    y = Y[t + 1]
                    realized[y] = realized.get(y, 0.0) + proceeds - cost_rm
                if log:
                    trades.append((F["dates"][t + 1], "SELL", frac, o_next, proceeds, ref, c, 0.0))

        assert cash >= -1e-9 and tac >= -1e-12 and core >= -1e-12, "현금이나 보유 수량이 음수가 됐어요."
        v = (core + tac) * C[t + 1] + cash
        eq.append(v)
        cash_w.append(cash / v)

    res = stats(eq, F["dates"][i0 + 1:], cash_w, buys, sells)
    if tax:                                          # 마지막 시점에 전부 팔았다고 가정한 세후 가치
        gross = (core + tac) * C[-1] * (1 - FEE)
        g = realized.get(Y[-1], 0.0) + gross - (core_cost + tac_cost)
        due = annual_tax(g)
        add_after_tax(res, gross + cash - due)
        res["tax_paid"] = tax_paid + due
    if log:
        res["trades"] = trades
        res["eq"] = eq
        res["eq_dates"] = list(F["dates"][i0 + 1:])
    return res


# ----------------------------- 실험 실행 -----------------------------
def start_points(F):
    pts = [("처음", F["start"])]
    n = len(F["close"])
    for label, d in START_DATES:
        ix = int(np.searchsorted(F["dates64"], np.datetime64(d)))
        if ix > F["start"] + 4 and n - ix >= 160:
            pts.append((label, ix))
    return pts


def run_dataset(name, df, R, BH, T):
    F = build_features(df)
    cache = {(f, v): rung_masks(F, f, v) for f in FAMS for v in VARS}
    pts = start_points(F)
    idx = {}
    for label, i0 in pts:
        bh = buy_and_hold(F, i0)
        BH.append({"dataset": name, "start": label, "start_date": str(F["dates"][i0 + 1].date()), **bh})
        for fam in FAMS:
            for var in VARS:
                for portion in PORTIONS:
                    for buy in BUYS:
                        r = simulate(F, cache[(fam, var)], portion, buy, i0)
                        if r is None:
                            continue
                        rec = {"dataset": name, "start": label, "buy": buy, "fam": fam, "var": var,
                               "portion": portion, "final": r["final"], "cagr": r["cagr"], "mdd": r["mdd"],
                               "cash_avg": r["cash_avg"], "buys": r["buys"], "sells": r["sells"],
                               "bh_cagr": bh["cagr"], "bh_mdd": bh["mdd"],
                               "d_cagr": r["cagr"] - bh["cagr"], "d_mdd": r["mdd"] - bh["mdd"]}
                        R.append(rec)
                        idx[(label, buy, fam, var, portion)] = rec
        if label == "처음":                          # 세금 반영은 기본 설정으로만 비교해요
            for fam in FAMS:
                for portion in PORTIONS:
                    for buy in ("A", "B1", "B2"):
                        r = simulate(F, cache[(fam, "base")], portion, buy, i0, tax=True)
                        pre = idx.get((label, buy, fam, "base", portion))
                        if r is None or pre is None:
                            continue
                        T.append({"dataset": name, "buy": buy, "fam": fam, "portion": portion,
                                  "cagr_at": r["cagr_at"], "bh_cagr_at": bh["cagr_at"],
                                  "d_at": r["cagr_at"] - bh["cagr_at"], "d_pre": pre["d_cagr"]})
    first = pts[0][1]
    return {"start": str(F["dates"][first + 1].date()), "end": str(F["dates"][-1].date()),
            "weeks": int(len(F["dates"]) - first - 1)}


def run_all(datasets):
    R, BH, T, meta = [], [], [], {}
    for name, df in datasets.items():
        meta[name] = run_dataset(name, df, R, BH, T)
    return pd.DataFrame(R), pd.DataFrame(BH), pd.DataFrame(T), meta


# ----------------------------- 보고서 -----------------------------
def pct(x, sign=False):
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


def pp(x):
    return f"{x * 100:+.1f}%p"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def consistency(R):
    """기본 임계값, 처음 시작 기준. 데이터셋 x 현금화용 비율 = 12개 케이스에서 B&H를 이긴 횟수."""
    S = R[(R["start"] == "처음") & (R["var"] == "base")]
    rows = []
    for buy in BUYS:
        for fam in FAMS:
            d = S[(S["buy"] == buy) & (S["fam"] == fam)]
            if d.empty:
                continue
            wc, wm = int((d["d_cagr"] > 0).sum()), int((d["d_mdd"] > 0).sum())
            both = int(((d["d_cagr"] > 0) & (d["d_mdd"] > 0)).sum())
            rows.append({"buy": buy, "fam": fam, "n": len(d), "wc": wc, "wm": wm, "both": both,
                         "avg_c": float(d["d_cagr"].mean()), "avg_m": float(d["d_mdd"].mean())})
    return rows


def render(R, BH, T, meta, checks, notes, errors, lev=3.0, title="3배: TQQQ, SOXL"):
    L = [f"# 백테스트 2 ({title}): 104/208주선, 매수 규칙 비교, 안정성 점검", "",
         f"생성: {datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "## 0. 규칙", "",
         f"- **이동평균**: {MA_S}주선(2년), {MA_L}주선(4년). 주봉 종가 기준이에요.",
         "- **현금화용 몫**: 보유분의 20/30/50%만 매매하고 나머지(코어)는 계속 보유해요.",
         "- **매도**: 과열 신호가 3단계로 켜질 때마다 현금화용 몫의 1/3씩 팔아요. 단계당 사이클에 한 번이에요.",
         f"- **매수 사이클**: 종가가 {MA_S}주선 아래로 내려가면 시작, 다시 위로 올라오면 끝나요. 예산은 시작 시점의 현금이에요.",
         f"- **A 시간분할**: 매주 10%, 20%({MA_S}주선 아래), 40%, 20%, 10%({MA_L}주선 아래). 다음 주 시가가 직전 종가보다 높으면 그 주는 건너뛰고 그 회차를 다음 주로 넘겨요.",
         "- **B1 하락단계(복리)**: 사이클 시작 종가에서 시작해 직전 단계 가격보다 -10%씩 내려갈 때마다 "
         "10, 20, 30, 40, 100, 200, 400 비율(합 800 기준)로 매수해요. 단계 가격은 시작가의 0.9, 0.81, 0.73 ... 배예요.",
         "- **B2 하락단계(선형)**: 시작가 대비 -10%, -20%, ... -70% 지점마다 같은 비율로 매수해요.",
         f"- **S 매도만**: 재매수 없는 대조군이에요. A/B와의 차이가 매수 규칙의 기여분이에요.",
         f"- **비용/가정**: 거래당 {FEE * 100:.1f}%, 현금 이자 0, 체결은 다음 주 시가. 처음에는 전액 보유로 시작하고 "
         "매수 자금은 앞서 판 돈이에요.", "",
         "## 1. 데이터", ""]
    L += md_table(["데이터", "분석 기간", "주 수"],
                  [[k, f"{m['start']} ~ {m['end']}", m["weeks"]] for k, m in meta.items()])
    L += [""]
    L += [f"- {x}" for x in notes] + [""]
    if checks:
        L += [f"**가상 {lev:g}배가 실제 ETF와 얼마나 비슷한지** (겹치는 기간)", ""]
        L += md_table(["비교", "기간", "주간 수익률 상관", "실제 연수익률", "가상 연수익률"],
                      [[k, f"{v['start']} ~ {v['end']}", f"{v['corr']:.3f}",
                        pct(v["cagr_real"]), pct(v["cagr_syn"])] for k, v in checks.items()])
        L += ["", f"가상 {lev:g}배는 일별 {lev:g}배 + 금리(^IRX) 조달비용 + 운용보수 0.95%를 반영한 근사치이고, 실제 스왑 비용·추적오차는 빠져 있어요.", ""]

    # ---- 2. 요약
    C = consistency(R)
    L += ["## 2. 핵심 요약: 어떤 조합이 B&H를 꾸준히 이겼나", "",
          "기본 임계값, 처음부터 시작 기준이에요. 4개 데이터 x 현금화용 3개 비율 = **12개 케이스**에서 센 값이에요. "
          "연수익률 승은 Buy & Hold보다 높은 경우, 낙폭 승은 최대낙폭이 더 얕은 경우예요.", ""]
    L += md_table(["매수", "매도", "연수익 승", "낙폭 승", "둘 다", "평균 Δ연수익", "평균 Δ낙폭"],
                  [[BUY_NAMES[r["buy"]], FAM_NAMES[r["fam"]], f"{r['wc']}/{r['n']}", f"{r['wm']}/{r['n']}",
                    f"{r['both']}/{r['n']}", pp(r["avg_c"]), pp(r["avg_m"])] for r in C])
    L += [""]

    # ---- 3. 매수 규칙의 기여
    S = R[(R["start"] == "처음") & (R["var"] == "base")]
    key = {(r.dataset, r.fam, r.portion, r.buy): r for r in S.itertuples()}
    L += ["## 3. 매수 규칙이 도움이 되었나 (매도만 S와 비교)", "",
          "같은 매도 규칙에서 매수 규칙 A/B를 붙인 결과와 S(재매수 없음)의 차이예요. 양수면 매수 규칙이 도움이 된 거예요.", ""]
    rows = []
    for buy in ("A", "B1", "B2"):
        for fam in FAMS:
            dc, dm = [], []
            for (ds, f, p, b), r in key.items():
                if b == buy and f == fam and (ds, f, p, "S") in key:
                    s = key[(ds, f, p, "S")]
                    dc.append(r.cagr - s.cagr)
                    dm.append(r.mdd - s.mdd)
            if dc:
                rows.append([BUY_NAMES[buy], FAM_NAMES[fam], f"{sum(x > 0 for x in dc)}/{len(dc)}",
                             pp(float(np.mean(dc))), pp(float(np.mean(dm)))])
    L += md_table(["매수", "매도", "연수익이 더 높은 케이스", "평균 Δ연수익", "평균 Δ낙폭"], rows) + [""]

    # ---- 4. 임계값 흔들기
    L += ["## 4. 임계값을 흔들어도 결과가 유지되나", "",
          "'빠르게'는 더 일찍, '느리게'는 더 늦게 파는 설정이에요. 칸의 값은 `연수익 승/12 (평균 Δ연수익)`이에요. "
          "기본에서만 좋고 양옆이 무너지면 우연일 가능성이 커요.", ""]
    S0 = R[R["start"] == "처음"]
    rows = []
    for fam in FAMS:
        for var in VARS:
            row = [FAM_NAMES[fam], f"{VAR_NAMES[var]} ({var_desc(fam, var)})"]
            for buy in BUYS:
                d = S0[(S0["fam"] == fam) & (S0["var"] == var) & (S0["buy"] == buy)]
                row.append(f"{int((d['d_cagr'] > 0).sum())}/{len(d)} ({pp(float(d['d_cagr'].mean()))})" if len(d) else "–")
            rows.append(row)
    L += md_table(["매도", "설정"] + [BUY_NAMES[b] for b in BUYS], rows) + [""]

    # ---- 5. 시작 시점
    L += ["## 5. 시작 시점을 바꿔도 유지되나", "",
          "현금화용 30%, 기본 임계값, 매수 A/B1/B2 x 매도 4종 = 12개 조합의 결과예요. "
          "'승'은 연수익이 Buy & Hold보다 높았던 조합 수예요.", ""]
    S5 = R[(R["portion"] == 0.30) & (R["var"] == "base") & (R["buy"].isin(["A", "B1", "B2"]))]
    rows = []
    for _, b in BH.iterrows():
        d = S5[(S5["dataset"] == b["dataset"]) & (S5["start"] == b["start"])]
        if d.empty:
            continue
        rows.append([b["dataset"], f"{b['start']} ({b['start_date']})", pct(b["cagr"]), pct(b["mdd"]),
                     f"{int((d['d_cagr'] > 0).sum())}/{len(d)}", pp(float(d["d_cagr"].mean())),
                     pp(float(d["d_mdd"].mean()))])
    L += md_table(["데이터", "시작", "B&H 연수익", "B&H 최대낙폭", "승", "평균 Δ연수익", "평균 Δ낙폭"], rows) + [""]

    # ---- 6. 세금
    L += ["## 6. 양도세를 반영하면", "",
          f"해외주식 양도세 {int(TAX_RATE * 100)}%, 연 기본공제 {TAX_DEDUCT_KRW:,}원, 시작 투자금 {INITIAL_KRW:,}원을 가정했어요. "
          "연간 순이익에만 과세(손실 이월 없음), 이동평균법, 환율 변동 무시, 마지막에 전량 매도한 것으로 보고 "
          "Buy & Hold에도 같은 세금을 적용했어요. 세금 계산 방식은 실제와 다를 수 있어서 참고용이에요.", ""]
    rows = []
    for buy in ("A", "B1", "B2"):
        for fam in FAMS:
            d = T[(T["buy"] == buy) & (T["fam"] == fam)]
            if d.empty:
                continue
            rows.append([BUY_NAMES[buy], FAM_NAMES[fam], f"{int((d['d_pre'] > 0).sum())}/{len(d)}",
                         pp(float(d["d_pre"].mean())), f"{int((d['d_at'] > 0).sum())}/{len(d)}",
                         pp(float(d["d_at"].mean())), pp(float((d["d_at"] - d["d_pre"]).mean()))])
    L += md_table(["매수", "매도", "세전 승", "세전 평균 Δ연수익", "세후 승", "세후 평균 Δ연수익",
                   "세금으로 줄어든 우위"], rows) + [""]

    # ---- 7. 상세
    L += ["## 7. 데이터별 상세 (처음부터, 기본 임계값)", ""]
    for name in meta:
        L += ["<details>", f"<summary>{name}</summary>", ""]
        b = BH[(BH["dataset"] == name) & (BH["start"] == "처음")].iloc[0]
        rows = [["**Buy & Hold**", "–", "–", f"x{b['final']:.1f}", pct(b["cagr"]), pct(b["mdd"]), "0%", "–"]]
        d = S0[(S0["dataset"] == name) & (S0["var"] == "base")]
        for buy in BUYS:
            for fam in FAMS:
                for portion in PORTIONS:
                    x = d[(d["buy"] == buy) & (d["fam"] == fam) & (d["portion"] == portion)]
                    if x.empty:
                        continue
                    r = x.iloc[0]
                    rows.append([BUY_NAMES[buy], FAM_NAMES[fam], f"{int(portion * 100)}%", f"x{r['final']:.1f}",
                                 f"{pct(r['cagr'])} ({pp(r['d_cagr'])})", f"{pct(r['mdd'])} ({pp(r['d_mdd'])})",
                                 f"{r['cash_avg'] * 100:.0f}%", f"{int(r['buys'])}/{int(r['sells'])}"])
        L += md_table(["매수", "매도", "현금화용", "최종 배수", "연수익률", "최대낙폭", "평균 현금", "매수/매도 횟수"], rows)
        L += ["", "</details>", ""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += ["## 8. 읽을 때 주의할 점", "",
          "- 낙폭은 현금을 포함한 총자산의 주봉 종가 기준이에요. 주중 실제 낙폭은 더 커요.",
          "- B 규칙은 사이클 시작가 기준으로 -52%(B1)나 -70%(B2)까지 내려가야 마지막 단계가 열려서, 큰 비중(100/200/400)은 깊은 폭락에서만 쓰여요. "
          "대신 그때는 대부분의 현금이 한꺼번에 들어가요.",
          f"- 가상 {lev:g}배는 근사치예요. 실제 ETF와 차이가 있을 수 있고, 닷컴 버블과 2008년의 극단 구간은 특히 민감해요.",
          "- 매도·매수 임계값(RSI, 낙폭 %, B 단계 등)은 3배 기준으로 정했던 값 그대로예요. 2배에 맞춰 다시 조정하지 않았어요.",
          "- 이 표는 규칙을 비교하기 위한 자료이고 투자 조언이 아니에요.", ""]
    return "\n".join(L)


def telegram_summary(R, errors, title="3배: TQQQ, SOXL", file="backtest2"):
    C = sorted(consistency(R), key=lambda r: (r["both"], r["avg_c"]), reverse=True)
    lines = [f"📊 백테스트2 완료 [{title}] (표는 저장소 docs/{file}.md)", "",
             "연수익·낙폭 둘 다 B&H를 이긴 케이스 상위 (12개 중)"]
    for r in C[:5]:
        lines.append(f"· {BUY_NAMES[r['buy']]} / {FAM_NAMES[r['fam']]}: {r['both']}/12, "
                     f"Δ연수익 {pp(r['avg_c'])}, Δ낙폭 {pp(r['avg_m'])}")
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
def load_datasets(expected, preset="3x"):
    P = PRESETS[preset]
    lev = P["lev"]
    nasdaq_t, semi_t = P["real"]                 # 첫 번째는 나스닥100 계열, 두 번째는 반도체 계열
    ndx_n, sox_n = f"NDX 가상{lev:g}배", f"SOX 가상{lev:g}배"
    datasets, real, errors, notes = {}, {}, [], []
    for t in P["real"]:
        try:
            real[t] = fetch_weekly(t, expected)
            datasets[f"{t} 실제"] = real[t]
        except Exception as e:
            errors.append(f"{t}: {e}")
    rf = fetch_rf()
    notes.append(f"가상 {lev:g}배 조달금리: " + ("미국 3개월 국채금리(^IRX) 사용" if rf is not None
                                              else f"금리 데이터를 받지 못해 연 {DEFAULT_RF:.0%} 고정 사용"))
    synth = {}
    for name, sym, label in ((ndx_n, "^NDX", "QQQ 기초지수(나스닥100)"),
                             (sox_n, "^SOX", "필라델피아 반도체지수")):
        try:
            under, note = fetch_daily(sym)
            if note:
                notes.append(f"{sym}: {note}")
            w = only_complete(to_weekly(make_leveraged(under, rf, lev=lev)), expected)
            if len(w) < MA_L + MIN_HISTORY + 40:
                raise RuntimeError("기간이 부족해요.")
            synth[name] = w
            datasets[name] = w
            notes.append(f"{name}: {label} 일봉 {under.index[0].date()} ~ {under.index[-1].date()}로 만든 {lev:g}배")
        except Exception as e:
            errors.append(f"{name}({sym}): {e}")
    if preset == "2x":
        notes.append("USD(ProShares Ultra Semiconductors)는 Dow Jones U.S. Semiconductors 지수의 2배를 추종해서, "
                     "필라델피아 반도체지수(^SOX)로 만든 가상 2배와는 구성이 달라요. 위 상관·연수익률 표로 차이를 확인하세요.")
    checks = {}
    for real_t, syn_n in ((nasdaq_t, ndx_n), (semi_t, sox_n)):
        if real_t in real and syn_n in synth:
            c = check_synth(real[real_t], synth[syn_n])
            if c:
                checks[f"{real_t} 실제 vs {syn_n}"] = c
    return datasets, checks, notes, errors


def main(preset="3x"):
    if preset not in PRESETS:
        raise SystemExit(f"알 수 없는 프리셋: {preset} (3x 또는 2x)")
    P = PRESETS[preset]
    expected = expected_week_start(datetime.now(timezone.utc))
    datasets, checks, notes, errors = load_datasets(expected, preset)
    if not datasets:
        send_telegram("❌ 백테스트2 실패: " + " / ".join(errors))
        sys.exit(1)
    R, BH, T, meta = run_all(datasets)
    md = render(R, BH, T, meta, checks, notes, errors, lev=P["lev"], title=P["title"])
    os.makedirs("docs", exist_ok=True)
    with open(f"docs/{P['file']}.md", "w", encoding="utf-8") as fp:
        fp.write(md)
    R.round(5).to_csv(f"docs/{P['file']}_all.csv", index=False, encoding="utf-8")
    print(md)
    send_telegram(telegram_summary(R, errors, P["title"], P["file"]))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "3x")
    except SystemExit:
        raise
    except Exception as e:
        send_telegram(f"❌ 백테스트2 오류: {e}")
        raise
