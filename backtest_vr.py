"""VR 5.0(밸류리밸런싱) 백테스트: TQQQ 등 레버리지 ETF에 문서의 규칙을 그대로 적용해 봐요.

문서에서 가져온 규칙
  - V(목표 평가금): 2주(거래일 10일)마다 V = V + Pool/G 로 올려요. Pool은 보유 현금, 거치식 G=10, 인출식 G=20.
  - 밴드: V x 0.85 ~ V x 1.15. 평가금이 밴드를 벗어나면 밴드 안으로 돌아올 만큼 매수/매도해요.
  - 한 주기에 매수에 쓸 수 있는 현금은 주기 시작 시점 Pool의 50%(거치식)까지예요.

이 스크립트의 가정(문서에 없는 부분)
  - 시작: 총자산의 f0(10/20/30%)를 현금(Pool)으로 두고 나머지를 전부 주식으로 사서 V의 시작값으로 써요. 적립/인출은 없어요(거치식).
  - 체결: 일봉 종가로 밴드 이탈 여부를 보고, 주문표(1주씩 사고파는 지정가 사다리)가 체결되는 가격으로 계산해요.
          비교용으로 '종가 체결' 버전도 돌려요.
  - 수수료와 슬리피지는 거래금액의 0.1%, 현금 이자는 0, 세금은 별도 항목으로 계산해요.
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import backtest2 as b2

# ----------------------------- 설정 -----------------------------
CYCLE = 10                  # V를 갱신하는 주기(거래일)
MIX_REB = 21                # 비교용 고정비율 혼합의 리밸런싱 주기(거래일, 약 한 달)
FEE = b2.FEE
F0S = [0.10, 0.20, 0.30]    # 시작 현금 비중
GS = [10, 20]
BANDS = [0.10, 0.15, 0.20]
LIMITS = [0.5, 1.0]         # 한 주기에 쓸 수 있는 Pool 비율
BASE = {"f0": 0.20, "G": 10, "band": 0.15, "limit": 0.5, "fill": "ladder"}
KST = timezone(timedelta(hours=9))


# ----------------------------- 지표 -----------------------------
def stats(eq, dates):
    eq = np.asarray(eq, float)
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    final = float(eq[-1] / 100.0)
    cagr = final ** (1 / years) - 1 if final > 0 else -1.0
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"final": final, "cagr": float(cagr), "mdd": mdd, "years": years}


def buy_hold(C, dates, i0):
    sh = 100.0 * (1 - FEE) / C[i0]
    eq = [sh * c for c in C[i0:]]
    res = stats(eq, dates[i0:])
    gross = sh * C[-1] * (1 - FEE)
    at = (gross - b2.annual_tax(gross - 100.0)) / 100.0
    res["final_at"] = at
    res["cagr_at"] = at ** (1 / res["years"]) - 1 if at > 0 else -1.0
    return res


def fixed_mix(C, dates, i0, w):
    """비교용: 현금 비중 w를 한 달마다 맞추는 단순 고정 혼합."""
    sh = 100.0 * (1 - w) * (1 - FEE) / C[i0]
    cash = 100.0 * w
    eq = [sh * C[i0] + cash]
    for k, t in enumerate(range(i0 + 1, len(C)), start=1):
        c = C[t]
        if k % MIX_REB == 0:
            v = sh * c + cash
            diff = v * (1 - w) - sh * c            # 양수면 주식을 사야 해요
            fee = abs(diff) * FEE
            sh += diff / c
            cash -= diff + fee
        eq.append(sh * c + cash)
    return stats(eq, dates[i0:])


# ----------------------------- VR 시뮬레이션 -----------------------------
def simulate_vr(C, Y, dates, i0, f0, G, band, limit, fill="ladder", tax=False, log=False):
    n = len(C)
    price0 = C[i0]
    sh = 100.0 * (1 - f0) * (1 - FEE) / price0
    pool = 100.0 * f0
    V = sh * price0
    cost = 100.0 * (1 - f0)
    realized, tax_paid = {}, 0.0
    budget = limit * pool
    v0 = sh * price0 + pool
    eq, cw = [v0], [pool / v0]
    buys = sells = 0
    trades = []
    for t in range(i0 + 1, n):
        c = C[t]
        if tax and Y[t] != Y[t - 1]:                       # 해가 바뀌면 지난해 양도세를 현금에서 내요
            due = b2.annual_tax(realized.pop(Y[t - 1], 0.0))
            if due > 0:
                tax_paid += due
                take = min(pool, due)
                pool -= take
                need = due - take
                if need > 1e-12 and sh > 0:
                    q = min(sh, need / c)
                    cost *= (sh - q) / sh
                    sh -= q
        if (t - i0) % CYCLE == 0:                          # 새 주기: V를 올리고 이번 주기 매수 한도를 정해요
            V += pool / G
            budget = limit * pool
        S = sh * c
        vmin, vmax = V * (1 - band), V * (1 + band)
        if S < vmin:
            if pool > 1e-9 and budget > 1e-9 and sh > 1e-12:
                if fill == "ladder":                       # 사다리: 1주씩 밴드 경계 가격에 체결
                    need_net = vmin * np.log(vmin / S)
                else:                                      # 종가에 한 번에 체결
                    need_net = vmin - S
                amt = min(need_net / (1 - FEE), budget, pool)
                net = amt * (1 - FEE)
                m = sh * (np.exp(net / vmin) - 1) if fill == "ladder" else net / c
                sh += m
                pool -= amt
                budget -= amt
                cost += amt
                buys += 1
                if log:
                    trades.append((t, "BUY", m, amt))
        elif S > vmax:
            m = sh - vmax / c
            gross = vmax * np.log(S / vmax) if fill == "ladder" else m * c
            proceeds = gross * (1 - FEE)
            cost_rm = cost * m / sh
            cost -= cost_rm
            sh -= m
            pool += proceeds
            sells += 1
            if tax:
                realized[Y[t]] = realized.get(Y[t], 0.0) + proceeds - cost_rm
            if log:
                trades.append((t, "SELL", m, proceeds))
        assert pool >= -1e-9 and sh >= -1e-12, "현금이나 보유 수량이 음수가 됐어요."
        v = sh * c + pool
        eq.append(v)
        cw.append(pool / v)
    res = stats(eq, dates[i0:])
    res.update({"cash_avg": float(np.mean(cw)), "buys": buys, "sells": sells, "v_end": V})
    if tax:
        gross = sh * C[-1] * (1 - FEE)
        g = realized.get(Y[-1], 0.0) + gross - cost
        at = (gross + pool - b2.annual_tax(g)) / 100.0
        res["final_at"] = at
        res["cagr_at"] = at ** (1 / res["years"]) - 1 if at > 0 else -1.0
    if log:
        res["trades"] = trades
        res["eq"] = eq
    return res


# ----------------------------- 실행 -----------------------------
def grid():
    out = []
    for f0 in F0S:
        for G in GS:
            for band in BANDS:
                for limit in LIMITS:
                    out.append({"f0": f0, "G": G, "band": band, "limit": limit, "fill": "ladder"})
    out.append({**BASE, "fill": "close"})
    return out


def run_dataset(name, df, R, TX):
    dates = list(df.index)
    C = df["Close"].to_numpy(float).tolist()
    Y = [d.year for d in dates]
    d64 = df.index.values.astype("datetime64[D]")
    n = len(C)
    pts = [("처음", 0)]
    for label, d in b2.START_DATES:
        ix = int(np.searchsorted(d64, np.datetime64(d)))
        if ix > 5 and n - ix >= 500:
            pts.append((label, ix))
    for label, i0 in pts:
        bh = buy_hold(C, dates, i0)
        for cfg in grid():
            vr = simulate_vr(C, Y, dates, i0, **cfg)
            mix = fixed_mix(C, dates, i0, vr["cash_avg"])
            R.append({"dataset": name, "start": label, "start_date": str(dates[i0].date()), **cfg,
                      "final": vr["final"], "cagr": vr["cagr"], "mdd": vr["mdd"], "cash_avg": vr["cash_avg"],
                      "buys": vr["buys"], "sells": vr["sells"],
                      "bh_final": bh["final"], "bh_cagr": bh["cagr"], "bh_mdd": bh["mdd"],
                      "mix_final": mix["final"], "mix_cagr": mix["cagr"], "mix_mdd": mix["mdd"],
                      "d_bh_cagr": vr["cagr"] - bh["cagr"], "d_bh_mdd": vr["mdd"] - bh["mdd"],
                      "d_mix_cagr": vr["cagr"] - mix["cagr"], "d_mix_mdd": vr["mdd"] - mix["mdd"]})
        for f0 in F0S:                                   # 세금은 기본 설정으로만 비교해요
            cfg = {**BASE, "f0": f0}
            vt = simulate_vr(C, Y, dates, i0, tax=True, **cfg)
            TX.append({"dataset": name, "start": label, "f0": f0, "cagr_at": vt["cagr_at"],
                       "bh_cagr_at": bh["cagr_at"], "d_at": vt["cagr_at"] - bh["cagr_at"]})
    return {"start": str(dates[0].date()), "end": str(dates[-1].date()), "days": n}


def run_all(datasets):
    R, TX, meta = [], [], {}
    for name, df in datasets.items():
        meta[name] = run_dataset(name, df, R, TX)
    R = pd.DataFrame(R)
    TX = pd.DataFrame(TX)
    if not TX.empty and not R.empty:
        base = R[(R["G"] == BASE["G"]) & (R["band"] == BASE["band"]) & (R["limit"] == BASE["limit"])
                 & (R["fill"] == "ladder")][["dataset", "start", "f0", "d_bh_cagr"]]
        TX = TX.merge(base.rename(columns={"d_bh_cagr": "d_pre"}), on=["dataset", "start", "f0"], how="left")
    return R, TX, meta


# ----------------------------- 보고서 -----------------------------
pct, pp, md_table = b2.pct, b2.pp, b2.md_table


def is_base(R, skip=None):
    m = pd.Series(True, index=R.index)
    for k, v in BASE.items():
        if k != skip:
            m &= R[k] == v
    return m


def render(R, TX, meta, checks, notes, errors, lev, title):
    L = [f"# VR 5.0 백테스트 ({title})", "", f"생성: {datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "## 0. 규칙과 가정", "",
         "- **V**: 거래일 10일(2주)마다 `V = V + Pool/G`로 올려요. Pool은 보유 현금이에요. 기본 G=10 (거치식).",
         "- **밴드**: V x (1-밴드) ~ V x (1+밴드). 기본은 ±15%예요. 평가금이 아래로 벗어나면 밴드 하단까지 사고, 위로 벗어나면 상단까지 팔아요.",
         "- **매수 한도**: 한 주기에 주기 시작 시점 Pool의 50%까지(기본)만 쓸 수 있어요.",
         "- **시작**: 총자산의 10/20/30%를 현금(Pool)으로 두고 나머지를 전부 주식으로 사요. 적립금과 인출은 없어요. 기본은 20%예요.",
         "- **체결**: 일봉 종가로 판단해요. 기본은 문서의 주문표처럼 1주씩 지정가로 체결되는 가격으로 계산하고(사다리), 비교용으로 종가 체결도 돌려요.",
         f"- **비교 대상**: ① 올인 Buy & Hold ② 같은 평균 현금 비중을 한 달마다 맞추는 단순 고정 혼합. ②가 핵심이에요. "
         "VR이 올인보다 낙폭이 얕은 게 현금 때문인지, 규칙 덕분인지 가려줘요.",
         f"- 비용 거래당 {FEE * 100:.1f}%, 현금 이자 0. 적립금은 없어서 문서의 '적립식/인출식' 사례는 다루지 않아요.", "",
         "## 1. 데이터", ""]
    L += md_table(["데이터", "기간", "거래일 수"], [[k, f"{m['start']} ~ {m['end']}", m["days"]] for k, m in meta.items()])
    L += [""] + [f"- {x}" for x in notes] + [""]
    if checks:
        L += [f"**가상 {lev:g}배가 실제 ETF와 얼마나 비슷한지** (겹치는 기간)", ""]
        L += md_table(["비교", "기간", "주간 수익률 상관", "실제 연수익률", "가상 연수익률"],
                      [[k, f"{v['start']} ~ {v['end']}", f"{v['corr']:.3f}", pct(v["cagr_real"]), pct(v["cagr_syn"])]
                       for k, v in checks.items()]) + [""]

    # ---- 2. 핵심 비교
    L += ["## 2. 처음부터 시작했을 때 (기본 설정)", "",
          "VR 줄 바로 아래 '고정 혼합'은 그 VR의 평균 현금 비중과 같은 비중을 한 달마다 맞춘 단순 혼합이에요.", ""]
    for name in meta:
        d = R[is_base(R, "f0") & (R["dataset"] == name) & (R["start"] == "처음")].sort_values("f0")
        if d.empty:
            continue
        r0 = d.iloc[0]
        rows = [["**올인 Buy & Hold**", f"x{r0['bh_final']:.1f}", pct(r0["bh_cagr"]), pct(r0["bh_mdd"]), "0%", "–"]]
        for r in d.itertuples():
            rows.append([f"VR (시작 현금 {int(r.f0 * 100)}%)", f"x{r.final:.1f}", pct(r.cagr), pct(r.mdd),
                         f"{r.cash_avg * 100:.0f}%", f"{r.buys}/{r.sells}"])
            rows.append([f"└ 고정 혼합 (현금 {r.cash_avg * 100:.0f}%)", f"x{r.mix_final:.1f}", pct(r.mix_cagr),
                         pct(r.mix_mdd), f"{r.cash_avg * 100:.0f}%", "–"])
        L += [f"**{name}** ({r0['start_date']} ~ {meta[name]['end']})", ""]
        L += md_table(["구분", "최종 배수", "연수익률", "최대낙폭", "평균 현금", "매수일/매도일"], rows) + [""]

    # ---- 3. 승패 요약
    B = R[is_base(R, "f0")]
    L += ["## 3. 모든 데이터와 시작 시점을 합친 승패", "",
          "기본 설정에서 시작 현금 비중만 바꿨어요. (데이터 x 시작 시점) 케이스 수는 아래 `케이스`예요. "
          "**낙폭 승**은 최대낙폭이 더 얕은 경우예요.", ""]
    rows = []
    for f0 in F0S:
        d = B[B["f0"] == f0]
        n = len(d)
        rows.append([f"{int(f0 * 100)}%", n,
                     f"{int((d['d_bh_cagr'] > 0).sum())}/{n}", f"{int((d['d_bh_mdd'] > 0).sum())}/{n}",
                     f"{int((d['d_mix_cagr'] > 0).sum())}/{n}", f"{int((d['d_mix_mdd'] > 0).sum())}/{n}",
                     f"{int(((d['d_mix_cagr'] > 0) & (d['d_mix_mdd'] > 0)).sum())}/{n}",
                     pp(float(d["d_mix_cagr"].mean())), pp(float(d["d_mix_mdd"].mean()))])
    L += md_table(["시작 현금", "케이스", "올인 대비 연수익 승", "올인 대비 낙폭 승", "고정혼합 대비 연수익 승",
                   "고정혼합 대비 낙폭 승", "고정혼합 대비 둘 다", "평균 Δ연수익(혼합 대비)", "평균 Δ낙폭(혼합 대비)"], rows) + [""]

    # ---- 4. 민감도
    L += ["## 4. 설정을 한 가지씩 바꿨을 때", "",
          "기본(시작 현금 20%, G=10, 밴드 ±15%, 매수 한도 50%, 사다리 체결)에서 한 값만 바꿨어요. "
          "모든 데이터와 시작 시점을 합쳤고, 비교 대상은 같은 현금 비중의 고정 혼합이에요.", ""]
    rows = []
    for key, vals, label in (("f0", F0S, "시작 현금"), ("G", GS, "G"), ("band", BANDS, "밴드"),
                             ("limit", LIMITS, "매수 한도"), ("fill", ["ladder", "close"], "체결 방식")):
        for v in vals:
            d = R[is_base(R, key) & (R[key] == v)]
            n = len(d)
            if not n:
                continue
            shown = (f"{int(v * 100)}%" if key in ("f0", "limit") else f"±{int(v * 100)}%" if key == "band"
                     else {"ladder": "사다리(기본)", "close": "종가 체결"}.get(v, v) if key == "fill" else v)
            mark = " (기본)" if v == BASE[key] and key != "fill" else ""
            rows.append([label, f"{shown}{mark}", f"{int((d['d_mix_cagr'] > 0).sum())}/{n}",
                         pp(float(d["d_mix_cagr"].mean())), pp(float(d["d_mix_mdd"].mean())),
                         pp(float(d["d_bh_cagr"].mean())), pp(float(d["d_bh_mdd"].mean()))])
    L += md_table(["항목", "값", "고정혼합 대비 연수익 승", "평균 Δ연수익(혼합)", "평균 Δ낙폭(혼합)",
                   "평균 Δ연수익(올인)", "평균 Δ낙폭(올인)"], rows) + [""]

    # ---- 5. 시작 시점
    L += ["## 5. 시작 시점별 (기본 설정)", ""]
    rows = []
    for r in R[is_base(R)].itertuples():
        rows.append([r.dataset, f"{r.start} ({r.start_date})", pct(r.bh_cagr), pct(r.bh_mdd), pct(r.cagr), pct(r.mdd),
                     pct(r.mix_cagr), pct(r.mix_mdd)])
    L += md_table(["데이터", "시작", "올인 연수익", "올인 낙폭", "VR 연수익", "VR 낙폭", "혼합 연수익", "혼합 낙폭"], rows) + [""]

    # ---- 6. 세금
    L += ["## 6. 양도세를 반영하면 (기본 설정)", "",
          f"세율 {int(b2.TAX_RATE * 100)}%, 연 공제 {b2.TAX_DEDUCT_KRW:,}원, 시작 투자금 {b2.INITIAL_KRW:,}원 가정이에요. "
          "손실 이월 없음, 이동평균법, 환율 무시, 마지막에 전량 매도한 것으로 보고 올인에도 같은 세금을 적용했어요. 참고용이에요.", ""]
    rows = []
    for f0 in F0S:
        d = TX[TX["f0"] == f0]
        if d.empty:
            continue
        rows.append([f"{int(f0 * 100)}%", len(d), f"{int((d['d_pre'] > 0).sum())}/{len(d)}", pp(float(d["d_pre"].mean())),
                     f"{int((d['d_at'] > 0).sum())}/{len(d)}", pp(float(d["d_at"].mean())),
                     pp(float((d["d_at"] - d["d_pre"]).mean()))])
    L += md_table(["시작 현금", "케이스", "세전 승(올인 대비)", "세전 평균 Δ연수익", "세후 승", "세후 평균 Δ연수익",
                   "세금으로 줄어든 우위"], rows) + [""]

    # ---- 7. 상세
    L += ["## 7. 데이터별 전체 설정 (처음부터)", ""]
    for name in meta:
        d = R[(R["dataset"] == name) & (R["start"] == "처음")]
        if d.empty:
            continue
        L += ["<details>", f"<summary>{name}</summary>", ""]
        rows = []
        for r in d.itertuples():
            rows.append([f"{int(r.f0 * 100)}%", r.G, f"±{int(r.band * 100)}%", f"{int(r.limit * 100)}%",
                         "사다리" if r.fill == "ladder" else "종가", f"x{r.final:.1f}", pct(r.cagr),
                         f"{pct(r.mdd)}", f"{r.cash_avg * 100:.0f}%",
                         f"{pp(r.d_mix_cagr)} / {pp(r.d_mix_mdd)}", f"{pp(r.d_bh_cagr)} / {pp(r.d_bh_mdd)}"])
        L += md_table(["시작현금", "G", "밴드", "매수한도", "체결", "최종배수", "연수익", "최대낙폭", "평균현금",
                       "Δ(혼합) 연수익/낙폭", "Δ(올인) 연수익/낙폭"], rows)
        L += ["", "</details>", ""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += ["## 8. 읽을 때 주의할 점", "",
          "- **체결 가정이 결과에 영향을 줘요.** 3배 ETF는 하루 변동이 커서 실제 지정가 주문의 체결 가격과 차이가 날 수 있어요. 사다리와 종가 체결 두 가지를 비교해 두었어요.",
          "- **문서의 적립식·인출식은 빠져 있어요.** 이 백테스트는 거치식이에요. 매달 돈을 넣는 구조라면 결과가 달라질 수 있어요.",
          "- **시작 시 현금 비중과 이후 현금 비중은 달라요.** 올라가는 장에서는 팔아서 현금이 늘고, 내려가는 장에서는 사서 줄어요. 평균 현금 열을 같이 보세요.",
          f"- 가상 {lev:g}배는 근사치예요. 닷컴 버블과 2008년 같은 극단 구간은 특히 민감해요.",
          "- 이 표는 규칙을 비교하기 위한 자료이고 투자 조언이 아니에요.", ""]
    return "\n".join(L)


def telegram_summary(R, errors, title, file):
    B = R[is_base(R, "f0")]
    lines = [f"📊 VR 5.0 백테스트 완료 [{title}] (표는 저장소 docs/{file}.md)", "",
             "시작 현금 비중별: 같은 현금 비중의 고정 혼합 대비 연수익·낙폭 둘 다 나았던 케이스"]
    for f0 in F0S:
        d = B[B["f0"] == f0]
        both = int(((d["d_mix_cagr"] > 0) & (d["d_mix_mdd"] > 0)).sum())
        lines.append(f"· 현금 {int(f0 * 100)}%: {both}/{len(d)}, 평균 Δ연수익 {pp(float(d['d_mix_cagr'].mean()))}, "
                     f"Δ낙폭 {pp(float(d['d_mix_mdd'].mean()))}")
    d = B[B["f0"] == BASE["f0"]]
    lines += ["", f"올인 대비(현금 20%): 연수익 승 {int((d['d_bh_cagr'] > 0).sum())}/{len(d)}, "
                  f"낙폭 승 {int((d['d_bh_mdd'] > 0).sum())}/{len(d)}"]
    lines += [""] + [f"❌ {e}" for e in errors]
    return "\n".join(lines)


# ----------------------------- 데이터 -----------------------------
def load_daily(expected, preset):
    P = b2.PRESETS[preset]
    lev = P["lev"]
    cutoff = expected + timedelta(days=4)            # 마감이 끝난 마지막 금요일
    ndx_n, sox_n = f"NDX 가상{lev:g}배", f"SOX 가상{lev:g}배"
    datasets, real_w, syn_w, errors, notes = {}, {}, {}, [], []
    for t in P["real"]:
        try:
            df, note = b2.fetch_daily(t)
            df = df[[d.date() <= cutoff for d in df.index]]
            if len(df) < 800:
                raise RuntimeError("기간이 부족해요.")
            datasets[f"{t} 실제"] = df
            real_w[t] = b2.only_complete(b2.to_weekly(df), expected)
            if note:
                notes.append(f"{t}: {note}")
        except Exception as e:
            errors.append(f"{t}: {e}")
    rf = b2.fetch_rf()
    notes.append(f"가상 {lev:g}배 조달금리: " + ("미국 3개월 국채금리(^IRX) 사용" if rf is not None
                                              else f"금리 데이터를 받지 못해 연 {b2.DEFAULT_RF:.0%} 고정 사용"))
    for name, sym, label in ((ndx_n, "^NDX", "나스닥100"), (sox_n, "^SOX", "필라델피아 반도체지수")):
        try:
            under, note = b2.fetch_daily(sym)
            if note:
                notes.append(f"{sym}: {note}")
            df = b2.make_leveraged(under, rf, lev=lev)
            df = df[[d.date() <= cutoff for d in df.index]]
            datasets[name] = df
            syn_w[name] = b2.only_complete(b2.to_weekly(df), expected)
            notes.append(f"{name}: {label} 일봉 {under.index[0].date()} ~ {under.index[-1].date()}로 만든 {lev:g}배")
        except Exception as e:
            errors.append(f"{name}({sym}): {e}")
    nasdaq_t, semi_t = P["real"]
    checks = {}
    for real_t, syn_n in ((nasdaq_t, ndx_n), (semi_t, sox_n)):
        if real_t in real_w and syn_n in syn_w:
            c = b2.check_synth(real_w[real_t], syn_w[syn_n])
            if c:
                checks[f"{real_t} 실제 vs {syn_n}"] = c
    return datasets, checks, notes, errors


def main(preset="3x"):
    if preset not in b2.PRESETS:
        raise SystemExit(f"알 수 없는 프리셋: {preset} (3x 또는 2x)")
    P = b2.PRESETS[preset]
    file = f"backtest_vr_{preset}"
    expected = b2.expected_week_start(datetime.now(timezone.utc))
    datasets, checks, notes, errors = load_daily(expected, preset)
    if not datasets:
        b2.send_telegram("❌ VR 백테스트 실패: " + " / ".join(errors))
        sys.exit(1)
    R, TX, meta = run_all(datasets)
    md = render(R, TX, meta, checks, notes, errors, P["lev"], P["title"])
    os.makedirs("docs", exist_ok=True)
    with open(f"docs/{file}.md", "w", encoding="utf-8") as fp:
        fp.write(md)
    R.round(5).to_csv(f"docs/{file}_all.csv", index=False, encoding="utf-8")
    print(md)
    b2.send_telegram(telegram_summary(R, errors, P["title"], file))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "3x")
    except SystemExit:
        raise
    except Exception as e:
        b2.send_telegram(f"❌ VR 백테스트 오류: {e}")
        raise
