"""VR 백테스트 2차: 구글시트(VR1기 거치식, VR5기 인출식)와 같은 규칙.

시트 규칙
  - 2주(거래일 10일)마다 V = V + Pool/G + (평가금 - V)/(2*sqrt(G)) + 적립(인출은 음수)
  - 밴드 V x 0.85 ~ V x 1.15, 밴드 밖이면 밴드 경계까지 매수/매도
  - 매수는 주기 시작 Pool의 limit(거치식 25%, 인출식 10%)까지만
  - G는 6개월(13주기)마다 +1, 최대 거치식 40, 인출식 50
  - 인출식: 주기마다 일정 금액을 Pool에서 인출(시트 예시: 시작금 20,000에 75 = 0.375%)
비교 대상: 같은 인출을 하는 올인 Buy&Hold, 같은 평균 현금의 고정 혼합.
인출식의 연수익률은 '인출 후 잔고'의 연환산 변화예요(인출액은 빠져 있어요).
세금은 이 버전에 넣지 않았어요.
"""
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest2 as b2
import backtest_vr as vr

CYCLE, G_STEP_CYCLES, FEE = vr.CYCLE, 13, b2.FEE
MODES = {
    "거치식": {"dep": 0.0, "gmax": 40, "limit": 0.25, "G0s": [10, 17, 25], "deps": [0.0]},
    "인출식": {"dep": -0.375, "gmax": 50, "limit": 0.10, "G0s": [40], "deps": [-0.25, -0.375, -0.5]},
}
F0S, BANDS = [0.10, 0.20, 0.30], [0.10, 0.15, 0.20]
BASE_BAND, BASE_F0 = 0.15, 0.20


def simulate(C, i0, mode, f0, G0, band, dep, fill="ladder"):
    M = MODES[mode]
    c0 = C[i0]
    sh = 100.0 * (1 - f0) * (1 - FEE) / c0
    pool = 100.0 * f0
    V = sh * c0
    budget = M["limit"] * pool
    eq, cw = [100.0 - 100.0 * (1 - f0) * FEE], [f0]
    ruined = False
    for t in range(i0 + 1, len(C)):
        c = C[t]
        k, r = divmod(t - i0, CYCLE)
        if r == 0:
            G = min(M["gmax"], G0 + k // G_STEP_CYCLES)
            S_prev = sh * C[t - 1]
            V = V + pool / G + (S_prev - V) / (2 * np.sqrt(G)) + dep
            V = max(V, 1.0)
            pool += dep
            if pool < 0:                                   # 현금이 모자라면 주식을 팔아 충당
                q = min(sh, -pool / (c * (1 - FEE)))
                sh -= q
                pool += q * c * (1 - FEE)
                if pool < -1e-9:
                    pool, ruined = 0.0, True
            budget = M["limit"] * pool
        S = sh * c
        vmin, vmax = V * (1 - band), V * (1 + band)
        if S < vmin and pool > 1e-9 and budget > 1e-9 and sh > 1e-12:
            need = vmin * np.log(vmin / S) if fill == "ladder" else vmin - S
            amt = min(need / (1 - FEE), budget, pool)
            net = amt * (1 - FEE)
            sh += sh * (np.exp(net / vmin) - 1) if fill == "ladder" else net / c
            pool -= amt
            budget -= amt
        elif S > vmax:
            m = sh - vmax / c
            gross = vmax * np.log(S / vmax) if fill == "ladder" else m * c
            sh -= m
            pool += gross * (1 - FEE)
        assert pool >= -1e-9 and sh >= -1e-12
        v = sh * c + pool
        eq.append(v)
        cw.append(pool / v if v > 0 else 0.0)
    return eq, float(np.mean(cw)), ruined


def buy_hold_w(C, i0, dep):
    sh = 100.0 * (1 - vr.FEE) / C[i0]
    eq, ruined = [100.0 - 100.0 * FEE], False
    for t in range(i0 + 1, len(C)):
        if (t - i0) % CYCLE == 0 and dep < 0:
            q = min(sh, -dep / (C[t] * (1 - FEE)))
            sh -= q
            if q * C[t] * (1 - FEE) < -dep - 1e-9:
                ruined = True
        eq.append(sh * C[t])
    return eq, ruined


def mix_w(C, i0, w, dep):
    sh = 100.0 * (1 - w) * (1 - FEE) / C[i0]
    cash = 100.0 * w
    eq = [sh * C[i0] + cash]
    for k, t in enumerate(range(i0 + 1, len(C)), start=1):
        c = C[t]
        if k % CYCLE == 0:
            cash += dep
            if cash < 0:
                q = min(sh, -cash / (c * (1 - FEE)))
                sh -= q
                cash += q * c * (1 - FEE)
                cash = max(cash, 0.0)
        if k % vr.MIX_REB == 0:
            v = sh * c + cash
            diff = v * (1 - w) - sh * c
            sh += diff / c
            cash -= diff + abs(diff) * FEE
        eq.append(sh * c + cash)
    return eq


def run_dataset(name, df, R):
    dates = list(df.index)
    C = df["Close"].to_numpy(float).tolist()
    d64 = df.index.values.astype("datetime64[D]")
    n = len(C)
    pts = [("처음", 0)]
    for label, d in b2.START_DATES:
        ix = int(np.searchsorted(d64, np.datetime64(d)))
        if ix > 5 and n - ix >= 500:
            pts.append((label, ix))
    for label, i0 in pts:
        dd = dates[i0:]
        for mode, M in MODES.items():
            for dep in M["deps"]:
                beq, bru = buy_hold_w(C, i0, dep)
                bh = vr.stats(beq, dd)
                for f0 in F0S:
                    for G0 in M["G0s"]:
                        cfgs = [(band, "ladder") for band in BANDS] + [(BASE_BAND, "close")]
                        for band, fill in cfgs:
                            eq, cash_avg, ru = simulate(C, i0, mode, f0, G0, band, dep, fill)
                            s = vr.stats(eq, dd)
                            mx = vr.stats(mix_w(C, i0, cash_avg, dep), dd)
                            R.append({"dataset": name, "start": label, "start_date": str(dates[i0].date()), "mode": mode,
                                      "dep": dep, "f0": f0, "G0": G0, "band": band, "fill": fill, **{k: s[k] for k in ("final", "cagr", "mdd")},
                                      "cash_avg": cash_avg, "ruin": ru or min(eq) <= 1.0,
                                      "bh_final": bh["final"], "bh_cagr": bh["cagr"], "bh_mdd": bh["mdd"], "bh_ruin": bru or min(beq) <= 1.0,
                                      "mix_final": mx["final"], "mix_cagr": mx["cagr"], "mix_mdd": mx["mdd"],
                                      "d_bh_cagr": s["cagr"] - bh["cagr"], "d_bh_mdd": s["mdd"] - bh["mdd"],
                                      "d_mix_cagr": s["cagr"] - mx["cagr"], "d_mix_mdd": s["mdd"] - mx["mdd"]})
    return {"start": str(dates[0].date()), "end": str(dates[-1].date()), "days": n}


def run_all(datasets):
    R, meta = [], {}
    for name, df in datasets.items():
        meta[name] = run_dataset(name, df, R)
    return pd.DataFrame(R), meta


# ----------------------------- 보고서 -----------------------------
pct, pp, md_table = b2.pct, b2.pp, b2.md_table


def base_mask(R):
    return (R["band"] == BASE_BAND) & (R["fill"] == "ladder") & (R["f0"] == BASE_F0)


def render(R, meta, checks, notes, errors, lev, title):
    L = [f"# VR 백테스트 2차 - 시트 규칙 ({title})", "", f"생성: {datetime.now(vr.KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "## 0. 규칙", "",
         "- 2주마다 `V = V + Pool/G + (평가금 - V)/(2*sqrt(G)) + 적립(인출은 음수)`. 밴드 ±15%(±10, ±20도 비교).",
         "- G는 6개월마다 +1. **거치식** G 시작 10/17/25 → 최대 40, 매수 한도 25%. **인출식** G 시작 40 → 최대 50, 매수 한도 10%.",
         "- **인출식** 인출액은 주기마다 시작 자산(100)의 0.25/0.375/0.5%예요. 시트의 75/20,000 = 0.375%가 기준이고, 연 약 6.5/9.8/13%예요.",
         "- 시작 시 자산의 10/20/30%를 현금으로 두고 나머지를 주식으로 사요. 체결은 사다리(기본)와 종가 비교.",
         "- 비교: ① 같은 인출을 하는 올인 Buy&Hold ② 같은 평균 현금을 매달 맞추는 고정 혼합(같은 인출).",
         "- 인출식의 '연수익률'은 인출을 빼고 남은 잔고의 연환산 변화예요. 인출액은 세 방식이 같아서 서로 비교할 수 있어요. 잔고가 0에 가까워지면 '고갈'로 표시해요.",
         "- 세금은 반영하지 않았어요. 비용 거래당 0.1%, 현금 이자 0.", "",
         "## 1. 데이터", ""]
    L += md_table(["데이터", "기간", "거래일 수"], [[k, f"{m['start']} ~ {m['end']}", m["days"]] for k, m in meta.items()]) + [""]
    L += [f"- {x}" for x in notes] + [""]
    if checks:
        L += md_table(["비교", "기간", "주간 수익률 상관", "실제 연수익률", "가상 연수익률"],
                      [[k, f"{v['start']} ~ {v['end']}", f"{v['corr']:.3f}", pct(v["cagr_real"]), pct(v["cagr_syn"])]
                       for k, v in checks.items()]) + [""]
    sec = 2
    for mode, M in MODES.items():
        Rm = R[R["mode"] == mode]
        base_dep = M["dep"]
        G0b = 17 if mode == "거치식" else 40
        L += [f"## {sec}. {mode}", ""]
        sec += 1
        # 처음 시작 기본
        L += ["### 처음부터 시작 (기본: 시작 현금 20%, 밴드 ±15%, 사다리" + (f", G {G0b}부터" ) + ")", ""]
        for name in meta:
            d = Rm[base_mask(Rm) & (Rm["dataset"] == name) & (Rm["start"] == "처음") & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)]
            if d.empty:
                continue
            r = d.iloc[0]
            f = lambda x: "고갈" if x else ""
            rows = [["**올인 Buy&Hold**", f"x{r.bh_final:.1f}{f(r.bh_ruin)}", pct(r.bh_cagr), pct(r.bh_mdd), "0%"],
                    ["VR", f"x{r.final:.1f}{f(r.ruin)}", pct(r.cagr), pct(r.mdd), f"{r.cash_avg * 100:.0f}%"],
                    [f"고정 혼합 (현금 {r.cash_avg * 100:.0f}%)", f"x{r.mix_final:.1f}", pct(r.mix_cagr), pct(r.mix_mdd), f"{r.cash_avg * 100:.0f}%"]]
            L += [f"**{name}** ({r.start_date}~)", ""] + md_table(["구분", "최종 잔고 배수", "연환산 잔고", "최대낙폭", "평균 현금"], rows) + [""]
        # 승패
        B = Rm[base_mask(Rm) & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)]
        n = len(B)
        L += ["### 모든 데이터와 시작 시점 합산 (기본 설정)", "",
              f"케이스 {n}개. 올인 대비 연수익 승 {int((B['d_bh_cagr'] > 0).sum())}/{n}, 올인 대비 낙폭 승 {int((B['d_bh_mdd'] > 0).sum())}/{n}, "
              f"고정 혼합 대비 연수익 승 {int((B['d_mix_cagr'] > 0).sum())}/{n}, 낙폭 승 {int((B['d_mix_mdd'] > 0).sum())}/{n}, "
              f"둘 다 {int(((B['d_mix_cagr'] > 0) & (B['d_mix_mdd'] > 0)).sum())}/{n}.", ""]
        # 민감도
        L += ["### 설정을 바꿨을 때 (다른 값은 기본 유지, 전체 합산)", ""]
        rows = []
        def add(label, d):
            k = len(d)
            if k:
                rows.append([label, k, f"{int((d['d_bh_cagr'] > 0).sum())}/{k}", pp(float(d['d_bh_cagr'].mean())), pp(float(d['d_bh_mdd'].mean())),
                             f"{int((d['d_mix_cagr'] > 0).sum())}/{k}", pp(float(d['d_mix_cagr'].mean())), pp(float(d['d_mix_mdd'].mean()))])
        base = (Rm["fill"] == "ladder") & (Rm["band"] == BASE_BAND) & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)
        add("기본", Rm[base])
        for G0 in M["G0s"]:
            if G0 != G0b:
                add(f"G 시작 {G0}", Rm[(Rm["fill"] == "ladder") & (Rm["band"] == BASE_BAND) & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0) & (Rm["dep"] == base_dep)])
        for dp in M["deps"]:
            if dp != base_dep:
                add(f"인출 {abs(dp)}%/주기", Rm[(Rm["fill"] == "ladder") & (Rm["band"] == BASE_BAND) & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0b) & (Rm["dep"] == dp)])
        for f0 in F0S:
            if f0 != BASE_F0:
                add(f"시작 현금 {int(f0 * 100)}%", Rm[(Rm["fill"] == "ladder") & (Rm["band"] == BASE_BAND) & (Rm["f0"] == f0) & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)])
        for bd in BANDS:
            if bd != BASE_BAND:
                add(f"밴드 ±{int(bd * 100)}%", Rm[(Rm["fill"] == "ladder") & (Rm["band"] == bd) & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)])
        add("종가 체결", Rm[(Rm["fill"] == "close") & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0b) & (Rm["dep"] == base_dep)])
        L += md_table(["설정", "케이스", "올인 대비 연수익 승", "평균 Δ연수익(올인)", "평균 Δ낙폭(올인)", "혼합 대비 연수익 승", "평균 Δ연수익(혼합)", "평균 Δ낙폭(혼합)"], rows) + [""]
        # 시작 시점
        L += ["### 시작 시점별 (기본 설정)", ""]
        rows = [[r.dataset, f"{r.start} ({r.start_date})", pct(r.bh_cagr), pct(r.bh_mdd), pct(r.cagr), pct(r.mdd), pct(r.mix_cagr), pct(r.mix_mdd),
                 ("고갈" if r.ruin else "") + ("/올인고갈" if r.bh_ruin else "")] for r in B.itertuples()]
        L += md_table(["데이터", "시작", "올인 연수익", "올인 낙폭", "VR 연수익", "VR 낙폭", "혼합 연수익", "혼합 낙폭", "비고"], rows) + [""]
        if mode == "인출식":
            L += ["### 인출 속도별 고갈(잔고 0 근처) 횟수 (기본 설정)", ""]
            rows = []
            for dp in M["deps"]:
                d = Rm[(Rm["fill"] == "ladder") & (Rm["band"] == BASE_BAND) & (Rm["f0"] == BASE_F0) & (Rm["G0"] == G0b) & (Rm["dep"] == dp)]
                rows.append([f"{abs(dp)}%/주기", len(d), int(d["ruin"].sum()), int(d["bh_ruin"].sum())])
            L += md_table(["인출", "케이스", "VR 고갈", "올인 고갈"], rows) + [""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += [f"## {sec}. 읽을 때 주의할 점", "",
          "- 체결 가정(사다리/종가)과 3배 가상 데이터는 근사예요. 닷컴·2008 구간은 특히 민감해요.",
          "- 시작 시점과 데이터에 따라 결과가 크게 갈려요. 합산 승패와 시작 시점별 표를 같이 보세요.",
          "- 이 표는 규칙 비교용이고 투자 조언이 아니에요.", ""]
    return "\n".join(L)


def telegram_summary(R, errors, title, file):
    lines = [f"📊 VR 2차(시트 규칙) 완료 [{title}] (docs/{file}.md)", ""]
    for mode, M in MODES.items():
        Rm = R[R["mode"] == mode]
        G0b = 17 if mode == "거치식" else 40
        B = Rm[base_mask(Rm) & (Rm["G0"] == G0b) & (Rm["dep"] == M["dep"])]
        n = len(B)
        lines.append(f"{mode}: 올인 대비 연수익 승 {int((B['d_bh_cagr'] > 0).sum())}/{n}, 낙폭 승 {int((B['d_bh_mdd'] > 0).sum())}/{n} · "
                     f"혼합 대비 연수익 승 {int((B['d_mix_cagr'] > 0).sum())}/{n}, 낙폭 승 {int((B['d_mix_mdd'] > 0).sum())}/{n}")
    return "\n".join(lines + [""] + [f"❌ {e}" for e in errors])


def main(preset="3x"):
    if preset not in b2.PRESETS:
        raise SystemExit(f"알 수 없는 프리셋: {preset}")
    P = b2.PRESETS[preset]
    file = f"backtest_vr2_{preset}"
    expected = b2.expected_week_start(datetime.now(timezone.utc))
    datasets, checks, notes, errors = vr.load_daily(expected, preset)
    if not datasets:
        b2.send_telegram("❌ VR 2차 백테스트 실패: " + " / ".join(errors))
        sys.exit(1)
    R, meta = run_all(datasets)
    md = render(R, meta, checks, notes, errors, P["lev"], P["title"])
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
        b2.send_telegram(f"❌ VR 2차 백테스트 오류: {e}")
        raise
