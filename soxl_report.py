"""SOXL 매수·매도 규칙 요약: 연수익률, 최대낙폭, 낙폭 이후 회복 기간.

규칙 (모두 104/208주선, 주봉 종가 신호, 다음 주 시가 체결, 비용 0.1%)
  - 고수익형: 매수 B1(하락 -10%씩 7단계) + 매도 '과열+꺾임 조합'
  - 안정형  : 매수 B1 + 매도 '이격도 상위'
  - 현금화용 몫 20/30/50%
비교: 같은 기간 Buy & Hold. 데이터: SOXL 실제, SOX 가상 3배.
"""
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest2 as b2

NEW_W = [w / 28.0 for w in (1, 2, 3, 4, 5, 6, 7)]                       # 텔레그램 알림과 같은 비율
OLD_W = [w / 800.0 for w in (10, 20, 30, 40, 100, 200, 400)]            # 이전 보고서 비율
RULES = {
    "알림 규칙: 점점 증가 + 고수익형 매도": ("B1", "MIX", NEW_W),
    "점점 증가 + 안정형(이격도) 매도": ("B1", "DIST", NEW_W),
    "(참고) 예전 비율 + 고수익형 매도": ("B1", "MIX", OLD_W),
}
PORTIONS = [0.2, 0.3, 0.5]


def weeks_text(w):
    if w is None:
        return "아직 미회복"
    m = w / 52.1775 * 12
    return f"{m / 12:.1f}년 ({int(round(m))}개월)" if m >= 12 else f"{int(round(m))}개월"


def drawdown_info(eq, dates):
    eq = np.asarray(eq, float)
    run = np.maximum.accumulate(eq)
    dd = eq / run - 1
    tr = int(np.argmin(dd))
    pk = int(np.argmax(eq[: tr + 1]))
    rec = next((j for j in range(tr + 1, len(eq)) if eq[j] >= eq[pk]), None)
    under = longest = 0                       # 가장 오래 '전고점 아래'였던 기간(주)
    for e, r in zip(eq, run):
        under = under + 1 if e < r else 0
        longest = max(longest, under)
    below, longest_p = 0, 0                    # 시작 금액 아래에 머문 가장 긴 기간(주)
    for e in eq:
        below = below + 1 if e < eq[0] else 0
        longest_p = max(longest_p, below)
    d = lambda i: str(dates[i].date()) if i is not None else "–"
    return {"mdd": float(dd[tr]), "peak": d(pk), "trough": d(tr), "rec": d(rec),
            "w_peak_trough": tr - pk, "w_trough_rec": None if rec is None else rec - tr,
            "w_total": None if rec is None else rec - pk, "w_longest_under": longest,
            "w_below_start": longest_p, "now_dd": float(dd[-1])}


def cagr_of(eq, dates):
    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    f = eq[-1] / eq[0]
    return f ** (1 / years) - 1 if f > 0 else -1.0


def run_dataset(name, df):
    F = b2.build_features(df)
    out = []
    for label, i0 in b2.start_points(F):
        O, C = F["open"], F["close"]
        sh = 100.0 * (1 - b2.FEE) / O[i0 + 1]
        beq = sh * C[i0 + 1:]
        bdates = F["dates"][i0 + 1:]
        entry = {"dataset": name, "start": label, "start_date": str(F["dates"][i0 + 1].date()),
                 "bh": {"cagr": cagr_of(beq, bdates), **drawdown_info(beq, bdates)}, "rules": []}
        for rname, (buy, fam, wts) in RULES.items():
            masks = b2.rung_masks(F, fam, "base")
            b2.LAD_W = wts                                  # simulate가 이 값을 읽어요
            for p in PORTIONS:
                res = b2.simulate(F, masks, p, buy, i0, log=True)
                if res is None:
                    continue
                entry["rules"].append({"rule": rname, "portion": p, "cagr": res["cagr"],
                                       "cash_avg": res["cash_avg"], "buys": res["buys"], "sells": res["sells"],
                                       **drawdown_info(res["eq"], res["eq_dates"])})
        out.append(entry)
    return out


def render(results, notes, errors):
    L = ["# SOXL 규칙 요약: 수익률, 최대낙폭, 회복 기간", "",
         f"생성: {datetime.now(b2.KST).strftime('%Y-%m-%d %H:%M KST')}", "",
         "규칙: 104/208주선, 주봉 종가 신호, 다음 주 시가 체결, 비용 0.1%, 현금 이자 0. 매도는 현금화용 몫의 1/3씩 3단계.",
         "- **알림 규칙**(텔레그램과 동일): 매수 사이클 시작가에서 -10%씩 7단계, 단계별 비율 1/2/3/4/5/6/7(예산의 3.6~25%). "
         "매도는 '과열+꺾임 조합'(RSI70&이격도 상위20% / RSI75&상위10% / 52주 고점 대비 -25%)을 현금화용 몫의 1/3씩.",
         "- 비교용으로 안정형 매도(이격도 상위 20/10/5%)와, 이전 보고서의 매수 비율(10/20/30/40/100/200/400)도 같이 돌렸어요.",
         "- 규칙 후보 36개 중에서 수익이 높았던 것을 고른 거라 **과거에 맞춘 값**이에요. 앞으로도 이만큼 나온다는 뜻이 아니에요.",
         "- 회복 기간은 '최대낙폭 고점 → 그 고점을 다시 넘을 때까지'예요. 저점 이후 기간도 따로 보여줘요.", ""]
    L += [f"- {x}" for x in notes] + [""]
    for res in results:
        for e in res:
            b = e["bh"]
            L += [f"## {e['dataset']} · {e['start']} 시작 ({e['start_date']}~)", ""]
            rows = [["**Buy & Hold**", "–", pct(b["cagr"]), pct(b["mdd"]), f"{b['peak']} → {b['trough']}",
                     b["rec"], weeks_text(b["w_trough_rec"]), weeks_text(b["w_total"]), weeks_text(b["w_longest_under"]), "–", pct(b["now_dd"])]]
            for r in e["rules"]:
                rows.append([r["rule"], f"{int(r['portion'] * 100)}%", pct(r["cagr"]), pct(r["mdd"]),
                             f"{r['peak']} → {r['trough']}", r["rec"], weeks_text(r["w_trough_rec"]),
                             weeks_text(r["w_total"]), weeks_text(r["w_longest_under"]), f"{r['cash_avg'] * 100:.0f}%", pct(r["now_dd"])])
            L += b2.md_table(["규칙", "현금화용", "연수익률", "최대낙폭", "낙폭 구간(고점 → 저점)", "회복일", "저점 → 회복",
                              "고점 → 회복", "가장 긴 전고점 아래 기간", "평균 현금", "지금 낙폭"], rows) + [""]
            L += ["- '지금 낙폭'은 마지막 주 기준 평가금이 그때까지의 최고 평가금보다 몇 % 아래인지예요.", ""]
    for e in errors:
        L += [f"> ❌ {e}", ""]
    L += ["## 읽을 때 주의할 점", "",
          "- 낙폭이 -80% 안팎이면 회복에 필요한 수익률은 +400% 이상이에요. 회복 기간이 길어요.",
          "- 3배 가상 데이터(SOX)는 근사값이에요. 2000년 시작은 거의 전액 손실 구간이 있어요.",
          "- 투자 조언이 아니에요.", ""]
    return "\n".join(L)


pct = b2.pct


def telegram_summary(results, errors):
    lines = ["📊 SOXL 규칙 요약 완료 (docs/soxl_report.md)", ""]
    for res in results:
        for e in res:
            if e["start"] != "처음":
                continue
            b = e["bh"]
            lines.append(f"{e['dataset']} (B&H {pct(b['cagr'])} / {pct(b['mdd'])}, 회복 {weeks_text(b['w_total'])})")
            for r in e["rules"]:
                if r["portion"] == 0.3:
                    lines.append(f"· {r['rule'][:12]} 30%: {pct(r['cagr'])} / {pct(r['mdd'])}, 회복 {weeks_text(r['w_total'])}, 지금 {pct(r['now_dd'])}")
    return "\n".join(lines + [""] + [f"❌ {x}" for x in errors])


def main():
    expected = b2.expected_week_start(datetime.now(timezone.utc))
    datasets, checks, notes, errors = b2.load_datasets(expected, "3x")
    use = {k: v for k, v in datasets.items() if k.startswith("SOXL") or k.startswith("SOX ")}
    if not use:
        b2.send_telegram("❌ SOXL 요약 실패: " + " / ".join(errors))
        sys.exit(1)
    results = [run_dataset(k, v) for k, v in use.items()]
    md = render(results, notes, errors)
    os.makedirs("docs", exist_ok=True)
    with open("docs/soxl_report.md", "w", encoding="utf-8") as fp:
        fp.write(md)
    print(md)
    b2.send_telegram(telegram_summary(results, errors))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        b2.send_telegram(f"❌ SOXL 요약 오류: {e}")
        raise
