"""주중 점검: 주봉이 끝나기 전에도 조건이 새로 생기면 텔레그램으로 미리 알려줘요 (임시 신호).

- 그 주의 최신 종가를 임시 주봉 종가로 보고 104/208주선 거리와 RSI를 다시 계산해요.
- 상태가 '바뀔 때만' 보내요: 이평선 아래로 내려감/다시 올라옴, 접근 구간 진입, RSI 30 이하 진입.
- 확정 신호는 토요일 아침의 주봉 알림이에요. 주중 신호는 금요일 종가에 따라 되돌려질 수 있어요.
- 상태는 midweek_state.json에 저장해요 (가격은 저장하지 않고 True/False만 저장).
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import yfinance as yf

import check_qqq as cq

STATE_PATH = "midweek_state.json"
KST = cq.KST


def load_with_current_week(ticker, monday):
    df = yf.download(ticker, period="10y", interval="1wk", auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    close = df["Close"]
    if hasattr(close, "columns"):
        close = close[ticker]
    close = close.dropna()
    close = close[[d.date() <= monday for d in close.index]]
    if close.empty or close.index[-1].date() != monday:
        raise LookupError("이번 주 데이터가 아직 없어요(휴장일이거나 갱신 전).")
    if len(close) < cq.MA_L + 1:
        raise RuntimeError(f"{cq.MA_L}주선 계산에 필요한 데이터가 부족해요.")
    return close


def evaluate(cfg, close):
    c = float(close.iloc[-1])
    out = {"price": c, "flags": {}, "dist": {}, "ma": {}}
    for key, n in (("s", cq.MA_S), ("l", cq.MA_L)):
        m = float(close.rolling(n).mean().iloc[-1])
        dist = (c / m - 1) * 100
        out["ma"][key], out["dist"][key] = m, dist
        out["flags"][f"below_{key}"] = dist < 0
        out["flags"][f"near_{key}"] = 0 <= dist <= cfg["near"]
    r = float(cq.weekly_rsi_sma(close).iloc[-1])
    out["rsi"] = r
    out["flags"]["rsi_low"] = bool(cfg["rsi_alert"] and r <= cq.RSI_LIMIT)
    return out


def events(ticker, cfg, prev, cur):
    """이전 상태(prev)와 비교해 새로 생긴 변화만 문장으로 만들어요."""
    lines = []
    for key, n in (("s", cq.MA_S), ("l", cq.MA_L)):
        was_below, is_below = prev.get(f"below_{key}"), cur["flags"][f"below_{key}"]
        d, m = cur["dist"][key], cur["ma"][key]
        if is_below and not was_below:
            lines.append(f"🔴 {n}주선 아래로 내려왔어요 ({n}주선 ${m:,.2f} 대비 {d:+.1f}%)")
        elif was_below and not is_below:
            lines.append(f"🟢 {n}주선 위로 다시 올라왔어요 ({n}주선 ${m:,.2f} 대비 {d:+.1f}%)")
        elif cur["flags"][f"near_{key}"] and not prev.get(f"near_{key}") and not is_below:
            lines.append(f"🟡 {n}주선까지 {cfg['near']:.0f}% 이내로 접근했어요 (현재 {d:+.1f}%)")
    if cur["flags"]["rsi_low"] and not prev.get("rsi_low"):
        lines.append(f"🟣 RSI {cur['rsi']:.1f}로 {cq.RSI_LIMIT} 이하에 들어왔어요 (과매도 구간)")
    return lines


def load_state():
    try:
        with open(STATE_PATH, encoding="utf-8") as fp:
            return json.load(fp).get("tickers")
    except (OSError, ValueError):
        return None


def save_state(tickers):
    with open(STATE_PATH, "w", encoding="utf-8") as fp:
        json.dump({"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"), "tickers": tickers}, fp, ensure_ascii=False)


def main():
    now = datetime.now(timezone.utc)
    monday = now.date() - timedelta(days=now.weekday())
    prev_all = load_state()
    first_run = prev_all is None
    prev_all = prev_all or {}
    new_state, blocks, errors, skipped = dict(prev_all), [], {}, []
    for ticker, cfg in cq.TICKERS.items():
        try:
            close = load_with_current_week(ticker, monday)
        except LookupError as e:
            skipped.append(ticker)
            continue
        except Exception as e:
            errors[ticker] = str(e)
            continue
        cur = evaluate(cfg, close)
        new_state[ticker] = cur["flags"]
        if first_run:
            continue
        ev = events(ticker, cfg, prev_all.get(ticker, {}), cur)
        if ev:
            asof = close.index[-1].date() + timedelta(days=min(now.weekday(), 4))
            blocks.append(f"[{ticker}] 임시 종가 ${cur['price']:,.2f}\n" + "\n".join(ev))
    if skipped and len(skipped) == len(cq.TICKERS):
        print("이번 주 데이터가 없어 건너뜁니다(휴장일 등).")
        return
    if errors and len(errors) + len(skipped) == len(cq.TICKERS):
        cq.send_telegram("⚠️ 주중 점검 실패: " + " / ".join(f"{k}: {v}" for k, v in errors.items()))
        sys.exit(1)
    save_state(new_state)
    if first_run:
        cq.send_telegram("✅ 주중 점검을 시작했어요. 평일 아침에 상태가 바뀌면 '임시' 알림이 와요. 확정 신호는 토요일 아침 주봉 알림을 기준으로 보세요.")
        return
    if blocks:
        msg = "🔔 주중 점검 (임시 · 금요일 마감 전)\n\n" + "\n\n".join(blocks)
        msg += "\n\n※ 주봉 종가로 확정되기 전이라 금요일에 되돌려질 수 있어요. 확정은 토요일 아침 알림이에요."
        if errors:
            msg += "\n(일부 종목 조회 실패: " + ", ".join(errors) + ")"
        cq.send_telegram(msg)
    elif errors:
        cq.send_telegram("⚠️ 주중 점검 일부 종목 조회 실패: " + " / ".join(f"{k}: {v}" for k, v in errors.items()))
    else:
        print("새로 바뀐 상태가 없어요.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        cq.send_telegram(f"❌ 주중 점검 오류: {e}")
        raise
