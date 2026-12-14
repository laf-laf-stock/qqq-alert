"""SPY·QQQ·TQQQ·SOXL 주봉 종가 기준 104주/208주 이동평균선 + RSI 점검, 텔레그램 알림.
SOXL은 백테스트에서 고른 매수·매도 단계 알림(참고용)도 함께 보내요.

안전 장치: '이번 주 금요일 마감 주봉'이 확인될 때까지 다시 조회하고,
끝까지 확인되지 않으면 직전 주 데이터로 신호를 내지 않고 '확인 불가' 메시지를 보내요.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import yfinance as yf

# 티커별 설정
#   near      : 이동평균선까지 이 % 이내로 가까워지면 접근 알림
#   rsi_alert : 주봉 RSI가 RSI_LIMIT 이하일 때 알림을 보낼지 (값 자체는 항상 표시)
TICKERS = {
    "SPY": {"near": 5.0, "rsi_alert": False},
    "QQQ": {"near": 5.0, "rsi_alert": False},
    "TQQQ": {"near": 10.0, "rsi_alert": True},
    "SOXL": {"near": 10.0, "rsi_alert": True},
}
RSI_PERIOD = 14
RSI_LIMIT = 30
MA_S, MA_L = 104, 208     # 이동평균 주 수 (2년, 4년). data.json의 d100/d200 키는 예전 이름 그대로 두었어요.

# SOXL 매수·매도 규칙 (백테스트 2와 같은 정의)
LAD_STEP = 0.10                                        # 매수: 사이클 시작가에서 -10%씩
LAD_W = [1, 2, 3, 4, 5, 6, 7]                          # 단계별 비율(합 28). 예산 대비 % = w/합
SELL_RSI = (70, 75)                                    # 매도 1·2단계: RSI와 이격도 상위 조건 동시 충족
SELL_Q = (80, 90)                                      # 이격도(208주선 대비) 분위수
SELL_DD = -0.25                                        # 매도 3단계: 52주 고점 대비 -25%
MIN_HISTORY = 104
MAX_TRIES = 6      # 최신 주봉이 확인될 때까지 최대 조회 횟수
WAIT_SEC = 240     # 조회 사이 대기 시간(초) → 최대 약 20분
KST = timezone(timedelta(hours=9))


def expected_week_start(now_utc):
    """지금 기준으로 '마감이 끝난 가장 최근 주'의 월요일 날짜.

    금요일 21:30(UTC) 이후에는 그 주가, 그 전에는 직전 주가 기준이에요.
    (겨울철 미국장 마감 21:00 UTC + 30분 여유. 서머타임에는 더 일찍 마감해요.)
    """
    monday = (now_utc - timedelta(days=now_utc.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0)
    if now_utc < monday + timedelta(days=4, hours=21, minutes=30):
        monday -= timedelta(days=7)
    return monday.date()


def load_weekly(ticker, expected):
    df = yf.download(ticker, period="max", interval="1wk",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    close = df["Close"]
    if hasattr(close, "columns"):  # 버전에 따라 열 구조가 다를 수 있음
        close = close[ticker]
    close = close.dropna()
    # 아직 끝나지 않은 주(기준 주보다 뒤의 막대)는 제외
    close = close[[d.date() <= expected for d in close.index]]
    if close.empty:
        raise RuntimeError("완성된 주봉 데이터가 없어요.")
    return close


def weekly_rsi(close, period=RSI_PERIOD):
    """주봉 RSI (Wilder 방식)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def weekly_rsi_sma(close, period=RSI_PERIOD):
    """단순평균 방식 RSI. 증권사 차트(RSI 14)와 같은 값이에요."""
    delta = close.diff()
    g = delta.clip(lower=0).rolling(period).mean()
    l = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + g / l)


def soxl_replay(close):
    """주봉 이력을 처음부터 다시 돌려 현재 매수 사이클/매도 단계 상태와 이번 주 이벤트를 구해요.

    백테스트(backtest2.simulate)와 같은 규칙: 종가가 단기선 아래로 내려가면 매수 사이클 시작,
    위로 올라오면 종료. 매수는 기준가에서 -10%씩 7단계, 매도 신호는 보유 구간에서 단계당 사이클에 한 번.
    """
    c = close.astype(float)
    n = len(c)
    ms = c.rolling(MA_S).mean().to_numpy()
    ml = c.rolling(MA_L).mean()
    rsi = weekly_rsi(c).to_numpy()
    dist = (c / ml - 1).to_numpy()
    dd = (c / c.rolling(52, min_periods=1).max() - 1).to_numpy()
    cl = c.to_numpy()
    pq = np.full((len(SELL_Q), n), np.nan)
    for t in range(n):
        h = dist[: t + 1]
        h = h[~np.isnan(h)]
        if len(h) >= MIN_HISTORY:
            pq[:, t] = np.percentile(h, SELL_Q)
    valid = np.where(~np.isnan(pq[0]))[0]
    if len(valid) == 0:
        raise RuntimeError("SOXL 규칙 계산에 필요한 데이터가 부족해요.")
    start = int(valid[0])
    masks = [(rsi >= SELL_RSI[0]) & (dist >= pq[0]),
             (rsi >= SELL_RSI[1]) & (dist >= pq[1]),
             dd <= SELL_DD]
    phase, fired, ref, lvl = "HOLD", [False] * 3, 0.0, 0
    events = []                                   # (인덱스, 종류, 값)
    for t in range(start + 1, n):
        price = cl[t]
        if phase == "HOLD":
            if price < ms[t]:
                phase, ref, lvl = "BUY", price, 0
                events.append((t, "START", ref))
        elif price >= ms[t]:
            phase, fired = "HOLD", [False] * 3
            events.append((t, "END", price))
        if phase == "BUY":
            while lvl < len(LAD_W) and price <= ref * (1 - LAD_STEP) ** (lvl + 1):
                lvl += 1
                events.append((t, "BUY", lvl))
        else:
            for j in range(3):
                if not fired[j] and masks[j][t]:
                    fired[j] = True
                    events.append((t, "SELL", j + 1))
    return {"phase": phase, "ref": ref, "lvl": lvl, "fired": fired, "events": events,
            "rsi": float(rsi[-1]), "dist": float(dist[-1]), "dd": float(dd[-1]),
            "q": [float(x) for x in pq[:, -1]], "last": n - 1, "ma_s": float(ms[-1])}


def soxl_lines(close):
    st = soxl_replay(close)
    last = st["last"]
    now = [e for e in st["events"] if e[0] == last]
    lines = ["", f"[SOXL 매수·매도 규칙 · 참고용, 백테스트 기준]"]
    alert = False
    c = float(close.iloc[-1])
    for _, kind, v in now:
        alert = True
        if kind == "START":
            lines.append(f"🔴 {MA_S}주선 아래로 내려와 매수 사이클이 시작됐어요. 기준가 ${v:,.2f}")
        elif kind == "END":
            lines.append(f"🟢 {MA_S}주선을 회복해 매수 사이클이 끝났어요. 매도 신호 단계가 초기화돼요.")
        elif kind == "BUY":
            trig = st["ref"] * (1 - LAD_STEP) ** v
            lines.append(f"🔴 매수 {v}단계 도달 (종가 ${c:,.2f} ≤ ${trig:,.2f}): 다음 주 시가에 사이클 시작 때 현금의 {LAD_W[v - 1] / sum(LAD_W) * 100:.2f}% 매수")
        elif kind == "SELL":
            lines.append(f"🟠 매도 {v}단계 신호: 다음 주 시가에 현금화용 몫의 1/3 매도")
    if st["phase"] == "BUY":
        nxt = st["lvl"] + 1
        if nxt <= len(LAD_W):
            lines.append(f"· 매수 사이클 진행 중 (기준가 ${st['ref']:,.2f}, 현재 {st['lvl']}단계). "
                         f"다음 {nxt}단계 ${st['ref'] * (1 - LAD_STEP) ** nxt:,.2f} ({LAD_W[nxt - 1] / sum(LAD_W) * 100:.2f}%)")
        else:
            lines.append("· 매수 사이클 진행 중 (7단계 모두 소진)")
    else:
        lines.append(f"· {MA_S}주선 위 (보유 구간). 이번 사이클에 발동된 매도 단계: "
                     + (", ".join(f"{i + 1}단계" for i, f in enumerate(st["fired"]) if f) or "없음"))
        lines.append(f"· 매도 조건: ①RSI≥{SELL_RSI[0]} & {MA_L}주선 이격도≥{st['q'][0] * 100:.0f}% "
                     f"②RSI≥{SELL_RSI[1]} & 이격도≥{st['q'][1] * 100:.0f}% ③52주 고점 대비 {SELL_DD * 100:.0f}% 이하")
        lines.append(f"  현재: RSI(Wilder, 백테스트 기준) {st['rsi']:.1f}, 이격도 {st['dist'] * 100:+.0f}%, 52주 고점 대비 {st['dd'] * 100:+.0f}%")
    lines.append("  (신호는 과거 데이터에 맞춘 규칙이에요. 투자 조언이 아니에요.)")
    return alert, lines


def analyze(ticker, cfg, close):
    """한 종목을 점검해 (알림 여부, 메시지 줄들, 저장용 데이터)를 돌려줘요."""
    if len(close) < MA_L + 1:
        raise RuntimeError(f"{MA_L}주선 계산에 필요한 데이터가 부족해요.")
    ma100 = close.rolling(MA_S).mean()      # 변수 이름은 예전 그대로 (data.json 키 호환)
    ma200 = close.rolling(MA_L).mean()
    if ma100.iloc[-1] != ma100.iloc[-1] or ma200.iloc[-1] != ma200.iloc[-1]:
        raise RuntimeError(f"이동평균을 계산하지 못했어요 (주봉 {len(close)}개, 최근 {close.index[-1].date()}). 데이터에 빈 값이 있는지 확인이 필요해요.")
    rsi = weekly_rsi_sma(close)        # 증권사 차트와 같은 단순평균 방식

    c, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
    week_end = close.index[-1].date() + timedelta(days=4)  # 그 주 금요일
    lines = [f"[{ticker}] {week_end} 주봉 마감 종가 ${c:,.2f}"]
    alert = False

    for n, ma in ((MA_S, ma100), (MA_L, ma200)):
        m, m_prev = float(ma.iloc[-1]), float(ma.iloc[-2])
        dist = (c / m - 1) * 100
        lines.append(f"· {n}주선 ${m:,.2f} (현재가 대비 {dist:+.1f}%)")
        if c_prev >= m_prev and c < m:
            lines.append(f"  🔴 {n}주선 아래로 이탈했어요!")
            alert = True
        elif c_prev < m_prev and c >= m:
            lines.append(f"  🟢 {n}주선을 회복했어요.")
            alert = True
        elif 0 <= dist <= cfg["near"]:
            lines.append(f"  🟡 {n}주선까지 {cfg['near']:.0f}% 이내로 접근 중이에요.")
            alert = True
        elif dist < 0:
            lines.append(f"  ⚠️ 현재 {n}주선 아래에 있어요.")

    r = float(rsi.iloc[-1])
    lines.append(f"· 주봉 RSI({RSI_PERIOD}) {r:.1f}  (참고: Wilder 방식 {float(weekly_rsi(close).iloc[-1]):.1f})")
    if r <= RSI_LIMIT:
        if cfg["rsi_alert"]:
            lines.append(f"  🟣 RSI {RSI_LIMIT} 이하 (과매도 구간)!")
            alert = True
        else:
            lines.append(f"  (RSI {RSI_LIMIT} 이하 구간)")

    if ticker == "SOXL":
        a2, l2 = soxl_lines(close)
        alert = alert or a2
        lines += l2

    # 공개 페이지용 데이터: 가격 원본은 빼고, 이평선 대비 거리(%)와 RSI만 저장해요.
    d100 = (close / ma100 - 1) * 100
    d200 = (close / ma200 - 1) * 100
    rows = []
    for d in close.index[-260:]:  # 최근 약 5년
        def f(s):
            v = s.loc[d]
            return None if v != v else round(float(v), 2)
        rows.append({"date": str(d.date()), "d100": f(d100), "d200": f(d200), "rsi": f(rsi)})
    return alert, lines, {"near": cfg["near"], "asof": str(week_end), "rows": rows}


def save_data(new_tickers):
    """나중에 만들 웹페이지가 읽을 데이터 파일. 이번에 갱신 못 한 종목은 기존 값을 유지해요."""
    path = "docs/data.json"
    tickers = {}
    try:
        with open(path, encoding="utf-8") as fp:
            tickers = json.load(fp).get("tickers", {})
    except (OSError, ValueError):
        pass
    # 예전 형식(가격 원본이 들어 있던 데이터)은 지우고 새 형식만 남겨요.
    tickers = {k: v for k, v in tickers.items()
               if v.get("rows") and "close" not in v["rows"][0]}
    tickers.update(new_tickers)
    out = {"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
           "rsi_limit": RSI_LIMIT, "tickers": tickers}
    os.makedirs("docs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False)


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


def fetch_fresh(expected):
    """이번 주 주봉이 확인된 종목만 모아요. 확인될 때까지 여러 번 다시 조회해요."""
    fresh, last_seen, errors = {}, {}, {}
    pending = list(TICKERS)
    for attempt in range(1, MAX_TRIES + 1):
        for t in list(pending):
            errors.pop(t, None)
            try:
                close = load_weekly(t, expected)
                if close.index[-1].date() == expected:
                    fresh[t] = close
                    pending.remove(t)
                else:
                    last_seen[t] = close.index[-1].date()
            except Exception as e:  # 일시적 오류일 수 있으니 계속 재시도
                errors[t] = str(e)
        if not pending:
            break
        if attempt < MAX_TRIES:
            print(f"{attempt}차 조회: 아직 확인 안 됨 {pending}. {WAIT_SEC}초 후 다시 조회해요.")
            time.sleep(WAIT_SEC)
    return fresh, pending, last_seen, errors


def main():
    expected = expected_week_start(datetime.now(timezone.utc))
    expected_end = expected + timedelta(days=4)
    fresh, pending, last_seen, errors = fetch_fresh(expected)

    sections, data, problems = [], {}, []
    any_alert = False
    for ticker, cfg in TICKERS.items():
        if ticker in fresh:
            try:
                alert, lines, rows = analyze(ticker, cfg, fresh[ticker])
                any_alert = any_alert or alert
                sections.append("\n".join(lines))
                data[ticker] = rows
            except Exception as e:
                problems.append(ticker)
                sections.append(f"❌ {ticker} 오류: {e}")
        else:
            problems.append(ticker)
            if ticker in errors:
                sections.append(f"❌ {ticker} 오류: {errors[ticker]}")
            else:
                seen = last_seen.get(ticker)
                sections.append(
                    f"⛔ [{ticker}] {expected_end} 주봉 마감 데이터가 아직 확인되지 않았어요.\n"
                    f"  직전 주 데이터(최근 확인: {seen})로는 신호를 내지 않았어요.\n"
                    f"  증권사 앱이나 TradingView에서 직접 확인해 주세요.")

    if problems:
        head = "⚠️ 일부 종목 확인 필요"
        head += " (확인된 종목에 알림 있음)" if any_alert else " (확인된 종목은 특이사항 없음)"
    else:
        head = "🔔 알림 있음" if any_alert else "✅ 특이사항 없음"
    msg = head + "\n\n" + "\n\n".join(sections)
    if data:
        save_data(data)
    print(msg)
    send_telegram(msg)
    if problems:
        sys.exit(1)  # Actions 화면에서도 실패로 보이게


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # 고장도 알려서 '조용한 실패'를 막음
        send_telegram(f"❌ 점검 스크립트 오류: {e}")
        raise
