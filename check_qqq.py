"""SPY·QQQ·TQQQ·SOXL 주봉 종가 기준 100주/200주 이동평균선 + RSI 점검, 텔레그램 알림.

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
    df = yf.download(ticker, period="10y", interval="1wk",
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


def analyze(ticker, cfg, close):
    """한 종목을 점검해 (알림 여부, 메시지 줄들, 저장용 데이터)를 돌려줘요."""
    if len(close) < 201:
        raise RuntimeError("200주선 계산에 필요한 데이터가 부족해요.")
    ma100 = close.rolling(100).mean()
    ma200 = close.rolling(200).mean()
    rsi = weekly_rsi(close)

    c, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
    week_end = close.index[-1].date() + timedelta(days=4)  # 그 주 금요일
    lines = [f"[{ticker}] {week_end} 주봉 마감 종가 ${c:,.2f}"]
    alert = False

    for n, ma in ((100, ma100), (200, ma200)):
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
    lines.append(f"· 주봉 RSI({RSI_PERIOD}) {r:.1f}")
    if r <= RSI_LIMIT:
        if cfg["rsi_alert"]:
            lines.append(f"  🟣 RSI {RSI_LIMIT} 이하 (과매도 구간)!")
            alert = True
        else:
            lines.append(f"  (RSI {RSI_LIMIT} 이하 구간)")

    rows = []
    for d in close.index[-260:]:  # 최근 약 5년
        def f(s):
            v = s.loc[d]
            return None if v != v else round(float(v), 2)
        rows.append({"date": str(d.date()), "close": f(close),
                     "ma100": f(ma100), "ma200": f(ma200), "rsi": f(rsi)})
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
