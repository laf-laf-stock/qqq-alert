"""QQQ·TQQQ·SOXL 주봉 종가 기준 100주/200주 이동평균선 + RSI 점검, 텔레그램 알림."""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import yfinance as yf

# 티커별 설정
#   near      : 이동평균선까지 이 % 이내로 가까워지면 접근 알림
#   rsi_alert : 주봉 RSI가 RSI_LIMIT 이하일 때 알림을 보낼지 (값 자체는 항상 표시)
TICKERS = {
    "QQQ": {"near": 5.0, "rsi_alert": False},
    "TQQQ": {"near": 10.0, "rsi_alert": True},
    "SOXL": {"near": 10.0, "rsi_alert": True},
}
RSI_PERIOD = 14
RSI_LIMIT = 30
KST = timezone(timedelta(hours=9))


def load_weekly(ticker):
    df = yf.download(ticker, period="10y", interval="1wk",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    close = df["Close"]
    if hasattr(close, "columns"):  # 버전에 따라 열 구조가 다를 수 있음
        close = close[ticker]
    close = close.dropna()
    # 아직 끝나지 않은 이번 주 막대는 제외 (금요일 마감 전에 실행한 경우 대비)
    # 주봉 날짜는 그 주 월요일 0시(UTC) 기준이고, 금요일 미국장 마감은 약 21시(UTC)예요.
    # 월요일 + 4일 22시 = 금요일 22시(UTC)부터 완성된 주봉으로 봐요.
    now_utc = datetime.now(timezone.utc)
    last_start = close.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
    if now_utc < last_start + timedelta(days=4, hours=22):
        close = close.iloc[:-1]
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
    return alert, lines, {"near": cfg["near"], "rows": rows}


def save_data(data):
    """나중에 만들 웹페이지가 읽을 데이터 파일."""
    out = {"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
           "rsi_limit": RSI_LIMIT, "tickers": data}
    os.makedirs("docs", exist_ok=True)
    with open("docs/data.json", "w", encoding="utf-8") as fp:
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


def main():
    sections, data, errors = [], {}, []
    any_alert = False
    for ticker, cfg in TICKERS.items():
        try:
            alert, lines, rows = analyze(ticker, cfg, load_weekly(ticker))
            any_alert = any_alert or alert
            sections.append("\n".join(lines))
            data[ticker] = rows
        except Exception as e:  # 한 종목이 실패해도 나머지는 계속 진행
            errors.append(f"❌ {ticker} 오류: {e}")

    head = "🔔 알림 있음" if any_alert else "✅ 정상 작동 중 (특이사항 없음)"
    msg = head + "\n\n" + "\n\n".join(sections + errors)
    if data:
        save_data(data)
    print(msg)
    send_telegram(msg)
    if errors:
        sys.exit(1)  # Actions 화면에서도 실패로 보이게


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # 고장도 알려서 '조용한 실패'를 막음
        send_telegram(f"❌ 점검 스크립트 오류: {e}")
        raise
