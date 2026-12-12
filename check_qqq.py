"""QQQ 주봉 종가 기준 100주/200주 이동평균선 점검 + 텔레그램 알림."""
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import yfinance as yf

TICKER = "QQQ"
NEAR_PCT = 5.0  # 이동평균선까지 이 % 이내로 가까워지면 접근 알림
KST = timezone(timedelta(hours=9))


def load_weekly():
    df = yf.download(TICKER, period="10y", interval="1wk",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했어요.")
    close = df["Close"]
    if hasattr(close, "columns"):  # 버전에 따라 열 구조가 다를 수 있음
        close = close[TICKER]
    close = close.dropna()
    # 아직 끝나지 않은 이번 주 막대는 제외 (금요일 마감 전에 실행한 경우 대비)
    # 주봉 날짜는 그 주 월요일 0시(UTC) 기준이고, 금요일 미국장 마감은 약 21시(UTC)예요.
    # 월요일 + 4일 22시 = 금요일 22시(UTC)부터 완성된 주봉으로 봐요.
    now_utc = datetime.now(timezone.utc)
    last_start = close.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
    if now_utc < last_start + timedelta(days=4, hours=22):
        close = close.iloc[:-1]
    return close


def build_message(close):
    ma100 = close.rolling(100).mean()
    ma200 = close.rolling(200).mean()

    c, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
    week_end = close.index[-1].date() + timedelta(days=4)  # 그 주 금요일
    lines = [f"[{TICKER} 주간 점검] 기준일 {week_end} (주봉 마감)",
             f"주봉 종가: ${c:,.2f}"]
    alert = False

    for n, ma in ((100, ma100), (200, ma200)):
        m, m_prev = float(ma.iloc[-1]), float(ma.iloc[-2])
        dist = (c / m - 1) * 100
        lines.append(f"{n}주선: ${m:,.2f} (현재가 대비 {dist:+.1f}%)")
        if c_prev >= m_prev and c < m:
            lines.append(f"🔴 {n}주선 아래로 이탈했어요!")
            alert = True
        elif c_prev < m_prev and c >= m:
            lines.append(f"🟢 {n}주선을 회복했어요.")
            alert = True
        elif 0 <= dist <= NEAR_PCT:
            lines.append(f"🟡 {n}주선까지 {NEAR_PCT:.0f}% 이내로 접근 중이에요.")
            alert = True
        elif dist < 0:
            lines.append(f"⚠️ 현재 {n}주선 아래에 있어요.")

    head = "🔔 알림 있음" if alert else "✅ 정상 작동 중 (특이사항 없음)"
    return head + "\n" + "\n".join(lines), ma100, ma200


def save_data(close, ma100, ma200):
    """나중에 만들 웹페이지가 읽을 데이터 파일."""
    rows = []
    for d in close.index[-260:]:  # 최근 약 5년
        def f(s):
            v = s.loc[d]
            return None if v != v else round(float(v), 2)
        rows.append({"date": str(d.date()), "close": f(close),
                     "ma100": f(ma100), "ma200": f(ma200)})
    out = {"ticker": TICKER,
           "updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
           "rows": rows}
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


if __name__ == "__main__":
    try:
        close = load_weekly()
        if len(close) < 201:
            raise RuntimeError("200주선 계산에 필요한 데이터가 부족해요.")
        msg, m100, m200 = build_message(close)
        save_data(close, m100, m200)
        print(msg)
        send_telegram(msg)
    except Exception as e:  # 고장도 알려서 '조용한 실패'를 막음
        send_telegram(f"❌ QQQ 점검 스크립트 오류: {e}")
        raise
