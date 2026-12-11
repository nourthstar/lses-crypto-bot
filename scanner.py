import os
import time
import json
import math
import requests
import numpy as np
import pandas as pd

# ==============================
# LSES CRYPTO SIGNAL BOT
# ==============================

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

BASE = "https://contract.mexc.com"
TOP_COINS = 50
MIN_SCORE = 65
LIQUIDITY_PERIOD = 12
ATR_BUFFER = 0.30
MAX_RISK_ATR = 3.0
TP3_R = 2.5
COOLDOWN = 5

STATE_FILE = "scanner_state.json"


def telegram(message):
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=20
        )
        if not response.ok:
            raise RuntimeError("Telegram HTTP error")
        if not response.json().get("ok"):
            raise RuntimeError("Telegram API error")
    except requests.RequestException:
        raise RuntimeError("Telegram connection failed") from None


def mexc(path, params=None):
    response = requests.get(
        BASE + path,
        params=params,
        timeout=20
    )
    response.raise_for_status()
    result = response.json()

    if not result.get("success"):
        raise RuntimeError("MEXC API error")

    return result["data"]


def get_symbols():
    tickers = mexc("/api/v1/contract/ticker")
    contracts = mexc("/api/v1/contract/detail")

    if isinstance(tickers, dict):
        tickers = [tickers]

    if isinstance(contracts, dict):
        contracts = [contracts]

    allowed = {
        x["symbol"]
        for x in contracts
        if x.get("state") == 0
        and x.get("symbol", "").endswith("_USDT")
    }

    coins = [
        x for x in tickers
        if x.get("symbol") in allowed
        and float(x.get("amount24") or 0) > 0
    ]

    coins.sort(
        key=lambda x: float(x.get("amount24") or 0),
        reverse=True
    )

    return [x["symbol"] for x in coins[:TOP_COINS]]


def candles(symbol, interval, seconds, count=800):
    now = int(time.time())

    data = mexc(
        f"/api/v1/contract/kline/{symbol}",
        {
            "interval": interval,
            "start": now - count * seconds,
            "end": now
        }
    )

    df = pd.DataFrame({
        "time": data["time"],
        "open": data["open"],
        "high": data["high"],
        "low": data["low"],
        "close": data["close"],
        "volume": data["vol"]
    })

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    df = df.sort_values("time")
    df = df.drop_duplicates("time")

    # Sadece kapanmis mumlar
    df = df[df["time"] + seconds <= now]

    return df.reset_index(drop=True)


def rma(series, length):
    values = series.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    seed = []
    previous = np.nan

    for i, value in enumerate(values):
        if not np.isfinite(value):
            continue

        if not np.isfinite(previous):
            seed.append(value)
            if len(seed) == length:
                previous = np.mean(seed)
                result[i] = previous
        else:
            previous = (
                previous * (length - 1) + value
            ) / length
            result[i] = previous

    return pd.Series(result, index=series.index)


def bars_since(condition):
    result = []
    last = -10000

    for i, value in enumerate(condition):
        if bool(value):
            last = i
        result.append(i - last)

    return pd.Series(result, index=condition.index)


def analyse(df, htf):
    df = df.copy()
    htf = htf.copy()

    # Kesinlesmis 1 saatlik trend
    htf["ema"] = htf["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    htf["prev_ema"] = htf["ema"].shift(1)
    htf["available"] = htf["time"] + 3600

    htf = htf.rename(columns={
        "close": "hclose",
        "ema": "hema",
        "prev_ema": "hprev"
    })

    df = pd.merge_asof(
        df.sort_values("time"),
        htf[[
            "available", "hclose",
            "hema", "hprev"
        ]].sort_values("available"),
        left_on="time",
        right_on="available",
        direction="backward"
    )

    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df["volume"]

    # ATR
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr = rma(tr, 14)

    up = df["hclose"] > df["hema"]
    dn = df["hclose"] < df["hema"]

    strong_up = (
        up
        & (df["hema"] > df["hprev"])
        & (df["hclose"] - df["hema"] > 2 * atr)
    )

    strong_dn = (
        dn
        & (df["hema"] < df["hprev"])
        & (df["hema"] - df["hclose"] > 2 * atr)
    )

    # Likidite supurmesi
    old_low = l.shift(1).rolling(
        LIQUIDITY_PERIOD
    ).min()

    old_high = h.shift(1).rolling(
        LIQUIDITY_PERIOD
    ).max()

    sweep_l = (l < old_low) & (c > old_low)
    sweep_s = (h > old_high) & (c < old_high)

    recent_l = bars_since(sweep_l) <= 3
    recent_s = bars_since(sweep_s) <= 3

    # Mikro piyasa yapisi
    bos_l = c > h.shift(1).rolling(3).max()
    bos_s = c < l.shift(1).rolling(3).min()

    # Mum ve fiyat baskisi
    rng = (h - l).clip(lower=1e-12)

    pressure = (2 * c - h - l) / rng

    wick_l = (
        (np.minimum(o, c) - l) / rng > 0.35
    )

    wick_s = (
        (h - np.maximum(o, c)) / rng > 0.35
    )

    # RSI momentum
    delta = c.diff()
    gain = rma(delta.clip(lower=0), 14)
    loss = rma(-delta.clip(upper=0), 14)

    rsi = 100 - 100 / (1 + gain / loss)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)

    # Onaylanmis pivot uyumsuzluklari
    div_l = np.zeros(len(df), dtype=bool)
    div_s = np.zeros(len(df), dtype=bool)

    previous_low = None
    previous_high = None

    for i in range(6, len(df)):
        p = i - 3

        if l.iloc[p] == l.iloc[p-3:p+4].min():
            current = (l.iloc[p], rsi.iloc[p])

            if previous_low is not None:
                div_l[i] = (
                    current[0] < previous_low[0]
                    and current[1] > previous_low[1]
                )

            previous_low = current

        if h.iloc[p] == h.iloc[p-3:p+4].max():
            current = (h.iloc[p], rsi.iloc[p])

            if previous_high is not None:
                div_s[i] = (
                    current[0] > previous_high[0]
                    and current[1] < previous_high[1]
                )

            previous_high = current

    mom_l = (
        (rsi > rsi.shift(1))
        & (
            (rsi.shift(1) < 45)
            | (
                bars_since(
                    pd.Series(div_l, index=df.index)
                ) <= 5
            )
        )
    )

    mom_s = (
        (rsi < rsi.shift(1))
        & (
            (rsi.shift(1) > 55)
            | (
                bars_since(
                    pd.Series(div_s, index=df.index)
                ) <= 5
            )
        )
    )

    # Fair Value Gap
    fvg_l = np.zeros(len(df), dtype=bool)
    fvg_s = np.zeros(len(df), dtype=bool)

    gap_l = floor_l = None
    gap_s = ceil_s = None

    for i in range(2, len(df)):
        if gap_l is not None:
            fvg_l[i] = (
                l.iloc[i] <= gap_l
                and c.iloc[i] > gap_l
                and c.iloc[i] > floor_l
            )

        if gap_s is not None:
            fvg_s[i] = (
                h.iloc[i] >= gap_s
                and c.iloc[i] < gap_s
                and c.iloc[i] < ceil_s
            )

        if l.iloc[i] > h.iloc[i-2]:
            gap_l = l.iloc[i]
            floor_l = h.iloc[i-2]

        if h.iloc[i] < l.iloc[i-2]:
            gap_s = h.iloc[i]
            ceil_s = l.iloc[i-2]

        if floor_l is not None and c.iloc[i] < floor_l:
            gap_l = None

        if ceil_s is not None and c.iloc[i] > ceil_s:
            gap_s = None

    fvg_l = pd.Series(fvg_l, index=df.index)
    fvg_s = pd.Series(fvg_s, index=df.index)

    # Volatilite ve hacim
    width = c.rolling(20).std(ddof=0) * 4

    compressed = (
        width.shift(1)
        < width.rolling(50).mean().shift(1) * 0.8
    )

    vol_ok = v > v.rolling(20).mean() * 1.3

    def points(condition, weight):
        return condition.fillna(False).astype(int) * weight

    score_l = (
        points(recent_l, 20)
        + points(bos_l, 15)
        + points(mom_l, 15)
        + points(wick_l, 10)
        + points(fvg_l, 10)
        + points(up, 10)
        + points(pressure > 0.35, 10)
        + points(compressed & bos_l, 5)
        + points(vol_ok & (pressure > 0), 5)
    )

    score_s = (
        points(recent_s, 20)
        + points(bos_s, 15)
        + points(mom_s, 15)
        + points(wick_s, 10)
        + points(fvg_s, 10)
        + points(dn, 10)
        + points(pressure < -0.35, 10)
        + points(compressed & bos_s, 5)
        + points(vol_ok & (pressure < 0), 5)
    )

    risk_l = np.maximum(
        c - l.rolling(5).min() + atr * ATR_BUFFER,
        atr * 0.7
    )

    risk_s = np.maximum(
        h.rolling(5).max() - c + atr * ATR_BUFFER,
        atr * 0.7
    )

    trigger_l = (
        (
            (recent_l & (wick_l | bos_l))
            | (up & (fvg_l | bos_l))
        )
        & (pressure > 0)
    )

    trigger_s = (
        (
            (recent_s & (wick_s | bos_s))
            | (dn & (fvg_s | bos_s))
        )
        & (pressure < 0)
    )

    df["long"] = (
        trigger_l
        & (score_l >= MIN_SCORE)
        & (score_l > score_s + 5)
        & ~strong_dn
        & (risk_l <= atr * MAX_RISK_ATR)
        & (atr > 0)
    )

    df["short"] = (
        trigger_s
        & (score_s >= MIN_SCORE)
        & (score_s > score_l + 5)
        & ~strong_up
        & (risk_s <= atr * MAX_RISK_ATR)
        & (atr > 0)
    )

    df["score_l"] = score_l
    df["score_s"] = score_s
    df["risk_l"] = risk_l
    df["risk_s"] = risk_s

    return df


def price(value):
    return f"{value:.10g}"


def signal_message(symbol, trade):
    direction = trade["side"]

    title = (
        "🟢 LONG - AL SINYALI"
        if direction == 1
        else "🔴 SHORT - SAT SINYALI"
    )

    return (
        f"{title}\n\n"
        f"Coin: {symbol}\n"
        f"Borsa: MEXC Futures\n"
        f"Zaman dilimi: 15M\n"
        f"Sinyal gucu: {trade['score']}/100\n\n"
        f"📍 Entry: {price(trade['entry'])}\n"
        f"🛑 SL: {price(trade['sl'])}\n"
        f"🎯 TP1: {price(trade['tp1'])}\n"
        f"🎯 TP2: {price(trade['tp2'])}\n"
        f"🎯 TP3: {price(trade['tp3'])}\n\n"
        f"Risk/Odul: 1:{TP3_R}\n"
        f"LSES Crypto Bot"
    )


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    temp = STATE_FILE + ".tmp"

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

    os.replace(temp, STATE_FILE)


def scan_symbol(symbol, state):
    df = candles(symbol, "Min15", 900)
    htf = candles(symbol, "Min60", 3600)

    if len(df) < 100 or len(htf) < 60:
        return

    df = analyse(df, htf)

    previous = state.get(symbol)

    record = previous or {
        "last": 0,
        "last_entry": 0,
        "trade": None
    }

    latest = int(df.iloc[-1]["time"])

    for _, row in df.iloc[80:].iterrows():
        timestamp = int(row["time"])

        if timestamp <= record["last"]:
            continue

        # Ilk calistirmada eski sinyalleri
        # Telegram'a gonderme.
        notify = previous is not None or timestamp == latest

        trade = record["trade"]
        ended = False

        if trade is not None:
            side = trade["side"]

            stop = (
                row["low"] <= trade["sl"]
                if side == 1
                else row["high"] >= trade["sl"]
            )

            # Ayni mumda SL ve TP varsa SL oncelikli
            if stop:
                if notify:
                    telegram(
                        f"🛑 SL - {symbol}\n"
                        f"Stop: {price(trade['sl'])}"
                    )

                record["trade"] = None
                ended = True

            else:
                for target in ["tp1", "tp2", "tp3"]:
                    hit = (
                        row["high"] >= trade[target]
                        if side == 1
                        else row["low"] <= trade[target]
                    )

                    flag = target + "_hit"

                    if hit and not trade.get(flag):
                        if notify:
                            telegram(
                                f"🎯 {target.upper()} - {symbol}\n"
                                f"Hedef: {price(trade[target])}"
                            )

                        trade[flag] = True

                if trade.get("tp3_hit"):
                    record["trade"] = None
                    ended = True

        ready = (
            record["trade"] is None
            and not ended
            and timestamp - record["last_entry"]
                > COOLDOWN * 900
        )

        if ready and (row["long"] or row["short"]):
            side = 1 if row["long"] else -1

            entry = float(row["close"])

            risk = float(
                row["risk_l"]
                if side == 1
                else row["risk_s"]
            )

            if math.isfinite(risk) and risk > 0:
                score = int(
                    row["score_l"]
                    if side == 1
                    else row["score_s"]
                )

                trade = {
                    "side": side,
                    "score": score,
                    "entry": entry,
                    "sl": entry - side * risk,
                    "tp1": entry + side * risk,
                    "tp2": entry + side * risk * 1.5,
                    "tp3": entry + side * risk * TP3_R,
                    "tp1_hit": False,
                    "tp2_hit": False,
                    "tp3_hit": False
                }

                # Eski sinyalleri geriye donuk
                # modellemek, yeni islem onerisi degildir.
                if notify and timestamp == latest:
                    telegram(signal_message(symbol, trade))

                record["trade"] = trade
                record["last_entry"] = timestamp

        record["last"] = timestamp

    state[symbol] = record
    save_state(state)


def main():
    state = load_state()
    symbols = get_symbols()

    if not symbols:
        raise RuntimeError("No eligible MEXC symbols")

    # Hacim listesinden cikan acik islemleri de izle.
    active = [
        symbol for symbol, record in state.items()
        if record.get("trade") is not None
    ]

    symbols = list(dict.fromkeys(symbols + active))

    print(f"Scanning {len(symbols)} symbols")

    errors = 0

    for symbol in symbols:
        try:
            scan_symbol(symbol, state)
            print(f"{symbol}: OK")

        except Exception as exc:
            errors += 1
            print(f"{symbol}: {type(exc).__name__}")

        time.sleep(0.4)

    print(f"Scan completed. Errors: {errors}")

    if errors == len(symbols):
        raise RuntimeError("All symbol scans failed")


if __name__ == "__main__":
    main()
