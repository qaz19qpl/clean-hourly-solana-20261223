#!/usr/bin/env python3
"""Clean Hourly Solana paper bot: trend-gated mean reversion, long only.

Speaks agent-fun/bars-replay/v1 (newline JSON on stdin/stdout), Python
standard library only, fully deterministic (no clock, no randomness).

Idea, in one paragraph: hourly crypto bars over a 72h forward window are
mostly a common market factor plus noisy idiosyncratic wiggles, and round
trips cost roughly 30bps once fees, modelled slippage and pool impact are
counted, so the bot trades slowly and only on sizeable signals.  It
starts with a diversified starter book, then scores each symbol with
mean reversion in the lead (volatility-normalised distance below the
12h and 24h means, credited only once a dip stops falling) and trend as
a tilt.  A symbol must clear a positive score gate to be bought at all
-- cash beats the least-bad symbol -- while a held symbol is kept
through merely neutral scores (hysteresis), so the book does not churn.
Scores become target weights through a softmax tilted by inverse
volatility, capped per symbol, scaled by a regime exposure from the
median symbol's 6h/12h/24h returns.  Because the prize bar is
buy-and-hold measured from the window's first bar, a rising tape shifts
every score up and floors exposure, so the bot does not sell its book
into a steady uptrend calling it overextended.  Risk controls sit on
top: a per-position stop versus cost, a trailing exit that only arms
in profit, an equity drawdown guard, a crash brake, and an endgame
flatten around bar 70 of the published 72-bar final window (resuming
afterwards if a longer window keeps running, as the dev window does).
"""

import json
import math
import sys

# --- Tunable constants (chosen a priori, not fitted bar-by-bar) ----------
REBALANCE_EVERY = 3          # de-risk checks; buys only every 6 hours
DEADBAND = 0.040             # buy gaps below 4% of equity are noise
SELL_DEADBAND = 0.035        # exits also ignore small gaps (anti-churn)
MAX_STEP = 0.08              # max buy step per symbol per rebalance
MAX_SELL_STEP = 0.14         # de-risking may move faster than re-risking
MAX_WEIGHT = 0.22            # per-symbol cap (harness cap is 0.25)
BASE_EXPOSURE = 0.62         # neutral-tape gross exposure (gate binds first)
MIN_EXPOSURE = 0.20
MAX_EXPOSURE = 0.95
BUY_SLIPPAGE_BPS = 110
SELL_SLIPPAGE_BPS = 170      # exits matter more than entry price
ENDGAME_START = 68           # published final window is 72 hourly bars
ENTRY_GATE = 0.12            # minimum score to buy (cash beats least-bad)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def median(xs):
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    return ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.price_scale = {s["symbol"]: s["price_scale"] for s in hello["symbols"]}
        self.qty_scale = {s["symbol"]: s["qty_scale"] for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}          # symbol -> last bar dict
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}       # symbol -> (qty:int, cost:int)
        self.peak_equity = self.equity
        self.entry_peak = {}      # symbol -> highest close since held
        self.cooldown_until = -1
        self.order_no = 0

    # -- account helpers ---------------------------------------------------
    def price(self, symbol):
        bar = self.latest.get(symbol)
        if bar is None:
            return None
        return int(bar["c"]) / (10 ** self.price_scale[symbol])

    def value(self, symbol):
        """Current position value in quote units (float)."""
        held = self.positions.get(symbol)
        p = self.price(symbol)
        if not held or p is None:
            return 0.0
        qty_units = held[0] / (10 ** self.qty_scale[symbol])
        return qty_units * p * (10 ** self.quote_scale)

    def weight(self, symbol):
        return self.value(symbol) / self.equity if self.equity > 0 else 0.0

    # -- feature extraction -------------------------------------------------
    def features(self, symbol):
        closes = self.closes[symbol]
        n = len(closes)
        if n < 3:
            return None
        rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, n)]
        vol = clamp(stdev(rets[-24:]), 0.0025, 0.025)
        price = closes[-1]

        def logret(hours):
            if n <= hours:
                hours = n - 1
            return math.log(price / closes[-1 - hours]), hours

        r3, _ = logret(3)
        r6, h6 = logret(6)
        r12, h12 = logret(12)
        r24, h24 = logret(24)
        sma12 = mean(closes[-12:])
        sma24 = mean(closes[-24:])
        deviation = price / sma12 - 1.0
        z = deviation / (vol * 3.0)
        # The 24h mean adapts more slowly, so after a crash it still
        # remembers where price "should" revert to; the 12h mean alone
        # chases price down and hides the discount.
        z24 = (price / sma24 - 1.0) / (vol * 4.0)
        trend12 = r12 / (vol * math.sqrt(h12))
        trend24 = r24 / (vol * math.sqrt(h24))
        # RSI(14) on closes, Wilder-free simple version.
        gains = [max(r, 0.0) for r in rets[-14:]]
        losses = [max(-r, 0.0) for r in rets[-14:]]
        avg_loss = mean(losses)
        rsi = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + mean(gains) / avg_loss)
        return {
            "vol": vol, "r3": r3, "r6": r6, "r12": r12, "r24": r24,
            "z": z, "z24": z24, "trend12": trend12, "trend24": trend24, "rsi": rsi,
            "bars": n,
        }

    def score(self, f):
        """Positive = want to own more of it."""
        # Mean reversion leads, trend only tilts: at hourly horizons a
        # 12h run is more often exhaustion than the start of the next leg,
        # so chasing strength systematically buys local tops.
        s = 0.35 * math.tanh(f["trend12"] / 1.6)
        s += 0.20 * math.tanh(f["trend24"] / 2.0)
        mr = -0.60 * math.tanh(f["z"] / 1.10)         # mean reversion, 12h
        mr -= 0.65 * math.tanh(f["z24"] / 1.10)       # mean reversion, 24h
        if mr > 0 and f["r3"] < -0.002:
            mr *= 0.25    # a dip still falling is not yet a buying signal
        s += mr
        if f["rsi"] < 32 and f["r3"] > -0.002:
            s += 0.18 * (32 - f["rsi"]) / 32.0         # washed out, steadying
        elif f["rsi"] > 72:
            s -= 0.18 * (f["rsi"] - 72) / 28.0         # overheated
        if f["z"] < -1.0 and f["r3"] > 0:
            s += 0.18                                  # dip is stabilising
        if f["r6"] < -0.045:
            s -= 0.35                                  # still falling fast
        return s

    def regime_exposure(self, feats, seq):
        if not feats:
            return 0.0
        if seq < 8:
            return 0.65     # starter book while history is too short to judge
        med12 = median([f["r12"] for f in feats.values()])
        med24 = median([f["r24"] for f in feats.values()])
        med6 = median([f["r6"] for f in feats.values()])
        exposure = BASE_EXPOSURE
        exposure += 0.28 * math.tanh(med12 / 0.020)
        exposure += 0.22 * math.tanh(med24 / 0.035)
        exposure += 0.15 * math.tanh(med6 / 0.020)
        exposure = clamp(exposure, MIN_EXPOSURE, MAX_EXPOSURE)
        if med6 < -0.050:
            exposure *= 0.25                           # crash brake, hard
        elif med6 < -0.030:
            exposure *= 0.45                           # crash brake
        return exposure

    def target_weights(self, seq):
        feats = {}
        for symbol in self.symbols:
            f = self.features(symbol)
            if f is not None:
                feats[symbol] = f
        if not feats:
            return {}
        exposure = self.regime_exposure(feats, seq)

        # Hurdle awareness: buy-and-hold is the bar for a prize, and it
        # is measured from the window's first bar.  If the median symbol
        # is already up materially since then, sitting in cash waiting
        # for a mean-reversion discount loses by construction, so the
        # entry gate lowers and an exposure floor rises with the tape.
        cum = [self.closes[s][-1] / self.closes[s][0] - 1.0
               for s in feats if len(self.closes[s]) > 1]
        cum_med = median(cum)
        med6 = median([f["r6"] for f in feats.values()])
        med24 = median([f["r24"] for f in feats.values()])
        gate = ENTRY_GATE
        # Shift every score up in a rising tape: mean reversion alone
        # calls a steady uptrend "overextended" for 72 straight hours
        # and would sell the starter book into it.  The cumulative term
        # tracks the buy-and-hold hurdle; the 24h term lets a V-shaped
        # recovery re-risk before the cumulative number turns positive.
        shift = 1.10 * clamp(cum_med / 0.05, 0.0, 1.0) \
            + 0.35 * clamp(med24 / 0.04, 0.0, 1.0)
        if cum_med > 0.02 and med6 > -0.030 and seq >= 8:
            exposure = max(exposure, clamp(0.40 + 5.0 * cum_med, 0.0, 0.95))

        # Equity drawdown guard.
        if self.peak_equity > 0:
            dd = 1.0 - self.equity / self.peak_equity
            if dd > 0.10:
                exposure *= 0.30
            elif dd > 0.06:
                exposure *= 0.55
            elif dd > 0.035:
                exposure *= 0.80
        if seq <= self.cooldown_until:
            exposure = min(exposure, 0.10)

        # Endgame: flatten into the close of the 72-bar final window,
        # then resume if bars keep coming (longer dev-style windows).
        if ENDGAME_START <= seq <= 71:
            exposure *= {68: 0.55, 69: 0.35, 70: 0.0, 71: 0.0}[seq]

        raw = {}
        self.last_scores = {}
        for symbol, f in feats.items():
            s = self.score(f) + shift
            self.last_scores[symbol] = s
            if seq >= 8 and s < gate:
                continue        # hold cash rather than the least-bad symbol
            inv_vol = clamp(math.sqrt(0.0065 / f["vol"]), 0.55, 1.45)
            raw[symbol] = math.exp(1.15 * s) * inv_vol
        if not raw:
            return {}
        total = sum(raw.values())
        weights = {s: exposure * raw[s] / total for s in raw}
        # Cap per symbol, redistribute the excess a few rounds.
        for _ in range(4):
            excess = sum(max(0.0, w - MAX_WEIGHT) for w in weights.values())
            if excess <= 1e-9:
                break
            weights = {s: min(w, MAX_WEIGHT) for s, w in weights.items()}
            room = {s: MAX_WEIGHT - w for s, w in weights.items() if w < MAX_WEIGHT}
            room_total = sum(room.values())
            if room_total <= 0:
                break
            for s in room:
                weights[s] += excess * room[s] / room_total
        return weights

    # -- order construction --------------------------------------------------
    def next_id(self):
        self.order_no += 1
        return "o%d" % self.order_no

    def sell_order(self, symbol, fraction):
        held = self.positions.get(symbol)
        if not held or held[0] <= 0:
            return None
        qty = int(held[0] * clamp(fraction, 0.0, 1.0))
        if qty <= 0:
            return None
        return {
            "side": "sell", "client_id": self.next_id(), "symbol": symbol,
            "qty": str(qty), "max_slippage_bps": SELL_SLIPPAGE_BPS,
        }

    def buy_order(self, symbol, notional):
        notional = int(notional)
        if notional < 2_000_000:      # $2 floor, safely above $1 minimum
            return None
        return {
            "side": "buy", "client_id": self.next_id(), "symbol": symbol,
            "notional_quote_units": str(notional),
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        }

    def risk_exits(self, seq):
        """Stops that fire on any bar, not just rebalance bars."""
        orders = []
        sold = set()
        for symbol in list(self.positions):
            held = self.positions[symbol]
            value = self.value(symbol)
            if value <= 0 or held[1] <= 0:
                continue
            f = self.features(symbol)
            vol = f["vol"] if f else 0.008
            pnl_frac = value / held[1] - 1.0
            stop = -max(0.055, 6.0 * vol)
            peak = self.entry_peak.get(symbol)
            price = self.price(symbol)
            trail = -max(0.050, 5.5 * vol)
            if pnl_frac <= stop:
                order = self.sell_order(symbol, 1.0)
            elif peak and price and price / peak - 1.0 <= trail and pnl_frac > 0.02:
                order = self.sell_order(symbol, 1.0)
            else:
                order = None
            if order:
                orders.append(order)
                sold.add(symbol)
        return orders, sold

    def decide(self, seq):
        if seq < self.warmup:
            return []
        orders, sold = self.risk_exits(seq)
        # Hard drawdown trip: flatten and cool off.
        if self.peak_equity > 0 and self.equity < 0.85 * self.peak_equity \
                and seq > self.cooldown_until:
            self.cooldown_until = seq + 12
            for symbol in list(self.positions):
                if symbol not in sold:
                    order = self.sell_order(symbol, 1.0)
                    if order:
                        orders.append(order)
            return orders[:16]

        due = (seq % REBALANCE_EVERY == 0) or seq in (1, 2) \
            or ENDGAME_START <= seq <= 71
        if not due:
            return orders[:16]
        buys_due = ((seq % 4 == 0) or seq <= 2) \
            and not (ENDGAME_START - 4 <= seq <= 71)

        targets = self.target_weights(seq)
        cash_left = self.cash * 0.985
        # Sells first (they do not fund same-reply buys, but trimming
        # first keeps the book honest), then buys by largest gap.
        gaps = []
        for symbol in self.symbols:
            if symbol in sold:
                continue
            target = targets.get(symbol, 0.0)
            current = self.weight(symbol)
            # Stronger signals may build a position in fewer, larger
            # steps (fewer round trips through the fee/impact toll).
            strength = getattr(self, "last_scores", {}).get(symbol, 0.0)
            buy_step = MAX_STEP * clamp(1.0 + strength, 0.7, 1.9)
            gap = clamp(target - current, -MAX_SELL_STEP, buy_step)
            if seq >= ENDGAME_START and seq <= 71:
                gap = target - current          # endgame: move fully
            gaps.append((symbol, gap, current))
        for symbol, gap, current in gaps:
            # Hysteresis: a held symbol whose score is merely neutral is
            # kept, not churned; only a clearly negative score (stretched
            # above its mean, trend broken) forces a trim.
            if not (ENDGAME_START <= seq <= 71) \
                    and getattr(self, "last_scores", {}).get(symbol, 0.0) > -0.35:
                continue
            if gap < -SELL_DEADBAND and current > 0:
                order = self.sell_order(symbol, min(1.0, -gap / current))
                if order:
                    orders.append(order)
        for symbol, gap, current in sorted(gaps, key=lambda g: -g[1]):
            if buys_due and gap > DEADBAND:
                room = MAX_WEIGHT * self.equity - self.value(symbol)
                notional = min(gap * self.equity, room, cash_left)
                order = self.buy_order(symbol, notional)
                if order:
                    orders.append(order)
                    cash_left -= notional
        return orders[:16]

    # -- protocol -------------------------------------------------------------
    def on_batch(self, batch):
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            self.latest[symbol] = bar
            price = int(bar["c"]) / (10 ** self.price_scale[symbol])
            if price > 0:
                self.closes[symbol].append(price)
                if symbol in self.positions:
                    prev = self.entry_peak.get(symbol, price)
                    self.entry_peak[symbol] = max(prev, price)
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak_equity = max(self.peak_equity, self.equity)
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"] if int(p["qty"]) > 0
        }
        for symbol in list(self.entry_peak):
            if symbol not in self.positions:
                del self.entry_peak[symbol]
        for symbol in self.positions:
            if symbol not in self.entry_peak and self.price(symbol):
                self.entry_peak[symbol] = self.price(symbol)
        return self.decide(int(batch["seq"]))


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
