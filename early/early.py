"""+Early: bets opening lines that our model expects to move before the close (from Dec 28 2026).

It doesn't predict the game. It predicts the CLOSING LINE from what's known when a line opens, and bets when that
makes the opening price worth MIN_CLV or more after the vig. NCAAB spreads and totals (NHL totals removed Dec 30).

Inputs (all as of the morning before the game, exactly as backtested): team strength read off this season's earlier closing
and opening lines, KenPom-style and points ratings, Elo, luck, schedule strength, how each team's lines have been
moving, covering and going over lately, rest, slate size, and the gap between the opening
moneyline and the opening spread. A ridge regression and a gradient-boosted tree model are averaged, refit daily.

Cukey (read only) records the lines every 15 minutes; this checks it for a new reading about once a minute.
Lock rules: 8 AM-midnight ET, only while the line is still at its opening number with a price no more than 2% worse,
and only this long after it went up: NCAAB totals 20 min (their edge is gone by 30), NCAAB spreads 4h.
No bets until both teams have played MIN_GAMES games this season. One side per game and market. Bet size: half Kelly on the expected edge, times how far that market's predicted edge
can be trusted (see units_of); 1u = 0.5% of bankroll. Results start Dec 8 (Bet Slip's first day): games up to launch are a replay of these
rules at Cukey's recorded lines (replay=True, see backfill), live bets after that.

Shown on the page's +Early tab. Separate from Bet Slip's own model, which runs inside Cukey and is unchanged.

  python early/early.py --loop MINUTES   |   python early/early.py (one scan)"""
import collections
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.environ.get("CUKEY_DIR") or os.path.join(os.path.dirname(ROOT), "cukey")
sys.dont_write_bytecode = True
sys.path.insert(0, CK)
from vault import config as VC, fair as FM, ratings as RT, slip_ratings as SR      # noqa: E402  (Cukey's own code, read only)
from vault.model import _q_over, clv_of, clv_ev, cur_of, norm, pois_lam, side_q      # noqa: E402
from vault.util import ET, am_dec, am_prob, load, ncdf, nppf, parse_t, save      # noqa: E402

DIR = os.path.join(ROOT, "early", "data")
P_BETS, P_CLV = os.path.join(DIR, "bets.json"), os.path.join(DIR, "clv_series.json")
P_BOTH, P_POSTS = os.path.join(DIR, "both_clv.json"), os.path.join(DIR, "posts.json")
P_VIP = os.path.join(DIR, "both_posts.json")          # write-ups for the plays both models lock (+CLV): Cukey_'s VIP page
P_SCANS, RAN = os.path.join(DIR, "scans.json"), set()          # the games the model has been run on; RAN = in this pass
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "captions.json")) as _f:
    CAPTIONS = json.load(_f)
CAP_V = 2                 # raise it when captions.json is rebuilt: every stored post is then written again
CAP_START = {"over": 531, "under": 281, "favorite": 83, "underdog": 22, "longshot": 25, "pick": 0}      # captions already used in Cukey_'s archive
OUT = os.path.join(ROOT, "docs", "early.json")
MARKETS = {"ncaab": ("spread", "total")}
MIN_CLV = 0.01
MIN_SHOW = 3          # +Early's list, and the plays both models lock (+CLV / Cukey_'s VIP), are plays +Early has at this many units and up (Mike, Dec 29-30; past ones too)
MAX_AGE = {("ncaab", "total"): 20, ("nhl", "total"): 120, ("ncaab", "spread"): 240}     # minutes after the line went up
PRICE_TOL = 0.02
MIN_GAMES = 4         # no bets until both teams have finished this many games this season (Dec 30). Tested on 2024-25 to 2026-27: earlier plays made 1.6% ROI
                      # at +2.2% CLV, later ones 12.4% at +4.9%, and the worst drawdown fell from 133u to 50u
QUIET_BEFORE = 8
HCA = {"ncaab": 3.0, "nhl": 0.2}
MIN_PRIOR = {"ncaab": 300, "nhl": 40}
HALF_LIFE = 45.0
REPLAY_V = 2          # 2: reversed openers removed, no neutral-court spreads (Dec 28)
REPLAY_FROM = "2026-12-08"          # results start here: the first day Bet Slip had bets
# The walk-forward test this went live on (2025-26 and 2026-27 to Dec 28, never trained on).
# Shown on the Compare view next to the real record.
# Plays of MIN_SHOW units and up only, both teams at MIN_GAMES or more, at a flat 1u.
TEST = [dict(key=["ncaab", "spread"], n=144, clv=0.0448, roi=0.0332),
        dict(key=["ncaab", "total"], n=846, clv=0.0571, roi=0.1612)]

# +Both: the two models' walk-forward tests, only where they took the same side (2025-26 and this season to Dec 7)
TEST_BOTH = {"ncaab|spread": dict(n=46, clv=0.0609, roi=0.2027), "ncaab|total": dict(n=305, clv=0.0725, roi=0.2323)}      # to Dec 28, +Early at MIN_SHOW units and up


# ---- bet size ----
# Half Kelly: stake = 0.5 x trust x edge x decimal odds / (decimal odds - 1), in units of 0.5% of bankroll, to the nearest
# whole unit, 1u to 10u (the original 0.5u-5u scale of 1% units, doubled so the smallest bet is 1u: same stakes). trust = the share of the predicted edge a market really delivers as closing line value. It starts at
# what 2024-25 showed (spreads all of it, totals 60%; NHL had too few bets, so half) and moves with live closing CLV, the
# starting value counting as much as TRUST_N live bets. Tested on 2025-26 and 2026-27 it beat flat units on ROI (10.5% /
# 9.8% vs 8.7% / 7.5%); full Kelly added little growth for much deeper drawdowns.
TRUST0 = {("ncaab", "spread"): 1.0, ("ncaab", "total"): 0.6}
TRUST_N, KELLY, UNIT_PCT, U_MIN, U_MAX = 150, 0.5, 0.005, 1.0, 10.0
SIZING = 2         # bump when the size rule changes: bets sized under an older version are resized once


def trust(sp, mk, bets=None):
    L = [b for b in (bets or {}).values() if (b["sport"], b["mkt"]) == (sp, mk) and not b.get("replay") and b.get("close_final") and b.get("clv") is not None]
    pred = sum(b["edge"] for b in L)
    if not pred:
        return TRUST0[(sp, mk)]
    live = sum(b["clv"] for b in L) / pred
    return round(min(1.0, max(0.25, (TRUST0[(sp, mk)] * TRUST_N + live * len(L)) / (TRUST_N + len(L)))), 3)


def units_of(edge, price, tr):
    d = am_dec(price)
    return min(U_MAX, max(U_MIN, float(round(KELLY * tr * edge * d / (d - 1) / UNIT_PCT))))


def season(d):
    return int(d[:4]) + (int(d[5:7]) >= 8)


def count_games(G):
    """g["_n"] = games this season the less experienced of the two teams had finished when g was played."""
    n = collections.defaultdict(int)
    for g in sorted(G, key=lambda g: g["start"]):
        s = season(g["start"])
        h, a = (s, str(g["home"]["id"])), (s, str(g["away"]["id"]))
        g["_n"] = min(n[h], n[a])
        if (g.get("result") or {}).get("hs") is not None:
            n[h] += 1
            n[a] += 1


def games(sp):
    out, base = [], os.path.join(CK, "data", "games", sp)
    for f in sorted(os.listdir(base)):
        if f.endswith(".json"):
            with open(os.path.join(base, f)) as fh:
                d = json.load(fh)
            out += list(d.values() if isinstance(d, dict) else d)
    count_games(out)
    return sorted(out, key=lambda g: g["start"])


def sdof(sp, mk):
    return VC.SPORTS[sp]["sd" if mk == "spread" else "sd_tot"]


def quote(g, k, mk):
    x = (g.get(k) or {}).get(mk)
    return norm(mk, x) if x else None


def implied(sp, mk, cur):
    """Line and juice as one number: home margin, total (NHL: expected goals), or home win chance."""
    if not cur or cur[1] is None or cur[2] is None:
        return None
    q = side_q(mk, cur, "over" if mk == "total" else "home")
    if q is None or not 0.02 < q < 0.98:
        return None
    if mk == "ml":
        return q
    if cur[0] is None:
        return None
    if mk == "total" and sp == "nhl":
        return pois_lam(cur[0], q)
    return (-cur[0] if mk == "spread" else cur[0]) + sdof(sp, mk) * nppf(q)


def reversed_open(g):
    """True when a game's opening spread was listed for the wrong team. ESPN sometimes has the two teams swapped (nearly
    always on neutral courts) until it corrects itself, often on game day: USU +8.5 all day, then -9.5 (Dec 21 2026). The
    close is the corrected one. Real moves don't look like this: the same size line, on the other team."""
    o, c = quote(g, "espn_open", "spread"), quote(g, "close", "spread")
    if o and c and None not in (o[0], c[0]) and o[0] * c[0] >= 0:
        return False                                             # closed on the side it opened: the opener was right
    S = [x for x in g.get("snaps") or [] if x[1] is not None]
    for a, b in zip(S, S[1:]):                                   # the moment it flipped: same number, other team
        if a[1] * b[1] < 0 and abs(a[1] + b[1]) <= 1:
            swapped = a[2] == b[3] and a[3] == b[2] and a[2] != a[3]             # small lines: only if the prices swapped as well
            if abs(a[1]) >= (2.5 if g.get("neutral") else 4) or (g.get("neutral") and swapped):
                return True
    if not o or not c or o[0] is None or c[0] is None or o[0] * c[0] >= 0:
        return False
    gap, off = abs(o[0] - c[0]), abs(o[0] + c[0])
    return off <= gap / 2.5 and gap >= (3 if g.get("neutral") else 7)


def trusted_side(g, f):
    """Can we be sure which team a new spread belongs to? Never on a neutral court (that's where ESPN swaps the teams, and
    those lines tested at +20% fake CLV). Elsewhere, not when our ratings have the other team favored by a wide margin."""
    if g.get("neutral"):
        return False
    v = [f[k] + f["om"] for k in ("g_mkc", "g_kp") if f.get(k) is not None]
    m = sum(v) / len(v) if v else None
    return m is None or not (m * f["om"] < 0 and abs(m - f["om"]) >= 6)


# ---------------- inputs ----------------
def _solve(prev, d, hca, key):
    """Team strengths (margin and total) solved from earlier games' lines; recent games count more."""
    T = sorted({g[s]["id"] for g in prev for s in ("home", "away")})
    ix, n = {t: i for i, t in enumerate(T)}, len(T)
    h = np.array([ix[g["home"]["id"]] for g in prev])
    a = np.array([ix[g["away"]["id"]] for g in prev])
    w = np.array([0.5 ** ((d - g["_d"]) / HALF_LIFE) for g in prev])
    ym = np.array([g[key][0] - (0 if g.get("neutral") else hca) for g in prev])
    yt = np.array([g[key][1] for g in prev])
    A, B = np.eye(n) * 2.0, np.eye(n) * 2.0
    for M, s in ((A, -1), (B, 1)):
        np.add.at(M, (h, h), w); np.add.at(M, (a, a), w); np.add.at(M, (h, a), s * w); np.add.at(M, (a, h), s * w)
    b, c, lg = np.zeros(n), np.zeros(n), np.average(yt, weights=w)
    np.add.at(b, h, w * ym); np.add.at(b, a, -w * ym)
    np.add.at(c, h, w * (yt - lg)); np.add.at(c, a, w * (yt - lg))
    return ix, np.linalg.solve(A, b), np.linalg.solve(B, c), lg


def features(sp, G, now=None):
    """One row per game with an opening line. Every rating and trend is frozen the morning of the day before."""
    G = [dict(g) for g in G]
    clones = []
    for g in G:                         # an unplayed copy at 5 AM the day before picks up the ratings as they stood then
        k = {x: g[x] for x in ("sport", "home", "away", "neutral")}
        k.update(id=g["id"] + "_L", start=(date.fromisoformat(g["start"][:10]) - timedelta(days=1)).isoformat() + "T05:00-05:00")
        clones.append(k)
    # known_before: a team's game today counts toward tomorrow's rest even though it hasn't finished
    now_r, lag_r = RT.build(G, sp, known_before=now or datetime.now(ET)), RT.build(G + clones, sp)
    rt = {g["id"]: dict(lag_r[g["id"] + "_L"], **{k: now_r[g["id"]].get(k) for k in ("rest", "b2b_h", "b2b_a")}) for g in G}
    sr = {}
    if sp == "ncaab":
        s1 = SR.build(G + clones)[0]
        sr = {g["id"]: s1[g["id"] + "_L"] for g in G}
    hca = HCA[sp]
    by = collections.defaultdict(list)
    for g in G:
        g["_d"] = date.fromisoformat(g["start"][:10]).toordinal()
        for k, src in (("_c", "close"), ("_o", "espn_open")):
            g[k] = [implied(sp, m, quote(g, src, m)) for m in ("spread", "total", "ml")]
            if sp == "nhl":             # the puck line is always 1.5, so the moneyline is the margin
                g[k][0] = None if g[k][2] is None else VC.SPORTS["nhl"]["sd"] * nppf(g[k][2])
        g["_rev"] = sp != "nhl" and reversed_open(g)
        by[g["_d"]].append(g)
    hist, prev, pend, moves, sea, rows = collections.defaultdict(list), [], [], [], None, []
    neg = lambda x: None if x is None else -x
    for d in sorted(by):
        s = season(by[d][0]["start"])
        if s != sea:
            sea, prev, pend = s, [], []
            hist.clear()
        for g in [x for x in pend if x["_d"] < d - 1]:
            res = g.get("result") or {}
            if res.get("hs") is None:
                continue
            o, c = g["_o"], g["_c"]
            mv = c[0] - o[0] if None not in (c[0], o[0]) and not g["_rev"] else None      # a reversed opener isn't a line move
            tm = c[1] - o[1] if None not in (c[1], o[1]) else None
            cv = res["hs"] - res["as"] - c[0] if c[0] is not None else None
            ou = res["hs"] + res["as"] - c[1] if c[1] is not None else None
            hist[g["home"]["id"]].append(dict(mv=mv, tmv=tm, cov=cv, ou=ou))
            hist[g["away"]["id"]].append(dict(mv=neg(mv), tmv=tm, cov=neg(cv), ou=ou))
            if mv is not None and tm is not None:
                moves.append((mv, tm))
            if None not in (c[0], c[1], o[0], o[1]):
                prev.append(dict(g, _o=[c[0], o[1], c[2]]) if g["_rev"] else g)
        pend = [x for x in pend if x["_d"] >= d - 1]
        K = (_solve(prev, d, hca, "_c"), _solve(prev, d, hca, "_o")) if len(prev) >= MIN_PRIOR[sp] else None
        for g in by[d]:
            if None in g["_o"][:2]:
                continue
            r, q = rt.get(g["id"]) or {}, sr.get(g["id"]) or {}
            h, a = g["home"]["id"], g["away"]["id"]
            H, A = hist[h], hist[a]
            om, ot, oq = g["_o"]
            hc = 0 if g.get("neutral") else hca
            tv = g.get("tv") or ""
            f = dict(neutral=float(bool(g.get("neutral"))), om=om, ot=ot, oq=oq, absm=abs(om), hour=int(g["start"][11:13]), dow=(d - 1) % 7,
                     month=(int(g["start"][5:7]) - 8) % 12, slate=len(by[d]), tv=float(bool(tv) and "ESPN+" not in tv), n=min(len(H), len(A)),
                     g_pts=None if r.get("line") is None else -r["line"] - om, g_eff=None if r.get("eff_line") is None else -r["eff_line"] - om,
                     g_elo=-r.get("elo_line", 0) - om, t_pts=None if r.get("total") is None else r["total"] - ot,
                     t_eff=None if r.get("eff_total") is None else r["eff_total"] - ot, eff=r.get("eff"), eff_sum=r.get("eff_sum"), tempo=r.get("tempo"),
                     form=r.get("form"), rest=r.get("rest"), b2bh=r.get("b2b_h"), b2ba=r.get("b2b_a"), rgames=r.get("games", 0))
            if sp == "ncaab":
                f.update(g_kp=q["kp_margin"] + (0 if g.get("neutral") else q["hca"]) - om, t_kp=q["kp_total"] - ot, thca=q["hca"], luck=q["luck"],
                         sos=q["sos"], tform=q["form"], d1=float(q["d1"]))
            for i, nm in enumerate("co"):
                f["g_mk" + nm] = f["t_mk" + nm] = None
                if K:
                    ix, R, S, lg = K[i]
                    x, y = ix.get(h), ix.get(a)
                    if x is not None and y is not None:
                        f["g_mk" + nm], f["t_mk" + nm] = R[x] - R[y] + hc - om, lg + S[x] + S[y] - ot
            f["mlgap"] = None if oq is None else sdof(sp, "spread") * nppf(oq) - om if sp != "nhl" else 0.0
            for nm, X in (("h", H), ("a", A)):
                L = X[-5:]
                for k in ("mv", "tmv", "cov", "ou"):
                    v = [x[k] for x in L if x[k] is not None]
                    f[f"{k}_{nm}"] = float(np.mean(v)) if v else None
                f[f"last_{nm}"], f[f"lmv_{nm}"] = (X[-1]["cov"], X[-1]["mv"]) if X else (None, None)
            for k in ("mv", "tmv", "cov", "ou", "last", "lmv"):
                x, y = f[k + "_h"], f[k + "_a"]
                f[k + "_d"] = None if x is None or y is None else x - y
                f[k + "_s"] = None if x is None or y is None else x + y
            L = moves[-150:]
            f["mkt_tmv"] = np.mean([x[1] for x in L]) if len(L) > 50 else 0.0
            f["mkt_mv"] = np.mean([x[0] for x in L]) if len(L) > 50 else 0.0
            y = {mk: g["_c"][i] - g["_o"][i] for i, mk in enumerate(("spread", "total")) if g["_c"][i] is not None and not (mk == "spread" and g["_rev"])}
            rows.append(dict(id=g["id"], d=g["start"][:10], f=f, y=y, done=(g.get("result") or {}).get("hs") is not None,
                             goals=sum(g["result"][k] for k in ("hs", "as")) if (g.get("result") or {}).get("hs") is not None else None))
        pend += by[d]
    return rows


# ---------------- model ----------------
def _scale(sp, mk):
    return 0.15 if sp == "nhl" else 1.0


def _X(rows, cols):
    return np.array([[np.nan if r["f"].get(c) is None else float(r["f"][c]) for c in cols] for r in rows])


def fit(rows, sp, mk, asof):
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    tr = [r for r in rows if r["done"] and mk in r["y"] and r["d"] < asof]
    cols, s = list(tr[0]["f"]), _scale(sp, mk)
    X, y = _X(tr, cols), np.clip([r["y"][mk] / s for r in tr], -6, 6)
    age = np.array([(date.fromisoformat(asof) - date.fromisoformat(r["d"])).days for r in tr])
    w = 0.5 ** (age / 500)
    X = np.where(np.isnan(X).all(0), 0.0, X)          # inputs this sport doesn't have
    mu = np.nan_to_num(np.nanmean(X, 0))
    sd = np.nanstd(X, 0, ddof=1)
    sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
    Z = lambda M: np.nan_to_num(np.clip((M - mu) / sd, -5, 5))
    rd = Ridge(alpha=300).fit(Z(X), y, sample_weight=w)
    big = len(tr) > 4000
    gb = lgb.LGBMRegressor(n_estimators=250 if big else 120, learning_rate=0.03, num_leaves=15 if big else 7, min_child_samples=80 if big else 40,
                           subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=20, objective="huber", alpha=2.0, verbose=-1, n_jobs=2,
                           random_state=1).fit(X, y, sample_weight=w)
    return lambda R: (rd.predict(Z(_X(R, cols))) + gb.predict(_X(R, cols))) / 2 * s


def fair_gap(rows, asof):
    """NHL totals: the fair total from Cukey's NHL totals model (+All's), minus the opener. Goals and shots ratings and
    back-to-backs, weighted by what actual scores have been; refit daily on earlier games. Row -> gap, 0 if too early."""
    x = lambda f: [1.0, f["eff_sum"] or 0.0, (f["t_pts"] or 0.0) + f["ot"], (f["b2bh"] or 0.0) + (f["b2ba"] or 0.0)]
    tr = [r for r in rows if r["goals"] is not None and r["d"] < asof and r["f"]["rgames"] >= 3]
    if len(tr) < FM.MIN_GAMES:
        return lambda r: 0.0
    w = FM._fit([x(r["f"]) for r in tr], [r["goals"] for r in tr], FM.RIDGE)
    return lambda r: float(np.dot(w, x(r["f"])) - r["f"]["ot"]) if r["f"]["rgames"] else 0.0


def edges(sp, mk, cur, target):
    """[(expected CLV after vig, side, price)] at a line, if it closes at `target`."""
    out, now = [], implied(sp, mk, cur)
    if now is None:
        return out
    for i, sd in enumerate(("home", "away") if mk == "spread" else ("over", "under")):
        be = am_prob(cur[1 + i])
        if be is None:
            continue
        if sp == "nhl":
            qo = _q_over(max(0.5, target), cur[0])
            q = qo if i == 0 else 1 - qo
        else:
            q = ncdf(nppf(side_q(mk, cur, sd)) + (1 if i == 0 else -1) * (target - now) / sdof(sp, mk))
        out.append((q - be, sd, cur[1 + i]))
    return out


# ---------------- live ----------------
FITS = {}         # {(sport, market): (day fit, predict)}: refit once a day


def _american(q):
    return round(-100 * q / (1 - q)) if q >= 0.5 else round(100 * (1 - q) / q)


def _due(g, sp, mk, now, have):
    """This game's current line if it's a fresh opener we may still bet, else None."""
    if f"early|{sp}|{g['id']}|{mk}" in have or g.get("state") != "pre" or parse_t(g["start"]) <= now + timedelta(minutes=5):
        return None
    S = [x for x in g.get("snaps") or [] if cur_of(x, mk)]
    o = quote(g, "espn_open", mk)
    if not S or not o or o[0] is None or not g.get("first_seen") or g["first_seen"] >= S[0][0]:
        return None                       # not up yet, or it was already up when Cukey first saw the game
    if (now - parse_t(S[0][0])).total_seconds() / 60 > MAX_AGE[(sp, mk)]:
        return None
    cur = cur_of(S[-1], mk)
    return (cur, o) if cur[0] == o[0] and None not in (cur[1], cur[2], o[1], o[2]) else None


def decide(sp, mk, g, cur, o, move, now, replay=False, tr=None, f=None, gap=None):
    """The bet at this line (cur), given its opener (o) and the predicted move to the close; None if it isn't worth it."""
    if g.get("_n", 0) < MIN_GAMES or mk == "spread" and not trusted_side(g, f or {}):
        return None
    E = edges(sp, mk, cur, implied(sp, mk, o) + move) if implied(sp, mk, o) is not None else []
    if not E:
        return None
    e, side, price = max(E)
    i = 1 if side in ("home", "over") else 2
    if e < MIN_CLV or am_prob(cur[i]) - am_prob(o[i]) > PRICE_TOL:
        return None
    if sp == "nhl" and (gap or 0.0) * (1 if side == "over" else -1) <= 0:
        return None                       # NHL totals: +All's fair total has to be on the same side of the line
    tr = TRUST0[(sp, mk)] if tr is None else tr
    h, a, target = g["home"], g["away"], implied(sp, mk, o) + move
    return dict(key=f"early|{sp}|{g['id']}|{mk}", sport=sp, gid=g["id"], mkt=mk, date=g["start"][:10], start=g["start"], side=side, line=cur[0], price=price,
                cur=list(cur), edge=round(e, 4), min_clv=0.0, fair=round(-target if mk == "spread" else target, 2), units=units_of(e, price, tr), trust=tr, sizing=SIZING, away=a.get("abbr"), home=h.get("abbr"),
                away_logo=a.get("logo"), home_logo=h.get("logo"), tv=g.get("tv"), locked_at=now.isoformat(timespec="minutes"), replay=replay,
                result="pending", profit=None, clv=None, live_clv=None, close_final=False, graded_at=None)


def backfill(now, bets, G, only=None):
    """One time, at launch: the bets these exact rules would have locked for games from REPLAY_FROM (the first day Bet
    Slip had bets), at the lines Cukey recorded, with the model refit each day on only the games finished before it.
    Marked replay=True. Ratings and trends are frozen the day before each game, so nothing later leaks in."""
    n = 0
    for sp, mks in MARKETS.items():
        if only and sp != only:
            continue
        rows = features(sp, G[sp], now)
        by = {r["id"]: r for r in rows}
        for mk in mks:
            jobs = collections.defaultdict(list)
            for g in G[sp]:
                S = [x for x in g.get("snaps") or [] if cur_of(x, mk)]
                o = quote(g, "espn_open", mk)
                if (g["start"][:10] < REPLAY_FROM or not S or not o or g["id"] not in by or not g.get("first_seen") or g["first_seen"] >= S[0][0]
                        or f"early|{sp}|{g['id']}|{mk}" in bets or S[0][0] >= LIVE_FROM["at"]):
                    continue
                for x in S:                                       # the first reading, then any change inside the window
                    t, cur = parse_t(x[0]), cur_of(x, mk)
                    if (t - parse_t(S[0][0])).total_seconds() / 60 > MAX_AGE[(sp, mk)] or cur[0] != o[0] or t > now:
                        break
                    if t.hour >= QUIET_BEFORE and t < parse_t(g["start"]) - timedelta(minutes=5) and None not in (cur[1], cur[2], o[1], o[2]):
                        jobs[t.strftime("%Y-%m-%d")].append((t, g, cur, o))
            for d in sorted(jobs):
                pred, gap = fit(rows, sp, mk, d), fair_gap(rows, d) if sp == "nhl" else None
                for t, g, cur, o in sorted(jobs[d], key=lambda j: j[0]):
                    b = decide(sp, mk, g, cur, o, float(pred([by[g["id"]]])[0]), t, True, f=by[g["id"]]["f"], gap=gap and gap(by[g["id"]]))
                    if b and mk == "spread" and reversed_open(g):         # nobody could have bet it at that number
                        continue
                    if b and b["key"] not in bets:
                        bets[b["key"]] = b
                        n += 1
    return n


def opened(g):
    """When this game's first line went up, or None."""
    return next((x[0] for x in g.get("snaps") or [] if cur_of(x, "total") or cur_of(x, "spread")), None)


def slate(now, G):
    """The games +Cukey is waiting on or has run today (the header's Scanned count): not tipped yet, both teams at MIN_GAMES, and the line is due today. Openers go
    up the day before, so that's tomorrow's games, plus today's that opened today or still haven't. Teams no book has priced all season (the small
    schools D1 teams schedule) are left out: those games never get a line."""
    d0, d1, out, priced = now.strftime("%Y-%m-%d"), (now + timedelta(days=1)).strftime("%Y-%m-%d"), [], set()
    L = [g for g in G.get("ncaab") or [] if season(g["start"]) == season(now.isoformat())]
    for g in L:
        if opened(g) or g.get("espn_open"):
            priced |= {str(g[x]["id"]) for x in ("home", "away")}
    for g in L:
        d, o = g["start"][:10], opened(g)
        if d not in (d0, d1) or g.get("state") != "pre" or parse_t(g["start"]) <= now or g.get("_n", 0) < MIN_GAMES or not {str(g[x]["id"]) for x in ("home", "away")} <= priced:
            continue
        if d == d1 or not o or o[:10] == d0:
            out.append(g)
    return out


def scanned(now, G, ran=()):
    """{done, of}: how many of today's slate the model has been run on. ran = the games run just now; kept in scans.json."""
    R = load(P_SCANS, None)
    if R is None:                         # the first time: the lines already up were run before this was being written down
        R = {g["id"]: opened(g) for g in slate(now, G) if opened(g)}
    R.update({i: now.isoformat(timespec="minutes") for i in ran if i not in R})
    R = {k: t for k, t in R.items() if t >= (now - timedelta(days=7)).strftime("%Y-%m-%d")}
    save(P_SCANS, R)
    S = slate(now, G)
    return dict(done=sum(g["id"] in R for g in S), of=len(S))


def scan(now, bets, G):
    RAN.clear()
    if now.hour < QUIET_BEFORE:
        return 0
    n, today = 0, now.strftime("%Y-%m-%d")
    for sp, mks in MARKETS.items():
        due = [(g, mk, *x) for g in G[sp] for mk in mks for x in [_due(g, sp, mk, now, bets)] if x]
        if not due:
            continue
        rows = features(sp, G[sp], now)
        by = {r["id"]: r for r in rows}
        for g, mk, cur, o in due:
            r = by.get(g["id"])
            if not r:
                continue
            if (FITS.get((sp, mk)) or [None])[0] != today:
                FITS[(sp, mk)] = (today, fit(rows, sp, mk, today), fair_gap(rows, today) if sp == "nhl" else None)
            RAN.add(g["id"])
            b = decide(sp, mk, g, cur, o, float(FITS[(sp, mk)][1]([r])[0]), now, tr=trust(sp, mk, bets), f=r["f"],
                       gap=FITS[(sp, mk)][2] and FITS[(sp, mk)][2](r))
            if not b:
                continue
            key = b["key"]
            bets[key] = b
            n += 1
            print("early lock:", sp, b["away"], "@", b["home"], mk, b["side"], cur, f"exp {b['edge']:+.3f}")
    return n


def mark_prev(bets):
    for b in bets:
        b.pop("prev_clv", None)
        if not b["close_final"] and b.get("live_clv") is not None:
            b["prev_clv"] = b["live_clv"]


def refresh(now, bets, G):
    """Live CLV, closing CLV and results."""
    ix = {(sp, g["id"]): g for sp in MARKETS for g in G[sp]}
    for b in bets.values():
        g = ix.get((b["sport"], b["gid"]))
        if not g or (b["result"] != "pending" and b["close_final"] and not b.get("reversed") and b["mkt"] != "spread"):
            continue
        b["tv"] = g.get("tv") or b.get("tv")
        if b["mkt"] == "spread" and reversed_open(g):         # the feed had the teams swapped: the bet never existed at that line
            b.update(result="void", profit=0.0, clv=None, live_clv=None, close_final=True, reversed=True, graded_at=now.isoformat(timespec="minutes"))
            continue
        if b.pop("reversed", None):                            # voided by an earlier, stricter check: grade it normally
            b.update(result="pending", profit=None, clv=None, live_clv=None, close_final=False, graded_at=None)
        mk, c, res = b["mkt"], quote(g, "close", b["mkt"]), g.get("result") or {}
        if c and not b["close_final"] and parse_t(g["start"]) <= now:
            v = clv_of(mk, b["sport"], b["side"], b["cur"], c)
            if v is not None:
                b.update(clv=round(v, 4), live_clv=round(v, 4), close_final=True, close=c[0])
        if not b["close_final"]:
            S = [x for x in g.get("snaps") or [] if cur_of(x, mk)]
            v = clv_of(mk, b["sport"], b["side"], b["cur"], cur_of(S[-1], mk)) if S else None
            b["live_clv"] = b["live_clv"] if v is None else round(v, 4)
        if b["result"] == "pending" and g.get("state") == "final" and res.get("hs") is not None:
            m = res["hs"] - res["as"] + b["line"] if mk == "spread" else res["hs"] + res["as"] - b["line"]
            m = m if b["side"] in ("home", "over") else -m
            r, p = ("push", 0.0) if m == 0 else ("win", round(am_dec(b["price"]) - 1, 4)) if m > 0 else ("loss", -1.0)
            b.update(result=r, profit=round(p * b["units"], 4), graded_at=min(now, parse_t(g["start"]) + timedelta(hours=3)).isoformat(timespec="minutes"),
                     final=f"{b['away']} {res['as']:.0f} - {b['home']} {res['hs']:.0f}")
        elif b["result"] == "pending" and str(g.get("state")) in ("postponed", "canceled", "cancelled"):
            b.update(result="void", profit=0.0, graded_at=now.isoformat(timespec="minutes"))


LIVE_FROM = {}


def names_of(G):
    return {(sp, g["id"]): [g[s].get("short") or g[s].get("name") for s in ("away", "home")] + [str(g[s]["id"]) for s in ("away", "home")] for sp in G or {} for g in G[sp]}


def shown(bets, G):
    """The plays +Early lists: MIN_SHOW units and up, with what Cukey_ and the Posts tab read (team names, our number = the
    close the model expects)."""
    names, out = names_of(G), []
    for b in bets:
        if b["units"] >= MIN_SHOW:
            b = dict(b, our_line=b.get("fair"))
            b["away_name"], b["home_name"], b["away_id"], b["home_id"] = names.get((b["sport"], b["gid"])) or (b["away"], b["home"], "", "")
            out.append(b)
    return out


def both_bets(bets, slip, G=None):
    """+Both: the plays locked by +Early AND Bet Slip on the same side. A play exists from the moment the second model locks
    it, so it takes that lock's line and price. Size = the average of the two models' sizes. A bet either one voided is out."""
    S, out = {(b["sport"], b["gid"], b["mkt"]): b for b in slip}, []
    names = names_of(G)
    for e in bets.values():
        s = S.get((e["sport"], e["gid"], e["mkt"]))
        if not s or e["units"] < MIN_SHOW or s["side"] != e["side"] or "void" in (s["result"], e["result"]) or s.get("track"):
            continue
        b = dict(s if parse_t(s["locked_at"]) > parse_t(e["locked_at"]) else e)
        u = (e["units"] + s["units"]) / 2
        b.update(key=f"both|{e['sport']}|{e['gid']}|{e['mkt']}", profit=None if b["profit"] is None else round(b["profit"] / b["units"] * u, 4), units=u,
                 u_early=e["units"], u_slip=s["units"], our_line=s.get("fair"), replay=bool(e.get("replay")))
        b["away_name"], b["home_name"], b["away_id"], b["home_id"] = names.get((e["sport"], e["gid"])) or (e["away"], e["home"], "", "")     # Cukey_ and the Posts tab read these
        out.append(b)
    return sorted(out, key=lambda b: (b["date"], b["start"], b["key"]))


def style(b):
    """Which captions fit a play: over, under, favorite, underdog, longshot (getting 10 or more) or pick (a pick'em)."""
    if b["mkt"] == "total":
        return b["side"]
    x = b["line"] if b["side"] == "home" else -b["line"]
    return "favorite" if x < 0 else "pick" if x == 0 else "underdog" if x < 10 else "longshot"


def write_post(b, n):
    """A play's write-up: date, play, units and caption number n for its style. The captions (captions.json, made by make_captions.py) are short general
    reasons, on purpose: nothing about ratings, stats or our number, so nobody can work out how the model thinks (Mike, Jan 1)."""
    day, pr = datetime.fromisoformat(b["start"]).strftime("%a, %b %-d"), f"({b['price']:+.0f})"
    if b["mkt"] == "total":
        play = f"{b['away_name']}/{b['home_name']} {'o' if b['side'] == 'over' else 'u'}{b['line']:g} {pr}"
    else:
        x = b["line"] if b["side"] == "home" else -b["line"]
        play = f"{b['home_name'] if b['side'] == 'home' else b['away_name']} {'PK' if x == 0 else f'{x:+g}'} {pr}"
    C = CAPTIONS[style(b)]
    text, tails = C["list"][n % len(C["list"])]
    head = f"{VC.SPORTS[b['sport']]['label']} {'🏒' if b['sport'] == 'nhl' else '🏀'}\n{day}\n\n{play} | {b['units']:g}u\n\n"
    room = 280 - len(head) - 1 - len(text) - 1                      # X's limit, the emoji counting as 2
    return head + text + next((" " + C["tails"][j] for j in tails if len(C["tails"][j]) <= room), "")      # the longest closing line that still fits


def add_posts(B, V, now):
    """Write each play's post once, the moment it locks, and keep it. Captions go in order within a style and only start over once all of them have been
    used; CAP_START is where Cukey_'s archive (history.json) left off. A +VIP play has the same caption as its +Cukey copy."""
    P, Q = load(P_POSTS, {}) or {}, load(P_VIP, {}) or {}
    was, gid, got, nxt = json.dumps([P, Q]), lambda k: k.split("|", 1)[1], {}, dict(CAP_START)
    for D in (P, Q):
        for k in [k for k, x in D.items() if x.get("v") != CAP_V]:    # written with an older set of captions
            del D[k]
        for k, x in D.items():
            got[gid(k)] = (x["s"], x["n"])
            nxt[x["s"]] = max(nxt[x["s"]], x["n"] + 1)
    for b in sorted([*B, *V], key=lambda b: (b["locked_at"], b["key"])):
        D, g, s = P if b["key"].startswith("early|") else Q, gid(b["key"]), style(b)
        if b["key"] not in D:
            if got.get(g, (None,))[0] != s:
                got[g], nxt[s] = (s, nxt[s]), nxt[s] + 1
            D[b["key"]] = dict(text=write_post(b, got[g][1]), s=s, n=got[g][1], v=CAP_V, at=now.isoformat(timespec="minutes"))
        b["post"] = D[b["key"]]["text"]
    if json.dumps([P, Q]) != was:
        save(P_POSTS, P)
        save(P_VIP, Q)


def clv_series(path, now, B):
    """Today's CLV, one point per update. Calendar day, like the page: a new chart starts at 12:15 AM."""
    day = now.strftime("%Y-%m-%d")
    hist = load(path, {}) or {}
    v = [(b["clv"] if b["close_final"] else b["live_clv"], b["price"], b["close_final"], b["units"]) for b in B if b["date"] == day and b["result"] != "void"]
    v = [x for x in v if x[0] is not None]
    if v and (now.hour, now.minute) >= (0, 15):
        hist.setdefault(day, []).append(dict(t=now.isoformat(timespec="minutes"), avg=round(float(np.mean([x[0] for x in v])), 4),
                                             xp=round(sum(clv_ev(c, p) * u for c, p, _, u in v), 3), n=len(v), final=sum(bool(x[2]) for x in v)))
        hist = {k: x for k, x in hist.items() if k >= (now - timedelta(days=3)).strftime("%Y-%m-%d")}
        save(path, hist)
    return dict(date=day, points=hist.get(day, []))


def export(now, bets, G=None):
    B = sorted(bets.values(), key=lambda b: (b["date"], b["start"], b["key"]))
    slip = load(os.path.join(CK, "docs", "slip.json"), {}) or {}
    X = both_bets(bets, slip.get("bets") or [], G)
    pair = {b["key"].replace("both|", "early|", 1) for b in X}          # +Early's side of each +Cukey play, any size: the line and price menus size from it
    A, B = B, shown(B, G)
    add_posts(B, X, now)
    save(OUT, dict(updated=now.isoformat(timespec="minutes"), scan=scanned(now, G, RAN) if G else None, since=REPLAY_FROM, live_from=LIVE_FROM.get("at"), unit_pct=UNIT_PCT, day_cap=0.3, trust={"|".join(k): trust(*k, bets) for k in TRUST0}, live_markets=["|".join(t["key"]) for t in TEST],
                   clv_today=clv_series(P_CLV, now, B), test={"|".join(t["key"]): dict(n=t["n"], clv=t["clv"], roi=t["roi"]) for t in TEST}, bets=B,
                   both=dict(updated=now.isoformat(timespec="minutes"), since=REPLAY_FROM, live_from=LIVE_FROM.get("at"), live_markets=list(TEST_BOTH), test=TEST_BOTH,
                             clv_today=clv_series(P_BOTH, now, X), bets=X, early=[b for b in A if b["key"] in pair])))


def run(now=None):
    now = now or datetime.now(ET)
    os.makedirs(DIR, exist_ok=True)
    st = load(os.path.join(DIR, "state.json"), {}) or {}
    if not st.get("at"):
        st["at"] = now.isoformat(timespec="minutes")
        save(os.path.join(DIR, "state.json"), st)
    LIVE_FROM.update(st)
    bets = {k: b for k, b in (load(P_BETS, {}) or {}).items() if b["sport"] in MARKETS}          # a sport taken off (NHL, Dec 30) goes completely
    for b in bets.values():             # bets sized under an older rule: same edge and trust, today's scale
        if b.get("sizing") != SIZING:
            b.setdefault("trust", TRUST0[(b["sport"], b["mkt"])])
            u = units_of(b["edge"], b["price"], b["trust"])
            b["profit"] = None if b["profit"] is None else round(b["profit"] / b["units"] * u, 4)
            b.update(units=u, sizing=SIZING)
    G = {sp: games(sp) for sp in MARKETS}
    if not st.get("restore_v1"):                 # Dec 28: the first replay as it was, minus only the reversed lines (a rebuild had
        R0 = {k: b for k, b in (load(os.path.join(DIR, "restore.json"), {}) or {}).items() if b["sport"] in MARKETS}          # reshuffled real bets too); every live bet stays
        if R0:
            bets = dict(R0, **{k: b for k, b in bets.items() if not b.get("replay")})
            st.update(replay_v=REPLAY_V, restore_v1=now.isoformat(timespec="minutes"))
            save(os.path.join(DIR, "state.json"), st)
    if st.get("replay_v") != REPLAY_V:           # rules or data handling changed: rebuild the replay, keep every live bet
        bets = {k: b for k, b in bets.items() if not b.get("replay")}
        print("early: replayed", backfill(now, bets, G), "bets since", REPLAY_FROM)
        st.update(replayed=now.isoformat(timespec="minutes"), replay_v=REPLAY_V)
        save(os.path.join(DIR, "state.json"), st)
    head = _sh("git rev-parse HEAD", CK).stdout.strip()
    if head != st.get("head"):                   # new lines are in: remember each open bet's CLV from the run before (the arrow on the Plays tabs)
        mark_prev(bets.values())
        st["head"] = head
        save(os.path.join(DIR, "state.json"), st)
    n = scan(now, bets, G)
    refresh(now, bets, G)
    save(P_BETS, bets)
    export(now, bets, G)
    print(f"early {now:%H:%M}: {n} locked, {len(bets)} bets", flush=True)
    return n


def _sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=300)


def _push():
    _sh("git add early/data docs/early.json", ROOT)
    if _sh('git commit -qm "+Early"', ROOT).returncode:
        return
    for _ in range(4):
        if _sh("git pull -q --rebase -X theirs && git push -q", ROOT).returncode == 0:
            return
        _sh("git rebase --abort", ROOT)
        time.sleep(5)
    print("early: push failed, will retry with the next run", flush=True)


def loop(minutes):
    end, last = time.time() + minutes * 60, None
    while time.time() < end:
        try:
            if last is None or datetime.now(ET).hour >= QUIET_BEFORE or datetime.now(ET).hour < 2:      # to 2 AM: late games still grade
                _sh("git fetch -q --depth 1 origin main && git reset -q --hard origin/main", CK)
                head = _sh("git rev-parse HEAD", CK).stdout.strip()
                if head and head != last:
                    run()
                    _push()
                    last = head
        except Exception:
            traceback.print_exc()
        time.sleep(45)


if __name__ == "__main__":
    if "--loop" in sys.argv:
        loop(float(sys.argv[sys.argv.index("--loop") + 1]))
    else:
        run()
