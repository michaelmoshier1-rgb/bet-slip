"""One-time export for Cukey_'s archives and Results: the NCAAB plays today's +Cukey rules (3u and up) would have taken before the
tracked record starts (REPLAY_FROM), last season and this one, with the ones Bet Slip also liked marked VIP. A walk-forward backtest,
labelled "Backtest" on the site. Nothing here feeds +Cukey or +CLV. Write-ups use every team's ratings as of the morning before the game.
usage: python history_export.py bs.pkl out.json   (bs.pkl = Bet Slip's own walk-forward picks, totals re-centered daily by TBIAS and gaps over MAX_GAP skipped, as live)"""
import bisect
import inspect
import json
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import early as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from vault import slip as S  # noqa: E402

FROM = "2025-08-01"


def snapshots(G):
    """{day: (teams, league)}: Bet Slip's ratings as of each morning."""
    src = inspect.getsource(E.SR.build)
    hook = "        # ---- rate today's games with what was known this morning ----\n"
    assert src.count(hook) == 1
    src = src.replace(hook, "        SNAP[d.isoformat()] = ({tid: dict(adj_o=float(O[i]), adj_d=float(D[i]), adj_em=float(O[i] - D[i]), tempo=float(T[i]), elo=elo[tid])\n"
                      "                                for tid, i in idx.items() if seen[i] or gcount[i] >= 1}, dict(lg=lg, tempo=lgT)) if d.isoformat() >= '" + FROM + "' else None\n" + hook)
    ns = dict(vars(E.SR), SNAP={})
    exec(src, ns)
    ns["build"](G)
    return {k: v for k, v in ns["SNAP"].items() if v}


def main(bs, out):
    sp, rows = "ncaab", []
    G = E.games(sp)
    R, by, snap = E.features(sp, G), {g["id"]: g for g in G}, snapshots(G)
    days = sorted(snap)
    B = pd.read_pickle(bs)
    B = {(r.id, r.mk, r.side): S.units_of(r.mk, r.gap) for r in B[B.bet].itertuples()}
    for mk in E.MARKETS[sp]:
        for m in sorted({r["d"][:7] for r in R if FROM <= r["d"] < E.REPLAY_FROM}):
            T = [r for r in R if r["d"][:7] == m and r["d"] < E.REPLAY_FROM and mk in r["y"] and r["done"]]
            if not T:
                continue
            for r, p in zip(T, E.fit(R, sp, mk, m + "-01")(T)):
                g = by[r["id"]]
                o = E.quote(g, "espn_open", mk)
                if g["_n"] < E.MIN_GAMES or E.implied(sp, mk, o) is None or mk == "spread" and (not E.trusted_side(g, r["f"]) or E.reversed_open(g)):
                    continue
                target = E.implied(sp, mk, o) + float(p)
                ed = E.edges(sp, mk, o, target)
                if not ed:
                    continue
                e, side, price = max(ed)
                u, c, x = E.units_of(e, price, E.TRUST0[(sp, mk)]), E.clv_of(mk, sp, side, o, E.quote(g, "close", mk)), g["result"]
                if e < E.MIN_CLV or u < E.MIN_SHOW or c is None:
                    continue
                q = (x["hs"] - x["as"] + o[0] if mk == "spread" else x["hs"] + x["as"] - o[0]) * (1 if side in ("home", "over") else -1)
                win = 0.0 if q == 0 else E.am_dec(price) - 1 if q > 0 else -1.0
                h, a = g["home"], g["away"]
                b = dict(key=f"hist|{sp}|{g['id']}|{mk}", sport=sp, mkt=mk, start=g["start"], side=side, line=o[0], price=round(price), units=u,
                         our_line=round(-target if mk == "spread" else target, 2), result="push" if q == 0 else "win" if q > 0 else "loss", profit=round(win * u, 4), clv=round(c, 4),
                         away=a.get("abbr"), home=h.get("abbr"), away_name=a.get("short") or a.get("name"), home_name=h.get("short") or h.get("name"),
                         away_id=str(a["id"]), home_id=str(h["id"]))
                lock = (date.fromisoformat(g["start"][:10]) - timedelta(days=1)).isoformat()
                teams, lg = snap[days[min(bisect.bisect_left(days, lock), len(days) - 1)]]
                b["post"] = E.write_post(b, {str(k): v for k, v in teams.items()}, lg)
                us = B.get((g["id"], mk, side))
                if us is not None:
                    b["vu"] = (u + us) / 2                 # VIP size: the average of the two models' sizes, as on +CLV
                for k in ("away_id", "home_id"):
                    b.pop(k)
                b["al"], b["hl"] = (str(t.get("logo") or "").rsplit("/", 1)[-1].split(".")[0] for t in (a, h))
                rows.append(b)
        print(mk, len(rows), flush=True)
    rows.sort(key=lambda b: (b["start"], b["key"]))
    with open(out, "w") as f:
        json.dump(dict(note="Backtest: plays today's rules would have taken, not plays that were posted", bets=rows), f, separators=(",", ":"), ensure_ascii=False)
    D = pd.DataFrame(rows)
    D["s"] = np.where(D.start < "2026-08-01", "last", "this")
    for (s,), X in D.groupby(["s"]):
        V = X[X.vu.notna()]
        print(s, len(X), (X.result == "win").sum(), (X.result == "loss").sum(), round(X.profit.sum(), 1), round(100 * X.profit.sum() / X.units.sum(), 1), round(100 * X.clv.mean(), 2),
              "| VIP", len(V), (V.result == "win").sum(), (V.result == "loss").sum(), round((V.profit / V.units * V.vu).sum(), 1), round(100 * (V.profit / V.units * V.vu).sum() / V.vu.sum(), 1), round(100 * V.clv.mean(), 2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
