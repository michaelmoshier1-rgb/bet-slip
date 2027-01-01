# bet-slip

+Early tab (`early/early.py`, `early.yml`): predicts where opening lines will close (NCAAB spreads and totals) and locks within minutes of open. The other tabs show Bet Slip's own model, which runs inside Cukey.

+Pong tab (`pong/pong.py`, `pong.yml`): table tennis match totals (TT Elite Series), tracking only. Needs the repo secret `BETSAPI_TOKEN` (BetsAPI's table tennis plan). The match archive stays in the Actions cache, not in the repo.
