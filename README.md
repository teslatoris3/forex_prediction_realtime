# forex_prediction_realtime

A real-time forex signal pipeline: pull candles from Dukascopy + MetaTrader, build a
few hundred technical features, and predict a buy/no-buy signal for the next candle
before it closes. This is a research project, not a trading product - I built it to
see how far a fairly standard feature-engineering + ML setup gets on 5-minute forex
data, with a proper walk-forward CV so I wasn't fooling myself.

This is a cleaned-up public snapshot of the original working repo. A few things
that mattered enough to call out up front:

- **Some of the feature-calculation internals are intentionally left as `...`
  stubs in this snapshot** - the RSI/SMA/ATR/RSTD `normalize=True` branches, part
  of the realtime-candle builder, and part of the feature-config extractor. That's
  not something I broke while cleaning this up - the strategy-specific parts of
  those functions were stripped before this ever went public, and I didn't try to
  reconstruct them from memory or guesswork. What's left (the `normalize=False`
  paths, candle features, ratios, shifted candles, windowed aggregation) is real
  and has tests. See `assets/diagram_feature_families.png` for which is which.
- There's a real bug in `modeling/target_generation.py`'s "long" branch - a stray
  `continue` means the target never actually gets computed per-row, it just
  returns a stale placeholder. I left it alone and pinned the behavior with a
  test instead of fixing it - this is a research snapshot, and quietly "fixing"
  an algorithm you didn't build isn't the job here.
- `assets/forex_prediction_1.png` and `forex_prediction_2.png` are the actual
  dashboard screenshots from when this was running live against real data.
  Everything else in `assets/` (the pipeline/feature-family/CV diagrams and the
  gold sweep GIF) is a schematic I made for this README - illustrative only, no
  benchmark numbers implied.

## how it's laid out

```
pipeline/
  data_crawlers/     dukascopy (async HTTP) + metatrader (mt5linux) OHLCV pulls
  stage_one_data/     merges sources, forward-fills gaps, asserts sanity (no
                      time gaps, OHLC ordering, no wild returns)
  create_features/    RSI / EMA / SMA / ATR / RSTD, candle shifts, windowed agg
  create_dataset/     joins all the per-symbol feature parquets into one dataset
  realtime_candle/    builds higher-timeframe candles from the M5 base
  configs/            symbol list, date ranges, feature toggles

modeling/
  target_generation.py       labels each row buy/no-buy/none from forward-looking
                              take-profit/stop-loss logic
  modeling_funcs.py           ETL glue - loads the dataset, attaches targets
  quant_cross_validation.py   walk-forward CV with an embargo gap + backtest eval
  utils/general_utils.py      eval metrics (precision/recall/f1 on the buy class)

tests/    pytest, covers the pure/deterministic parts (cleaning, feature merges,
          config parsing, dukascopy M1->M5 aggregation, the eval metrics, and
          the target-generation bug above)
```

## running it

You need your own MetaTrader terminal (or just skip that source and rely on
Dukascopy) and your own Dukascopy access - there's no bundled data source, and I'm
not shipping mine.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r pipeline/requirements.txt
cp pipeline/.env.example pipeline/.env   # fill in BROKER_PATH if you're using MT5
cd pipeline && python test.py
```

Tests don't need any of that - they run against small synthetic dataframes:

```bash
pip install -r requirements-dev.txt
pytest
```

## the actual signal

![Real-Time Market Dashboard - Broader View](assets/forex_prediction_1.png)
*USDJPY, buy signals in red, over roughly two years - this was actually running
against live candles, not backfilled after the fact.*

![Real-Time Market Dashboard - Detailed View](assets/forex_prediction_2.png)
*Same model, zoomed into the last few weeks.*

## how the pieces fit together (schematic)

![pipeline diagram](assets/diagram_pipeline.png)

![feature families](assets/diagram_feature_families.png)

![walk-forward CV shape](assets/diagram_cv_folds.png)

![pipeline sweep](assets/motion_pipeline_sweep.gif)

## license

MIT, see [LICENSE](LICENSE).
