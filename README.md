# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wl0502749-code/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wl0502749-code/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies a vibration time series into `sustained_rise`, `step_stable`, `spike_recovery`, `no_change` or `insufficient_data`, and estimates the onset time of a confirmed change. It separates inactive floor readings from active ones, enforces the minimum-count and minimum-span rules, and dates a change from the smoothed series with a slope detector and back-extrapolation.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` reads one UTF-8 JSON line per case (`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one UTF-8 JSON line per case (`label`, `onset_time`) to the matching stem in `MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13, standard library only.

## License

MIT — see [LICENSE](LICENSE).

---

Optional: earn referral rewards, a second way to make money — [join make.fun](https://make.fun/r/4rzbqkgp).
