# Drafted or Developed?

Our entry for the NFL Big Data Bowl 2027 (Open Track).

The question: which movement traits does a player already have on draft day, and which ones change once he's in the league? The data covers the 2023-2025 draft classes, with their Combine drills plus up to three NFL seasons of tracking, so we can follow the same players from the Combine into the NFL.

We looked at three traits:

- top speed in games, compared to top speed in the Combine 40
- get-off for defensive linemen (reaction + acceleration)
- separation for WRs and TEs

## What we found so far

Top speed is pretty much set by draft day. Combine speed explains about 19% of the variation in game top speed, stable differences between players another 54%, and experience less than 1%. On average players got very slightly slower each season (-0.04 yd/s, not significant).

Get-off and separation didn't pass our reliability checks, so we can't say much about them yet.

## Running it

We ran everything on the Alliance cluster (Fir), so the scripts assume Slurm and the Alliance modules.

```bash
# Kaggle credentials (accept the competition rules on Kaggle first)
echo "KAGGLE_API_TOKEN=<your token>" > .env
chmod 600 .env

# runs the whole pipeline as a chain of Slurm jobs
scripts/submit_all.sh

# check progress
scripts/status.sh
```

If you're in more than one allocation, set `SLURM_ACCOUNT` first. If compute nodes don't have internet, run `bash scripts/download_data.sh` on the login node before submitting.

To run a single experiment without Slurm: `scripts/run.sh -n screen` (any name from `configs/`).

## Layout

- `src/bdb27/` measurement and stats code
- `src/exp_*.py` one script per experiment, settings in `configs/*.json`
- `scripts/` environment, data download, Slurm submission
- `tests/` tests on synthetic data

The competition data is CC BY-NC, so it's not in the repo. The download script puts it in `data/original/`.

Built on [research-project-template](https://github.com/stsirtsis/research-project-template).
