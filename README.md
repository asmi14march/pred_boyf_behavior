# friendcast

Predicts how likely a friend is to join a plan, based on past invites, and ranks
the best upcoming slots and activities. It only works with friends who opted in.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
friendcast demo                          # synthetic data for four invented friends
friendcast evaluate --neural             # train on the past, test on the future
friendcast forecast --friend friend_a    # best slots in the next 7 days
pytest
```

## Results on the synthetic demo

Trained on the earliest 75% of invites and tested on the latest 25%:

| | ROC AUC (higher is better) | Brier score (lower is better) |
|---|---|---|
| Logistic regression (default) | 0.851 | 0.154 |
| Neural network (average of 5) | 0.834 | 0.165 |
| Baseline: friend's past join rate | 0.696 | 0.195 |

The demo data has habits built in, so these numbers show that the code can find
patterns that exist. They say nothing about accuracy on real people.

## Using your own data

`data/log.csv`, one row per invite, including the declined ones:

```csv
when,friend,activity,notice_days,joined,group_size,energy
2026-01-10 19:00,riya,food,2,1,4,3
```

`group_size` and `energy` are optional. `energy` (1-5) is the friend's own rating;
leave the column out if they don't share it.

`data/consent.csv`, one row per friend, filled in after they agree:

```csv
friend,consented
riya,yes
```

If the log contains anyone without a `yes`, it is refused. `.gitignore` excludes
`data/` and all CSV files, so real logs stay out of git.

## Psychology factors

| Factor | How it is represented |
|---|---|
| Habit | overall and recent join rates |
| Context | day type, time of day, activity |
| Planning | days of notice |
| Social setting | small group or big group (5+), learned per friend |
| Energy | the friend's own 1-5 rating |

Forecasts assume the friend's typical group size and energy, because future values
are unknown. `evaluate` uses the logged values, so its scores are a little optimistic.

## Pressure or everyday friction?

`friendcast reflect --journal data/journal.csv` summarises a private diary of your
interactions. Log ordinary and good moments too, or the share means nothing.

```csv
when,side,behaviour,repaired
2026-01-10,them,cancelled,1
2026-01-12,me,guilt_trip,0
```

- `side` is `me` or `them`. No names are needed, and both sides are counted.
- `repaired` is 1 if it was acknowledged or put right.
- **Everyday:** kept_plan, helped, asked_favour, said_no, disagreed,
  persuaded_openly, cancelled, late_reply, forgot, snapped
- **Pressure:** guilt_trip, silent_treatment, repeated_after_no, denied_event, lied,
  cut_off_from_others, threat

It reports the pressure share with a 95% range, how many weeks it spans and how
often it was put right. It never labels a person: intent can't be measured from a
diary, and these lists are a plain-language grouping, not a validated scale.

### Extra behaviours for a partner

The diary also accepts checked_phone, tracked_location, controlled_money,
controlled_choices, pressured_intimacy and physical_harm, all counted as pressure.
A single threat, physical harm or pressure for intimacy is flagged whatever the
percentage. If someone finding the diary could put you at risk, don't keep it on a
device they can open.

## Partner mode

Each person rates only their own day. The tool forecasts how close each will feel
tomorrow and shows which factors are most strongly linked to it.

```bash
friendcast partner demo        # synthetic data for an invented couple
friendcast partner evaluate    # average error, in rating points
friendcast partner forecast
friendcast partner science     # which factors beat random noise?
friendcast partner dynamics    # how you affect each other day to day
```

`data/checkins.csv`, one row per person per day (closeness and stress are 1-5):

```csv
date,person,closeness,stress,sleep_hours,hours_together
2026-01-10,me,4,2,7.5,3
2026-01-10,partner,3,4,6,3
```

`data/partner_consent.csv` needs a `yes` from both:

```csv
person,consented
me,yes
partner,yes
```

It needs at least 30 usable days for a forecast and about 41 for `evaluate`. Links
are not causes. It does not predict cheating, breakups or whether someone loves you.

### Science factors

Optional columns in `checkins.csv`, each logged by the person they describe:
`hrv_ms` (heart rate variability), `caffeine_cups`, `steps_k`, `novelty` (1 if you did
something new), `positives` and `negatives` (good and bad moments counted that day).

Worked out for you: sleep debt over 7 days, volatility, joint stress, weekly rhythm,
the other person's closeness, and the balance of good to bad moments.

**Moon phase** is included as a control. It should not matter. `science` scrambles
each factor on held-out days and measures how much worse predictions get. A factor
passes only if it beats all 20 random factors.

Chance findings still happen. Across 12 simulated couples, caffeine and moon phase,
which have no effect in the simulator, each passed once. In the default demo it is
caffeine that passes. Treat a pass as a hint to test again, not proof.

`forecast` and `evaluate` use only the basic factors.

### Couple dynamics

`dynamics` fits `x(t+1) = A x(t) + b` to both people's closeness:

- **Inertia** (diagonal of A): how much today's feeling carries into tomorrow.
- **Pull** (off-diagonal): how much one person's day carries into the other's.
- **Resting point** and **half-life**: where things settle, and how fast.

This is a simple linear relative of the nonlinear models of Gottman, Murray and
colleagues ([abstract](https://researchportal.bath.ac.uk/en/publications/mathematics-of-marital-conflict-qualitative-dynamic-mathematical-/)).
Pull is a statistical link, not proof of influence or manipulation.

## How it works

- **Features:** weekday or weekend, time of day and activity (each learned per
  friend), days of notice, and overall and recent join rates.
- **Model:** regularised logistic regression, which copes with small datasets.
- **Neural option:** `--neural` tests a small multilayer network with early stopping,
  the approach in chapter 8 of Enrique Garcia Ceja's
  [Behavior Analysis with Machine Learning Using R](https://enriquegit.github.io/behavior-free/deeplearning.html).
- **No leakage:** history features use only earlier invites, and evaluation splits
  by time, not at random.

## Limits

- Expect weak results with only a few dozen invites per friend. Trust the model
  only if `evaluate` beats the baseline on your data.
- It predicts replies to invites. It does not infer mood, loyalty, relationships
  or life events, and it knows nothing about exams, travel or illness.
- Tell friends what you log, show it to them if they ask, and delete it if they
  change their mind. Don't log messages, location or social media activity.
