# Hidden Track

A music recommender. Pick three songs, get ten more, each with a reason.

**Try it: https://melgwyncarmichael-a11y.github.io/hidden-track/**

It compares six recommendation models on the listening data of 50,000 real, anonymous listeners. With 20% of each test listener's songs hidden, the best model's top 10 found at least one for 78% of listeners. Suggesting popular songs managed 28%.

Everything runs in the browser from saved results. Listeners' full histories are not included.

## Results

| Model | Listeners with a hidden song in their top 10 | Share of songs ever suggested |
|---|---|---|
| Implicit ALS | 77.6% | 51.7% |
| Item-item | 72.0% | 52.8% |
| User-user | 71.3% | 66.6% |
| SVD | 69.4% | 50.9% |
| Clustering | 52.5% | 22.0% |
| Popularity | 27.6% | 1.0% |

Tested on 5,000 listeners, with settings chosen on a different 5,000. The data covers the 5,000 most popular songs and listeners who play at least 30 of them. The test shows whether a model finds songs people already play, not whether they would enjoy something new.

## How it works

- `pipeline/prepare.py` cleans the data: merges repeated songs and removes wrongly titled ones
- `pipeline/models.py` has the six models
- `pipeline/evaluate.py` hides songs, tunes each model and scores it
- `pipeline/export.py` saves the results for the page
- `site/index.html` is the page's source
- `make_web.py` packs the page into one file, without listeners' full histories
- `index.html` is that file, and is what the live page shows

## Run it yourself

Download `train_triplets.txt.zip`, `msd_summary_file.h5` and `sid_mismatches.txt` from [millionsongdataset.com](http://millionsongdataset.com/) into `data/raw/` (about 800 MB). Check the dataset's terms before you share anything made from it.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
.venv/bin/python -m pytest
.venv/bin/python make_web.py
```

Then open `site/index.html`, or share `hidden-track.html`. The tests also run without the data, and skip the checks on saved results.

## Data

Taste Profile subset of the Million Song Dataset (McFee, Bertin-Mahieux, Ellis and Lanckriet, 2012), collected by The Echo Nest. Sleeves are drawn, not real cover art.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the song and listening data, including the results saved inside `index.html`, which come from the dataset above and follow its terms.
