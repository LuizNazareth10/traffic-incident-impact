# traffic-incident-impact

Code, data and results for the paper *Which Incident Warnings Will Cost Time? Predicting Traffic Impact
from What Is Known When the Warning Arrives*.

When a traffic incident warning arrives, we predict if it will cause delay and how many vehicle-hours
will be lost. The data comes from the open feeds of NDW (Netherlands). Each reading is kept with the
time it arrived, and the models only see what had already arrived.

## Running

Python 3.12.

```bash
pip install -e ".[tabpfn,figures,dev]"

incident-impact labels        # delay and labels, about 1 min
incident-impact features      # the table the models read, about 1 min
python -m experiments.train   # all models, about 1 h without a GPU
python -m experiments.checks  # about 45 min
python -m experiments.value
python -m experiments.explain
python -m experiments.figures
python -m experiments.tables
pytest
```

These commands start from `data/`, which has the incidents, the road sections and the speeds around
each incident. TabPFN downloads its weights the first time. `train --skip-tabpfn` runs without it, but
the tables and figures of the paper need it.

The raw files do not fit here (12 GB). To collect your own:

```bash
incident-impact collect --hours 24
incident-impact lake
incident-impact other-days
```

They go to `lake/`, or to the folder in `INCIDENT_LAKE`.

## Data

`data/` covers 29 October to 17 December 2026, with gaps. `results/` has the tables, predictions and
figures of the paper, run on a Ryzen 5 5500 with 16 GB.

## License

MIT for the code. The data comes from [NDW](https://opendata.ndw.nu), CC0 1.0.
