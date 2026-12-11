# Sports Tournament Scheduling with a Genetic and a Memetic Algorithm

Repository Link: https://github.com/abdelzx/AI-Project/

26CSCI05I Logic and Artificial Intelligence, Fall 2026, Phase 2
Group 35, Project 11

The program builds the schedule of a double round-robin league (every pair of
teams plays twice, once in each team's hall). Halls can be shared by two teams
and are only open in some time slots. Three methods are implemented and can be
compared:

| Short name | Method | File |
| --- | --- | --- |
| Greedy | first-fit constructor with a rest rule (the baseline schedule) | `src/greedy.py` |
| GA | genetic algorithm | `src/ga.py` |
| MA | memetic algorithm (the GA plus a local search) | `src/ma.py` |

All three were written by us. No search or evolutionary library is used.

## 1. Install

You need Python 3.9 or newer (tested with Python 3.11 and 3.13).

```
cd G35_P11_Implementation
python -m venv venv
venv\Scripts\activate          (Windows)
source venv/bin/activate       (Linux / macOS)
pip install -r requirements.txt
```

The only libraries are PyQt6 (the GUI) and matplotlib (the figures).

## 2. Run the GUI

```
python src/main.py
```

The window has four tabs that are used from left to right:

1. **Instance**: enter the number of teams, venues and days and press
   *Generate instance*, or load one of the files in `data/instances`.
2. **Solve**: choose Greedy, GA or MA, set the parameters, press *Run* and
   watch the convergence curve and the calendar change.
3. **Schedule**: the solution per venue and per team, its violations, export
   to CSV or JSON, and a checker for schedule files.
4. **Compare**: runs the algorithms several times on the same instance and
   shows the statistics, a box plot and the convergence curves side by side.

`UserManual.pdf` explains every feature with screenshots.

## 3. Command line

Every feature also works without the GUI.

```
python src/main.py generate --teams 8 --out my_league.json
python src/main.py solve data/instances/league08.json --out schedules
python src/main.py check data/instances/league08.json schedules/league08_ma.csv --list
python src/main.py show data/instances/league08.json schedules/league08_ma.csv --team "Team A"
python src/main.py compare data/instances/league08.json --runs 30 --out compare_out
python src/main.py experiment data/instances/league12.json --algorithm GA --param pop_size --values 4 8 16 32 --runs 10
python src/main.py study
python src/main.py figures --out figures
```

| Command | What it does |
| --- | --- |
| `generate` | writes a random instance file |
| `solve` | builds one schedule with each algorithm, saves them and prints f |
| `check` | counts the violations of a schedule file (H1-H3, S1-S5) and prints f |
| `show` | prints the calendar of every venue and the table of every team |
| `compare` | repeated runs with mean, median, standard deviation, best, worst, the Wilcoxon rank-sum test, a box plot and a log |
| `experiment` | repeats runs while one parameter is varied, writes a CSV and a convergence figure |
| `study` | repeats all experiments of the report (one to two hours, two runs at a time) |
| `figures` | draws the figures of the report from the files in `data/results` |

`python src/main.py <command> --help` lists the options of a command.

Runs are reproducible: the same seed gives the same schedule and the same
`*_runs.csv` file. Times are written to a separate `*_times.csv` file because
they change from run to run.

## 4. Folders

```
G35_P11_Implementation/
├── src/
│   ├── main.py          entry point (GUI without arguments, otherwise commands)
│   ├── instance.py      instance class, generator, JSON files
│   ├── fitness.py       objective function, full and incremental evaluation
│   ├── greedy.py        greedy baseline
│   ├── operators.py     selection, crossover and mutation
│   ├── ga.py            genetic algorithm
│   ├── ma.py            memetic algorithm and its local search
│   ├── solver.py        list of the algorithms
│   ├── result.py        result of one run
│   ├── stats.py         mean, median, standard deviation, rank-sum test
│   ├── experiments.py   repeated runs, comparison, the experiments of the report
│   ├── plots.py         matplotlib figures
│   ├── report_figures.py figures of the report
│   ├── schedule_io.py   schedule files and schedule tables
│   ├── gui.py           PyQt6 user interface
│   └── tests/           unit tests
├── data/
│   ├── instances/       the instances used in the report (4 to 32 teams)
│   └── results/         the CSV files behind the tables and figures of the report
├── requirements.txt
├── README.md
└── UserManual.pdf
```

## 5. Result files

`data/results` holds the output of `python src/main.py study`, which is what
the tables and figures of the report were made from. `environment.txt` in the
same folder describes the machine the study was run on.

| Files | Experiment |
| --- | --- |
| `main_*.csv` | Greedy, GA and MA on 8, 12 and 16 teams, 30 runs (seeds 1 to 30) |
| `scaling_*.csv` | 4, 20, 24 and 32 teams, 10 runs |
| `param_*.csv` | parameter study on 12 teams, 10 runs per setting (seeds 101 to 110) |
| `strict_*.csv` | MA with one full evaluation charged per tried slot |
| `phase1_*.csv` | the parameter values we started with (population 50) |
| `long_*.csv` | GA and MA on 16 teams with 300,000 evaluations |
| `memory.csv` | peak memory (tracemalloc), 4 to 20 teams |
| `eval_time.csv` | time of one full and one incremental evaluation |

`*_runs.csv` has one line per run, `*_times.csv` the run times and
`*_curves.csv` the mean convergence curves.

## 6. Tests

```
cd src
python -m unittest discover -s tests -v
```

There are 20 tests. They check the objective function against four schedules
counted by hand (one of them with a known number of H1, H2 and H3 violations),
check directly that the greedy schedule of every instance file breaks no hard
constraint, compare the incremental evaluation with the full evaluation after
thousands of random moves, and check that runs are reproducible and respect
the budget.

## 7. Run times

With the default budget of 60,000 evaluations one run takes about 4 s for
8 teams, 9 s for 12 teams and 17 s for 16 teams on our test machine (Windows 10,
Ryzen 5 5600X, Python 3.11), and a little over a minute for 32 teams. Larger budgets can be typed into the GUI; the
*Stop* button ends a run after the current generation.
