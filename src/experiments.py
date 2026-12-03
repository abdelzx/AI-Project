"""Repeated runs, comparison of the algorithms and the experiments of the report.

compare_algorithms()   runs each algorithm several times on one instance with
                       different seeds and summarises the results (used by the
                       GUI and by "main.py compare")
measure_memory()       peak memory of one run, measured with tracemalloc
run_study()            every experiment of our report (used by "main.py study")

The file runs.csv that is written contains no timing columns, so running an
experiment twice with the same seed gives exactly the same file.  Times go to
a separate file because they change from run to run.
"""

import csv
import os
import time
import tracemalloc
from multiprocessing import Pool

from fitness import State, evaluate
from instance import Instance, generate_instance, save_instance
from operators import random_chromosome
from solver import run_algorithm
from stats import median, rank_sum_test, summary

CHECKPOINTS = 50          # points of a stored convergence curve
RUN_FIELDS = ["instance", "teams", "algorithm", "setting", "seed", "f", "hard",
              "soft", "h1", "h2", "h3", "s1", "s2", "s3", "s4", "s5", "feasible",
              "evaluations", "generations", "evals_to_feasible"]


def run_row(inst, algorithm, params, seed, setting="default", should_stop=None):
    """Run one algorithm once and return the result as a flat dictionary."""
    result = run_algorithm(algorithm, inst, params, seed, should_stop=should_stop)
    budget = (params or {}).get("budget") or result.evaluations
    row = {
        "instance": inst.name, "teams": inst.n, "algorithm": algorithm,
        "setting": setting, "seed": seed, "f": result.f,
        "feasible": 1 if result.feasible else 0,
        "evaluations": int(round(result.evaluations)),
        "generations": result.generations, "time_s": result.time_s,
        "cpu_s": result.cpu_s, "stopped": result.stopped,
    }
    reached = result.evaluations_to_feasible(inst.weights["W"])
    row["evals_to_feasible"] = "" if reached is None else int(round(reached))
    row.update(result.counts)
    row["curve"] = [result.best_at(budget * (k + 1) / CHECKPOINTS)
                    for k in range(CHECKPOINTS)]
    row["curve_x"] = [budget * (k + 1) / CHECKPOINTS for k in range(CHECKPOINTS)]
    return row


def _job(args):
    """Worker for the process pool (the instance is rebuilt from its dictionary)."""
    data, algorithm, params, seed, setting = args
    return run_row(Instance.from_dict(data), algorithm, params, seed, setting)


def run_jobs(jobs, workers=1):
    """Run a list of (inst, algorithm, params, seed, setting) jobs, in order."""
    packed = [(inst.to_dict(), alg, params, seed, setting)
              for inst, alg, params, seed, setting in jobs]
    if workers <= 1:
        return [_job(job) for job in packed]
    with Pool(workers) as pool:
        return pool.map(_job, packed, chunksize=1)


def summarise(rows):
    """Statistics of a list of runs of ONE algorithm on ONE instance."""
    stats = summary([r["f"] for r in rows])
    stats["soft_mean"] = sum(r["soft"] for r in rows) / len(rows)
    stats["hard_mean"] = sum(r["hard"] for r in rows) / len(rows)
    stats["success"] = 100.0 * sum(r["feasible"] for r in rows) / len(rows)
    times = summary([r["time_s"] for r in rows])
    stats["time_mean"], stats["time_std"] = times["mean"], times["std"]
    stats["generations"] = sum(r["generations"] for r in rows) / len(rows)
    return stats


def mean_curve(rows):
    """Average convergence curve of several runs: (evaluations, mean best f)."""
    xs = rows[0]["curve_x"]
    ys = [sum(r["curve"][k] for r in rows) / len(rows) for k in range(len(xs))]
    return xs, ys


def compare_algorithms(inst, algorithms, runs, base_seed, params_by_alg,
                       on_run=None, should_stop=None):
    """Run every algorithm ``runs`` times (the greedy baseline once).

    The seeds are base_seed, base_seed + 1, ... and every algorithm gets the
    same seeds and the same instance.  on_run(done, total, row) is called
    after each run.  Returns a dict with the rows, the summary per algorithm
    and the rank-sum test for every pair of randomised algorithms.
    """
    plan = []
    for name in algorithms:
        count = 1 if name == "Greedy" else runs
        plan += [(name, base_seed + k) for k in range(count)]
    rows = []
    for done, (name, seed) in enumerate(plan, 1):
        if should_stop and should_stop():
            break
        row = run_row(inst, name, params_by_alg.get(name), seed,
                      should_stop=should_stop)
        if row["stopped"]:
            break
        rows.append(row)
        if on_run:
            on_run(done, len(plan), row)
    by_alg = {name: [r for r in rows if r["algorithm"] == name] for name in algorithms}
    by_alg = {name: group for name, group in by_alg.items() if group}
    tests = []
    names = [name for name in by_alg if len(by_alg[name]) > 1]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            u, z, p = rank_sum_test([r["f"] for r in by_alg[names[a]]],
                                    [r["f"] for r in by_alg[names[b]]])
            tests.append((names[a], names[b], u, z, p))
    return {
        "rows": rows,
        "summary": {name: summarise(group) for name, group in by_alg.items()},
        "curves": {name: mean_curve(group) for name, group in by_alg.items()},
        "tests": tests,
        "complete": len(rows) == len(plan),
    }


def write_runs_csv(rows, path, extra_fields=()):
    """Write one line per run.  No timing columns, see the module docstring."""
    fields = RUN_FIELDS + list(extra_fields)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_times_csv(rows, path):
    """Write the wall-clock time of every run (changes from run to run)."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "teams", "algorithm", "setting", "seed",
                         "time_s", "cpu_s"])
        for r in rows:
            writer.writerow([r["instance"], r["teams"], r["algorithm"], r["setting"],
                             r["seed"], "%.4f" % r["time_s"], "%.4f" % r["cpu_s"]])


def write_summary_csv(result, path):
    """Write the summary table of compare_algorithms() to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["algorithm", "runs", "mean_f", "median_f", "std_f", "best_f",
                         "worst_f", "success_rate_percent", "mean_time_s",
                         "std_time_s", "mean_generations"])
        for name, s in result["summary"].items():
            writer.writerow([name, s["count"], "%.2f" % s["mean"], "%.1f" % s["median"],
                             "%.2f" % s["std"], s["best"], s["worst"],
                             "%.1f" % s["success"], "%.4f" % s["time_mean"],
                             "%.4f" % s["time_std"], "%.1f" % s["generations"]])
        for a, b, u, z, p in result["tests"]:
            writer.writerow([])
            writer.writerow(["rank-sum test %s vs %s" % (a, b), "U=%.1f" % u,
                             "z=%.3f" % z, "p=%.3g" % p])


def measure_memory(inst, algorithm, params, seed):
    """Peak memory in MB of one run (Python objects, measured with tracemalloc).

    The instance tables are built again inside the measurement, so the value
    covers everything the run needs: the instance, the population, the
    counters of the local search and the convergence history.  The run is
    slower while tracemalloc is on, so memory is measured in its own runs and
    never together with the time.
    """
    data = inst.to_dict()
    tracemalloc.start()
    run_algorithm(algorithm, Instance.from_dict(data), params, seed)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024.0 * 1024.0)


def _memory_job(args):
    """Worker for the memory measurements."""
    data, algorithm, params, seed = args
    return measure_memory(Instance.from_dict(data), algorithm, params, seed)


def time_evaluations(inst, repeats=200, seed=1):
    """Average time in microseconds of one full and one incremental evaluation."""
    import random
    rng = random.Random(seed)
    chromosome = random_chromosome(inst, rng)
    start = time.perf_counter()
    for _ in range(repeats):
        evaluate(inst, chromosome)
    full = (time.perf_counter() - start) / repeats
    state = State(inst, chromosome)
    moves = [(rng.randrange(inst.G), rng.randrange(inst.m)) for _ in range(repeats * 5)]
    start = time.perf_counter()
    for g, slot in moves:
        state.move_value(g, slot)
    partial = (time.perf_counter() - start) / len(moves)
    return full * 1e6, partial * 1e6


# ----------------------------------------------------------------------
# The experiments of the report
# ----------------------------------------------------------------------
STUDY_SIZES = (8, 12, 16)                    # main problem sizes
SCALING_SIZES = (4, 8, 12, 16, 20, 24, 32)   # sizes of the scalability experiment
MEMORY_SIZES = (4, 8, 12, 16, 20)            # tracemalloc makes a run 15 to 30 times slower
STUDY_BUDGET = 60000                         # fitness evaluations per run
LONG_BUDGET = 300000                         # budget of the long runs
INSTANCE_SEED = 1
ALL_STAGES = ("main", "scaling", "memory", "param", "strict", "phase1", "long",
              "evaltime")


def study_instance(n):
    """The generated instance with n teams that all experiments use."""
    inst = generate_instance(n, seed=INSTANCE_SEED)
    inst.name = "league%02d" % n
    return inst


def param_settings(G):
    """Settings of the parameter study: one parameter is changed at a time."""
    settings = [("GA", "base", {}), ("MA", "base", {})]
    for alg in ("GA", "MA"):
        for P in (4, 6, 12, 16, 32) + ((64,) if alg == "GA" else ()):
            settings.append((alg, "P=%d" % P, {"pop_size": P}))
    for factor in (0.5, 2.0, 4.0):
        settings.append(("GA", "pm=%g/G" % factor, {"mutation_rate": factor / G}))
    for pc in (0.6, 1.0):
        settings.append(("GA", "pc=%g" % pc, {"crossover_rate": pc}))
    for rate in (0.25, 0.5):
        settings.append(("MA", "pLS=%g" % rate, {"ls_rate": rate}))
    for steps in (2, 5, 20, 40):
        settings.append(("MA", "L=%d" % steps, {"ls_steps": steps}))
    for sample in (1, 4, 16):
        settings.append(("MA", "q=%d" % sample, {"ls_sample": sample}))
    return settings


def run_study(out_dir, inst_dir, workers=2, runs=30, stages=ALL_STAGES, log=print):
    """Run the experiments of the report and write the CSV files to out_dir.

    main      Greedy, GA and MA on 8, 12 and 16 teams, `runs` runs (seeds 1..runs)
    scaling   4, 20, 24 and 32 teams, 10 runs (8, 12 and 16 come from main)
    memory    peak memory of one run for 4 to 20 teams and every algorithm
    param     parameter study on 12 teams, 10 runs (seeds 101..110)
    strict    MA with one full evaluation charged per tried slot, 10 runs
    phase1    the parameter values we started with (population 50; MA with
              pLS = 0.2, L = 3 and one evaluation per tried slot), 10 runs
    long      GA and MA on 16 teams with five times the budget, 5 runs
    evaltime  time of one full and one incremental evaluation for 4..32 teams
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(inst_dir, exist_ok=True)
    budget = {"budget": STUDY_BUDGET}
    instances = {n: study_instance(n) for n in sorted(set(STUDY_SIZES + SCALING_SIZES))}
    for inst in instances.values():
        save_instance(inst, os.path.join(inst_dir, inst.name + ".json"))
    seeds = list(range(1, runs + 1))

    def save(rows, name, curves=False):
        """Write the runs, the times and (if wanted) the mean curves of one stage."""
        write_runs_csv(rows, os.path.join(out_dir, name + "_runs.csv"))
        write_times_csv(rows, os.path.join(out_dir, name + "_times.csv"))
        if curves:
            _write_curves(rows, os.path.join(out_dir, name + "_curves.csv"))

    if "main" in stages:
        log("main comparison")
        jobs = []
        for n in STUDY_SIZES:
            jobs.append((instances[n], "Greedy", {}, 0, "default"))
            for alg in ("GA", "MA"):
                jobs += [(instances[n], alg, budget, s, "default") for s in seeds]
        save(run_jobs(jobs, workers), "main", curves=True)

    if "scaling" in stages:
        log("scalability")
        jobs = []
        for n in SCALING_SIZES:
            if n in STUDY_SIZES:
                continue
            jobs.append((instances[n], "Greedy", {}, 0, "default"))
            for alg in ("GA", "MA"):
                jobs += [(instances[n], alg, budget, s, "default") for s in seeds[:10]]
        save(run_jobs(jobs, workers), "scaling")

    if "memory" in stages:
        log("peak memory")
        jobs = [(instances[n].to_dict(), alg, {} if alg == "Greedy" else budget,
                 0 if alg == "Greedy" else 1)
                for n in MEMORY_SIZES for alg in ("Greedy", "GA", "MA")]
        if workers > 1:
            with Pool(workers) as pool:
                peaks = pool.map(_memory_job, jobs, chunksize=1)
        else:
            peaks = [_memory_job(job) for job in jobs]
        with open(os.path.join(out_dir, "memory.csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["teams", "algorithm", "seed", "peak_mb"])
            for (data, alg, _, s), peak in zip(jobs, peaks):
                writer.writerow([len(data["teams"]), alg, s, "%.4f" % peak])

    if "param" in stages:
        log("parameter study")
        inst = instances[12]
        jobs = [(inst, alg, dict(budget, **change), s, label)
                for alg, label, change in param_settings(inst.G)
                for s in range(101, 111)]
        save(run_jobs(jobs, workers), "param")

    if "strict" in stages:
        log("strict budget accounting")
        jobs = [(instances[n], "MA", dict(budget, ls_cost="full"), s, "ls_cost=full")
                for n in STUDY_SIZES for s in seeds[:10]]
        save(run_jobs(jobs, workers), "strict")

    if "phase1" in stages:
        log("first design")
        first_ga = dict(budget, pop_size=50)
        first_ma = dict(budget, pop_size=50, ls_rate=0.2, ls_steps=3, ls_cost="full")
        jobs = []
        for n in STUDY_SIZES:
            jobs += [(instances[n], "GA", first_ga, s, "first design") for s in seeds[:10]]
            jobs += [(instances[n], "MA", first_ma, s, "first design") for s in seeds[:10]]
        save(run_jobs(jobs, workers), "phase1")

    if "long" in stages:
        log("long runs")
        jobs = [(instances[16], alg, {"budget": LONG_BUDGET}, s, "budget=%d" % LONG_BUDGET)
                for alg in ("GA", "MA") for s in seeds[:5]]
        save(run_jobs(jobs, workers), "long", curves=True)

    if "evaltime" in stages:
        log("time of one evaluation")
        with open(os.path.join(out_dir, "eval_time.csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["teams", "games", "slots", "full_eval_us", "partial_eval_us"])
            for n in (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32):
                inst = instances.get(n) or study_instance(n)
                best = min(time_evaluations(inst) for _ in range(5))
                partial = min(time_evaluations(inst)[1] for _ in range(5))
                writer.writerow([n, inst.G, inst.m, "%.1f" % best[0], "%.1f" % partial])
    log("done, results are in %s" % out_dir)


def _write_curves(rows, path):
    """Mean convergence curve per instance and algorithm."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["teams", "algorithm", "evaluations", "mean_best_f",
                         "median_best_f"])
        keys = sorted({(r["teams"], r["algorithm"]) for r in rows})
        for teams, alg in keys:
            group = [r for r in rows if r["teams"] == teams and r["algorithm"] == alg]
            xs, ys = mean_curve(group)
            for k, (x, y) in enumerate(zip(xs, ys)):
                mid = median([r["curve"][k] for r in group])
                writer.writerow([teams, alg, int(x), "%.2f" % y, "%.1f" % mid])
