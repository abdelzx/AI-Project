"""Entry point of the tournament scheduling tool.

    python main.py                 start the graphical user interface
    python main.py <command> ...   use the command line (see --help)

Commands
    generate    create a random instance file
    solve       build schedules with Greedy, GA and MA and print f of each
    check       count the violations of a schedule file
    show        print a schedule per venue and per team
    compare     repeated runs of all algorithms with statistics and a box plot
    experiment  vary one parameter (for example the population size)
    study       run every experiment of our report
    figures     draw the figures of the report from the result files
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments import ALL_STAGES
from fitness import CONSTRAINT_TEXT, HARD_KEYS, SOFT_KEYS, describe_violations, evaluate
from instance import InstanceError, generate_instance, load_instance, save_instance
from schedule_io import (ScheduleError, calendar_text, load_schedule,
                         save_schedule_csv, save_schedule_json, team_text)
from solver import FULL_NAMES, run_algorithm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def print_counts(inst, counts, f):
    """Print the violation counts of a schedule as a small table."""
    for key in HARD_KEYS + SOFT_KEYS:
        print("  %-36s %5d" % (CONSTRAINT_TEXT[key], counts[key]))
    print("  hard violations: %d   soft penalty: %d   f = %d"
          % (counts["hard"], counts["soft"], f))


def budget_params(args):
    """Parameters given on the command line (only the ones that were set)."""
    params = {}
    for name in ("budget", "pop_size", "crossover_rate", "mutation_rate", "elite",
                 "ls_rate", "ls_steps", "ls_sample", "ls_cost"):
        value = getattr(args, name, None)
        if value is not None:
            params[name] = value
    return params


def params_for(algorithm, params):
    """Drop the local search parameters for the GA and everything for Greedy."""
    if algorithm == "Greedy":
        return {}
    if algorithm == "GA":
        return {k: v for k, v in params.items() if not k.startswith("ls_")}
    return dict(params)


def cmd_generate(args):
    """Command "generate": write a random instance file."""
    inst = generate_instance(args.teams, args.venues, args.days,
                             args.availability / 100.0, args.seed)
    save_instance(inst, args.out)
    print(inst.summary())
    print("Instance written to %s" % args.out)


def cmd_solve(args):
    """Command "solve": one schedule per algorithm, saved and printed."""
    inst = load_instance(args.instance)
    os.makedirs(args.out, exist_ok=True)
    print(inst.summary())
    params = budget_params(args)
    for name in args.algorithms:
        result = run_algorithm(name, inst, params_for(name, params), args.seed)
        base = os.path.join(args.out, "%s_%s" % (inst.name, name.lower()))
        save_schedule_csv(inst, result.slots, base + ".csv")
        info = {"algorithm": name, "seed": args.seed, "f": result.f,
                "time_s": round(result.time_s, 4),
                "evaluations": int(round(result.evaluations)),
                "generations": result.generations}
        info.update(result.counts)
        save_schedule_json(inst, result.slots, base + ".json", info)
        print("%-18s f = %-8d hard = %-3d soft = %-6d evaluations = %-7d time = %.2f s  -> %s.csv"
              % (FULL_NAMES[name], result.f, result.counts["hard"], result.counts["soft"],
                 round(result.evaluations), result.time_s, base))


def cmd_check(args):
    """Command "check": violation counts and f of a schedule file."""
    inst = load_instance(args.instance)
    slots = load_schedule(inst, args.schedule)
    f, counts = evaluate(inst, slots, detail=True)
    print("Schedule %s for instance %s" % (args.schedule, inst.name))
    print_counts(inst, counts, f)
    if args.list:
        for line in describe_violations(inst, slots, limit=10000):
            print("  " + line)


def cmd_show(args):
    """Command "show": the schedule per venue and per team."""
    inst = load_instance(args.instance)
    slots = load_schedule(inst, args.schedule)
    if args.team:
        if args.team not in inst.team_names:
            raise InstanceError("Unknown team '%s'. Teams: %s"
                                % (args.team, ", ".join(inst.team_names)))
        print(team_text(inst, slots, inst.team_names.index(args.team)))
        return
    print(calendar_text(inst, slots))
    print()
    for team in range(inst.n):
        print(team_text(inst, slots, team))
        print()


def cmd_compare(args):
    """Command "compare": repeated runs, statistics, test, figures and log."""
    import plots
    from experiments import (compare_algorithms, write_runs_csv, write_summary_csv,
                             write_times_csv)
    inst = load_instance(args.instance)
    os.makedirs(args.out, exist_ok=True)
    params = budget_params(args)
    by_alg = {name: params_for(name, params) for name in args.algorithms}
    log_path = os.path.join(args.out, "compare_log.txt")
    with open(log_path, "w", encoding="utf-8") as log:
        def on_run(done, total, row):
            """Write one line per finished run to the log (and to the screen)."""
            line = ("%s seed %d: f = %d, hard = %d, evaluations = %d"
                    % (row["algorithm"], row["seed"], row["f"], row["hard"],
                       row["evaluations"]))
            log.write(line + "\n")
            if not args.quiet:
                print("[%d/%d] %s" % (done, total, line))
        result = compare_algorithms(inst, args.algorithms, args.runs, args.seed,
                                    by_alg, on_run)
    print("\n%-8s %5s %10s %10s %9s %8s %8s %9s %10s" % (
        "", "runs", "mean f", "median f", "std", "best", "worst", "success%", "time (s)"))
    for name, s in result["summary"].items():
        print("%-8s %5d %10.1f %10.1f %9.1f %8d %8d %9.0f %10.3f" % (
            name, s["count"], s["mean"], s["median"], s["std"], s["best"], s["worst"],
            s["success"], s["time_mean"]))
    for a, b, u, z, p in result["tests"]:
        print("Wilcoxon rank-sum test %s vs %s: U = %.1f, z = %.2f, p = %.3g" % (a, b, u, z, p))
    write_summary_csv(result, os.path.join(args.out, "compare_summary.csv"))
    write_runs_csv(result["rows"], os.path.join(args.out, "compare_runs.csv"))
    write_times_csv(result["rows"], os.path.join(args.out, "compare_times.csv"))
    samples = {name: [r["f"] for r in result["rows"] if r["algorithm"] == name]
               for name in result["summary"]}
    plots.save_figure(plots.boxplot_figure(samples, "Final f, %s" % inst.name),
                      os.path.join(args.out, "compare_boxplot.png"))
    curves = {name: (([xs[-1]], [ys[-1]]) if name == "Greedy" else (xs, ys))
              for name, (xs, ys) in result["curves"].items()}
    plots.save_figure(plots.convergence_figure(curves, "Mean best f, %s" % inst.name),
                      os.path.join(args.out, "compare_convergence.png"))
    print("Files written to %s (summary, runs, times, log, box plot, convergence)" % args.out)


def cmd_experiment(args):
    """Command "experiment": repeated runs while one parameter changes."""
    import plots
    from experiments import mean_curve, run_jobs, summarise, write_runs_csv, write_times_csv
    inst = load_instance(args.instance)
    os.makedirs(args.out, exist_ok=True)
    base = params_for(args.algorithm, budget_params(args))
    integer = args.param in ("pop_size", "elite", "ls_steps", "ls_sample", "budget")
    jobs = []
    for value in args.values:
        value = int(value) if integer else float(value)
        label = "%s=%g" % (args.param, value)
        jobs += [(inst, args.algorithm, dict(base, **{args.param: value}), args.seed + k, label)
                 for k in range(args.runs)]
    rows = run_jobs(jobs, args.workers)
    write_runs_csv(rows, os.path.join(args.out, "experiment_runs.csv"))
    write_times_csv(rows, os.path.join(args.out, "experiment_times.csv"))
    fig_curves = {}
    print("%-22s %5s %10s %9s %8s %8s" % ("setting", "runs", "mean f", "std", "best", "worst"))
    for label in dict.fromkeys(r["setting"] for r in rows):
        group = [r for r in rows if r["setting"] == label]
        s = summarise(group)
        print("%-22s %5d %10.1f %9.1f %8d %8d" % (label, s["count"], s["mean"], s["std"],
                                                    s["best"], s["worst"]))
        fig_curves[label] = mean_curve(group)
    fig = plots.convergence_figure(fig_curves, "%s on %s" % (args.algorithm, inst.name))
    plots.save_figure(fig, os.path.join(args.out, "experiment_convergence.png"))
    print("Files written to %s" % args.out)


def cmd_study(args):
    """Command "study": every experiment of the report."""
    from experiments import run_study
    run_study(args.out, os.path.join(ROOT, "data", "instances"), args.workers, args.runs,
              args.stages)


def cmd_figures(args):
    """Command "figures": draw the figures of the report."""
    from report_figures import make_all
    make_all(args.results, args.out)
    print("Figures written to %s" % args.out)


def build_parser():
    """Command line definition."""
    parser = argparse.ArgumentParser(
        description="Sports tournament scheduling with a genetic and a memetic "
                    "algorithm. Without a command the GUI starts.")
    sub = parser.add_subparsers(dest="command")

    def add_params(p):
        """Add the options that are shared by solve, compare and experiment."""
        p.add_argument("--budget", type=int, help="fitness evaluations per run (default 60000)")
        p.add_argument("--pop-size", dest="pop_size", type=int)
        p.add_argument("--crossover-rate", dest="crossover_rate", type=float)
        p.add_argument("--mutation-rate", dest="mutation_rate", type=float)
        p.add_argument("--elite", type=int)
        p.add_argument("--ls-rate", dest="ls_rate", type=float)
        p.add_argument("--ls-steps", dest="ls_steps", type=int)
        p.add_argument("--ls-sample", dest="ls_sample", type=int)
        p.add_argument("--ls-cost", dest="ls_cost", choices=("partial", "full"))
        p.add_argument("--seed", type=int, default=1)

    p = sub.add_parser("generate", help="create a random instance file")
    p.add_argument("--teams", type=int, required=True)
    p.add_argument("--venues", type=int)
    p.add_argument("--days", type=int)
    p.add_argument("--availability", type=float, default=50.0, help="percent, default 50")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("solve", help="build schedules and print f of each")
    p.add_argument("instance")
    p.add_argument("--algorithms", nargs="+", default=["Greedy", "GA", "MA"],
                   choices=["Greedy", "GA", "MA"])
    p.add_argument("--out", default="schedules")
    add_params(p)
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("check", help="count the violations of a schedule file")
    p.add_argument("instance")
    p.add_argument("schedule")
    p.add_argument("--list", action="store_true", help="also list every violation")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("show", help="print a schedule per venue and per team")
    p.add_argument("instance")
    p.add_argument("schedule")
    p.add_argument("--team", help="only the table of this team, for example \"Team A\"")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", help="repeated runs with statistics and a box plot")
    p.add_argument("instance")
    p.add_argument("--algorithms", nargs="+", default=["Greedy", "GA", "MA"],
                   choices=["Greedy", "GA", "MA"])
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--out", default="compare_out")
    p.add_argument("--quiet", action="store_true")
    add_params(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("experiment", help="vary one parameter")
    p.add_argument("instance")
    p.add_argument("--algorithm", default="GA", choices=["GA", "MA"])
    p.add_argument("--param", required=True,
                   choices=["pop_size", "crossover_rate", "mutation_rate", "elite",
                            "ls_rate", "ls_steps", "ls_sample", "budget"])
    p.add_argument("--values", nargs="+", required=True)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="experiment_out")
    add_params(p)
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("study", help="run every experiment of the report")
    p.add_argument("--out", default=os.path.join(ROOT, "data", "results"))
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stages", nargs="+", default=list(ALL_STAGES), choices=ALL_STAGES,
                   help="parts of the study to run (default: all)")
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("figures", help="draw the figures of the report")
    p.add_argument("--results", default=os.path.join(ROOT, "data", "results"))
    p.add_argument("--out", default="figures")
    p.set_defaults(func=cmd_figures)
    return parser


def main(argv=None):
    """Start the GUI, or run a command when one is given."""
    args = build_parser().parse_args(argv)
    if args.command is None:
        try:
            from gui import launch
        except ImportError as err:
            print("The GUI needs PyQt6 and matplotlib (pip install -r requirements.txt).")
            print("Details: %s" % err)
            return 1
        return launch()
    try:
        args.func(args)
    except (InstanceError, ScheduleError, ValueError, OSError) as err:
        print("Error: %s" % err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
