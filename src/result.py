"""Container for the outcome of one run of an algorithm."""

from fitness import evaluate


class RunResult:
    """Everything that is reported about one run.

    algorithm    "Greedy", "GA" or "MA"
    slots        best schedule found (slot of every game)
    f            objective value of that schedule
    counts       violation counts (h1..h3, s1..s5, hard, soft)
    evaluations  number of fitness evaluations used
    generations  number of generations (0 for the greedy baseline)
    time_s       wall-clock time of the run in seconds
    cpu_s        processor time of the run in seconds
    history      list of (evaluations, best f so far), one entry per generation
    params       parameter values of the run
    seed         random seed of the run
    stopped      True when the user stopped the run before the budget was used
    """

    def __init__(self, algorithm, inst, slots, evaluations, generations, time_s,
                 history, params, seed, stopped=False, cpu_s=None):
        """Store the run and compute f and the violation counts of its schedule."""
        self.algorithm = algorithm
        self.slots = list(slots)
        self.f, self.counts = evaluate(inst, self.slots, detail=True)
        self.evaluations = evaluations
        self.generations = generations
        self.time_s = time_s
        self.cpu_s = time_s if cpu_s is None else cpu_s
        self.history = history
        self.params = dict(params)
        self.seed = seed
        self.stopped = stopped

    @property
    def feasible(self):
        """True when no hard constraint is violated."""
        return self.counts["hard"] == 0

    def best_at(self, evaluations):
        """Best f that the run had reached after the given number of evaluations."""
        best = None
        for used, value in self.history:
            if used > evaluations:
                break
            best = value
        return best if best is not None else self.history[0][1]

    def evaluations_to_feasible(self, hard_weight):
        """Evaluations used when the best schedule first had no hard violation.

        Returns None if the run never reached a feasible schedule.
        """
        for used, value in self.history:
            if value < hard_weight:
                return used
        return None
