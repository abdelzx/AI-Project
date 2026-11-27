"""Genetic operators shared by the genetic and the memetic algorithm.

Chromosome: list of length G, gene g = time slot of game g.  Every gene is
always taken from the open slots of the venue of its game, so constraint H3
(venue availability) can never be violated by these operators.
"""


def random_chromosome(inst, rng):
    """A random schedule: every game gets a random open slot of its venue."""
    return [options[rng.randrange(len(options))] for options in inst.avail_slots]


def tournament(population, rng, size=2):
    """Tournament selection: the best of ``size`` random individuals.

    population is a list of (f, chromosome) pairs; smaller f is better.
    """
    best = population[rng.randrange(len(population))]
    for _ in range(size - 1):
        other = population[rng.randrange(len(population))]
        if other[0] < best[0]:
            best = other
    return best
