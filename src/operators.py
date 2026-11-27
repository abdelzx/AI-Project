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


def uniform_crossover(parent1, parent2, rng):
    """Uniform crossover: every gene comes from one of the parents with p = 1/2.

    One call of getrandbits gives all the coin flips at once, which is faster
    than one random number per gene.
    """
    bits = rng.getrandbits(len(parent1))
    child = []
    for a, b in zip(parent1, parent2):
        child.append(a if bits & 1 else b)
        bits >>= 1
    return child


def mutate(inst, child, rng, rate):
    """Mutate every gene with probability ``rate``.  Returns the number of changes.

    Two moves are used with equal probability:
      move  the game gets another random open slot of its venue;
      swap  the game exchanges its slot with another random game.  The swap is
            only done if both venues are open in the exchanged slots, otherwise
            a move is done instead, so H3 stays satisfied.
    """
    changed = 0
    G = inst.G
    for g in range(G):
        if rng.random() >= rate:
            continue
        changed += 1
        if rng.random() < 0.5:
            h = rng.randrange(G)
            a, b = child[g], child[h]
            if (h != g and inst.available[inst.game_venue[g]][b]
                    and inst.available[inst.game_venue[h]][a]):
                child[g], child[h] = b, a
                continue
        options = inst.avail_slots[g]
        child[g] = options[rng.randrange(len(options))]
    return changed
