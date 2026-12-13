"""The only permitted intervention is an ascending permutation in U0 position space."""

ARMS = ("S", "N", "Sprime", "Nprime")
SEEDS = (157, 887, 2357, 6101, 12203)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def reorder(positions, labeled, pool):
    require(len(labeled) == 333 and len(pool) == 2997 and len(set(labeled) | set(pool)) == 3330,
            "not the original split")
    require(len(positions) == len(set(positions)) == 32 and
            all(type(j) is int and 0 <= j < len(pool) for j in positions), "not 32 unique U0 positions")
    batch = sorted(positions)
    old = [pool[j] for j in positions]
    selected = [pool[j] for j in batch]
    next_l = list(labeled) + selected
    next_u = [row for j, row in enumerate(pool) if j not in set(batch)]
    require(set(old) == set(selected) and (len(next_l), len(next_u)) == (365, 2965),
            "selection support changed")
    moved = sum(x != y for x,y in zip(old, selected))
    return batch, selected, next_l, next_u, moved
