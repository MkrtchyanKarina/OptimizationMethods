"""Два независимых способа минимизации одной функции."""
from math import sqrt


def lagrange(problem, mode, tolerance, limit):
    """Границы кусков и кандидаты из условия стационарности."""
    lo, hi = problem.min_order, problem.capacity
    weights = problem.weights(mode)
    cuts = sorted({lo, hi} | {hi - x for x, _ in weights if lo < hi - x < hi})
    candidates = set(cuts)
    for left, right in zip(cuts, cuts[1:]):
        active = sum(w for x, w in weights if hi - x <= left)
        slope = problem.holding / 2 + problem.shortage * active
        if slope > 0:
            q = sqrt(problem.setup / slope)
            if left < q < right:
                candidates.add(q)
    q = min(candidates, key=lambda x: (problem.cost(x, mode), x))
    return q, len(candidates), 0.0, 'optimal'


def broken_lines(problem, mode, tolerance, limit):
    """Метод ломаных Пиявского–Шуберта с оценкой зазора по критерию."""
    from heapq import heappop, heappush

    lo, hi = problem.min_order, problem.capacity
    f = lambda q: problem.cost(q, mode)
    if lo == hi:
        return lo, 1, 0.0, 'optimal'
    lipschitz = problem.setup / lo**2 + problem.holding / 2 + problem.shortage
    heap = []

    def add(a, fa, b, fb):
        lower = (fa + fb - lipschitz * (b - a)) / 2
        x = a + ((b - a) + (fa - fb) / lipschitz) / 2
        heappush(heap, (min(lower, fa, fb), x, a, fa, b, fb))

    fa, fb = f(lo), f(hi)
    best, q = min((fa, lo), (fb, hi))
    add(lo, fa, hi, fb)
    for steps in range(limit + 1):
        lower, x, a, fa, b, fb = heap[0]
        gap = max(0.0, best - lower)
        if gap <= tolerance:
            return q, steps + 2, gap, 'tolerance_met'
        if steps == limit or not a < x < b:
            return q, steps + 2, gap, 'limit' if steps == limit else 'precision'
        heappop(heap)
        fx = f(x)
        best, q = min((best, q), (fx, x))
        add(a, fa, x, fx)
        add(x, fx, b, fb)


METHODS = {'lagrange': lagrange, 'broken-lines': broken_lines}
