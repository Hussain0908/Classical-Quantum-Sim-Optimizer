"""Paired log-runtime ratios and distribution-free median intervals."""

from itertools import combinations
from functools import lru_cache
import math
from statistics import median

from scripts.benchmark_data import BACKENDS


@lru_cache(maxsize=2048)
def interval_rank(n, alpha):
    tail, rank = 0, 0
    for k in range(1, (n + 1) // 2 + 1):
        tail += math.comb(n, k - 1)
        if tail / (2 ** n) > alpha / 2:
            break
        rank = k
    return rank


def median_interval(values, alpha):
    """Two-sided sign-test interval; None if the sample cannot bound both tails."""
    ordered = sorted(values)
    n = len(ordered)
    rank = interval_rank(n, alpha)
    return [ordered[rank - 1], ordered[n - rank]] if rank else None


def estimate(values, alpha):
    return dict(n=len(values), median=median(values) if values else None,
                confidence_interval=median_interval(values, alpha))


EXCLUSIONS = frozenset(('ineligible', 'resource_exceeded', 'memory_error', 'memory_cap_exceeded'))


def compare(rounds, policy):
    """Only successful, matched observations count; ambiguous outcomes stay unresolved."""
    looks = policy['max_rounds'] - policy['min_rounds'] + 1
    # Four marginal runtime medians and six contrasts, at every scheduled look.
    alpha = (1 - policy['confidence']) / (10 * looks)
    margin = math.log1p(policy['tie_margin'])
    matched = [{row['backend']: row for row in block} for block in rounds
               if len(block) == len(BACKENDS) and {r['backend'] for r in block} == set(BACKENDS)]
    statuses = {b: {block[b]['status'] for block in matched} for b in BACKENDS}
    timings = {b: estimate([block[b]['call_seconds'] for block in matched
                            if block[b]['status'] == 'ok'], alpha) for b in BACKENDS}
    candidates = [b for b in BACKENDS if statuses[b] == {'ok'}]
    excluded = {b: next(iter(statuses[b])) for b in BACKENDS
                if len(statuses[b]) == 1 and statuses[b] <= EXCLUSIONS}
    blockers = sorted(set(BACKENDS) - set(candidates) - excluded.keys())
    pairs = []
    faster, equivalent = set(), set()
    for a, b in combinations(BACKENDS, 2):
        values = [math.log(block[a]['call_seconds']) - math.log(block[b]['call_seconds'])
                  for block in matched if block[a]['status'] == block[b]['status'] == 'ok']
        stats = estimate(values, alpha)
        interval = stats['confidence_interval']
        relation = 'uncertain'
        if interval is not None:
            low, high = interval
            if high < -margin:
                faster.add((a, b))
                relation = 'left_faster'
            elif low > margin:
                faster.add((b, a))
                relation = 'right_faster'
            elif low >= -margin and high <= margin:
                equivalent.add(frozenset((a, b)))
                relation = 'equivalent'
        pairs.append(dict(left=a, right=b, log_runtime_ratio=stats, relation=relation))

    decision = dict(label='uncertain', winner=None, tied=[], reason='insufficient_evidence')
    if len(matched) < policy['min_rounds']:
        decision['reason'] = 'minimum_rounds_not_reached'
    elif blockers:
        decision['reason'] = 'unresolved_backend_outcomes'
    elif not candidates:
        decision['reason'] = 'no_feasible_backend'
    elif len(candidates) == 1:
        decision.update(label='winner', winner=candidates[0], reason='only_feasible_backend')
    else:
        for size in range(1, len(candidates) + 1):
            for group in combinations(candidates, size):
                if (all(frozenset(pair) in equivalent for pair in combinations(group, 2))
                        and all((a, b) in faster for a in group for b in candidates if b not in group)):
                    if size == 1:
                        decision.update(label='winner', winner=group[0], reason='paired_runtime_evidence')
                    else:
                        decision.update(label='tied', tied=list(group), reason='paired_equivalence_evidence')
                    break
            if decision['label'] != 'uncertain':
                break
    return dict(**decision, rounds=len(matched), per_interval_confidence=1-alpha,
                excluded_backends=excluded, unresolved_backends=blockers, backend_timings=timings,
                pairwise=pairs)


def stopping_reason(summary, policy):
    if summary['rounds'] < policy['min_rounds']:
        return None
    if policy['min_rounds'] == policy['max_rounds']:
        return 'fixed_rounds_complete'
    if summary['label'] != 'uncertain':
        return 'decision_supported'
    if summary['rounds'] >= policy['max_rounds']:
        return 'maximum_rounds_reached'
    return None
