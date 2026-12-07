"""Derive reproducible summaries from the benchmark attempt journal."""

from collections import Counter, defaultdict

from scripts.benchmark_data import BACKENDS, PHASES
from scripts.benchmark_stats import compare, estimate, stopping_reason


METRICS = {
    'steady': ('call_seconds',),
    'cold': ('startup_seconds', 'setup_seconds', 'pre_first_call_seconds', 'first_call_seconds'),
    'resource': ('peak_rss_bytes', 'cpu_seconds', 'mean_cpu_cores', 'cgroup_peak_bytes',
                 'host_energy_joules', 'host_average_watts'),
}


def build_report(config, rows, ignored_tail_bytes=0):
    indexed = defaultdict(list)
    for row in rows:
        indexed[row['circuit']].append(row)
    policy = config['settings']['repetition']
    circuits = {}
    for path in sorted(config['circuits']):
        groups = defaultdict(list)
        blocks = defaultdict(list)
        for row in indexed[path]:
            groups[row['phase'], row['backend']].append(row)
            if row['phase'] == 'steady':
                blocks[row['round']].append(row)
        summary = compare([blocks[n] for n in sorted(blocks)], policy)
        if any(len(block) != len(BACKENDS) for block in blocks.values()):
            summary.update(label='uncertain', winner=None, tied=[], reason='partial_round')
            stop = None
        else:
            stop = stopping_reason(summary, policy)
        for phase in PHASES:
            for backend in BACKENDS:
                observed = groups[phase, backend]
                failures = Counter(row['status'] for row in observed)
                successful = [row for row in observed if row['status'] == 'ok']
                metrics = {}
                for field in METRICS[phase]:
                    values = [row[field] for row in successful if row.get(field) is not None]
                    if phase == 'steady':
                        metrics[field] = summary['backend_timings'][backend]
                    else:
                        metrics[field] = estimate(values, 1 - policy['confidence'])
                groups[phase, backend] = dict(status_counts=dict(sorted(failures.items())),
                                              successful_metrics=metrics)
        measured_tradeoffs = {}
        for backend in BACKENDS:
            timing = summary['backend_timings'][backend]['median']
            resources = groups['resource', backend]
            rss = resources['successful_metrics']['peak_rss_bytes']['median']
            if (timing is not None and rss is not None
                    and backend not in summary['unresolved_backends']
                    and set(resources['status_counts']) == {'ok'}):
                measured_tradeoffs[backend] = [timing, rss]
        pareto = sorted(b for b, (t, m) in measured_tradeoffs.items()
                        if not any(t2 <= t and m2 <= m and (t2 < t or m2 < m)
                                   for t2, m2 in measured_tradeoffs.values()))
        circuits[path] = dict(comparison=summary, stopping_reason=stop,
                              runtime_rss_pareto_backends=pareto,
                              runtime_rss_backends_with_both_metrics=sorted(measured_tradeoffs),
                              collection_complete=bool(stop) and
                              all(sum(groups[phase, b]['status_counts'].values()) == config['settings'][phase + '_runs']
                                  for phase in ('cold', 'resource') for b in BACKENDS),
                              phases={phase: {b: groups[phase, b] for b in BACKENDS} for phase in PHASES})
    return dict(run_id=config['run_id'],
                raw_observations='attempts.jsonl', ignored_tail_bytes=ignored_tail_bytes,
                settings=config['settings'], provenance=config['provenance'],
                 measurement_scopes=config['measurement_scopes'], circuits=circuits)
