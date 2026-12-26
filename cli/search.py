"""Generate candidates using input/output observations, then reserve fresh verification."""

import random

from aggregation import aggregations
from block_cost import infer_block_cost
from block_series import infer_blocks
from chains import infer_chains
from choices import columns, infer_choices
from components import infer_components
from composition import compositions
from constraints import infer_costs
from cost_language import infer_cost_language
from cut_automata import infer_latent
from cut_moments import infer_polynomial_cut
from cuts import infer_cuts
from dictionary import infer_dictionary
from digit_product import infer_digits
from distances import distances
from dominance import infer_dominance
from factorization import infer_parallel
from folds import folds
from frequencies import infer_frequencies
from frontend import priority
from graphs import graph_models
from grouped_choices import infer_differences
from history import infer_histories, matches_observations
from identify import observations
from indexed import grammar, layouts
from interleave import infer_interleave
from interval_split import infer_pairs_split, infer_split
from label_inference import infer_labels
from lifting import (
    grids,
    infer_boundary,
    infer_crossing,
    infer_local_edits,
    infer_pairs,
    transforms,
)
from link_scan import infer_chains as infer_links
from local_fold import infer_local
from marginals import infer_marginals
from moments import infer_moments
from neighborhood import neighborhoods
from occurrence import infer_occurrences
from overlap import infer_overlap
from overlap import layout as overlap_layout
from packing_inference import infer_packing
from partitions import infer_partitions
from planner import Planner, choose
from products import products
from ranked import extensions, infer_ranks
from recurrence import infer_triangle
from reductions import reductions
from registers import infer_registers
from relations import infer_deletions
from renewal import infer_renewal, infer_strides
from reroot import infer_reroot, probe_contexts
from resource_vectors import infer_resources
from scalar_sequence import infer_sequence
from scores import infer_scores, score_layout
from segments import infer_segments
from selection import infer_envelope
from state_summary import infer_paths
from structures import infer_reduction, structural_models
from subsequences import infer_ordered, infer_subsequences
from subset_search import subset_groups
from support import hypotheses, infer_support
from support import probes as assignment_probes
from tiles import infer_tiles
from tree_factors import infer_factors
from vector_series import infer_vector_series
from walks import infer_walks
from weighted_history import infer_weighted
from window_fold import infer_windows

__all__ = ["choose", "search"]

DISCOVERY = (
    infer_cuts,
    infer_latent,
    infer_occurrences,
    infer_links,
    infer_polynomial_cut,
    infer_subsequences,
    infer_ranks,
    infer_strides,
    infer_vector_series,
    infer_tiles,
    infer_labels,
    infer_block_cost,
    infer_marginals,
    infer_resources,
    infer_packing,
    infer_deletions,
    infer_windows,
)

# Try cheaper one-dimensional scans before higher-dimensional range queries
# or general cost masks.
DEFERRED_DISCOVERY = (infer_dominance, infer_cost_language)


def training(schema, rng, hints):
    sizes = [1, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8]
    for k in hints.get("thresholds", ()):
        sizes.extend([max(0, k - 1), k, k + 1])
    for i, size in enumerate(sizes):
        obj = schema.draw(rng, i, size=size)
        yield obj
        if schema.shifted:
            continue
        # An off-by-one difference at the moving boundary is unlikely to
        # surface if large parameter intervals are sampled independently.
        bounds = schema.domain.bounds
        for key in bounds.scalars:
            if (
                key not in bounds.parents
                or key in schema.lengths
                or schema.domain.structural
                or schema.graphs
            ):
                continue
            lo, hi = schema.small_bounds(key)
            cap = bounds.upper(key, obj, hi)
            for v in (cap, cap - 1):
                if v >= lo and v != obj[key]:
                    changed = {**obj, key: v}
                    if schema.domain.legal(changed):
                        yield changed
        for n, bound, cols in layouts(schema):
            lo, hi = schema.small_bounds(bound)
            for col in cols:
                if obj[n]:
                    weight = col.value(obj, 0)
                    for threshold in (weight, weight - 1, weight + 1):
                        if lo <= threshold <= hi:
                            changed = {**obj, bound: threshold}
                            if schema.domain.legal(changed):
                                yield changed


def search(schema, oracle, args, log, extra, *, trace=None, witnesses=()):
    return Planner(args, log, rounds, trace if trace is not None else []).solve(
        schema, oracle, extra, witnesses=witnesses
    )


def rounds(schema, oracle, args, log, extra, seen, collect):
    """Collect competing hypotheses at one exploration cost before scheduling."""

    if schema.kind == "real_vector":
        yield "distribution", infer_reduction(schema, oracle, args.seed, log)
        return
    if schema.exponential:
        return
    if schema.kind == "string" and not schema.witness:
        yield "ordering", infer_ordered(schema, oracle, args.seed, log)
        return

    ir = getattr(args, "choice", None)
    flow = getattr(args, "flow", None)
    if ir or flow:
        from choice_state import candidates as lift_choices
        from flow import propose

        symbolic = lift_choices(ir, schema, oracle, args, log)
        if flow:
            symbolic.extend(propose(flow, schema, oracle, args, log))
        yield "relations", [*symbolic, *collect(DISCOVERY)]
    else:
        yield "relations", collect(DISCOVERY)
    probe_contexts(schema, oracle)
    yield "differences", collect((infer_components, infer_differences))
    if not schema.shifted:
        yield (
            "structure",
            collect(
                (
                    infer_factors,
                    infer_chains,
                    infer_paths,
                    infer_frequencies,
                    infer_moments,
                    infer_interleave,
                    infer_partitions,
                    infer_pairs_split,
                    infer_split,
                )
            ),
        )
    yield from search_base(schema, oracle, args, log, extra, seen)
    yield "projected", collect(DEFERRED_DISCOVERY)
    yield "local", infer_local(schema, oracle, log)
    if schema.shifted:
        return
    yield "recurrence", infer_sequence(schema, oracle, log)
    yield "edits", collect((infer_dictionary, infer_local_edits))
    yield "tree", infer_reroot(schema, oracle, log)
    if schema.domain.constraints:
        return
    yield (
        "product",
        [*infer_parallel(schema, oracle, log), *infer_digits(schema, oracle, log)],
    )


def search_base(schema, oracle, args, log, extra, seen):
    families = (
        grammar,
        structural_models,
        graph_models,
        distances,
        compositions,
        aggregations,
        folds,
        products,
        extensions,
        reductions,
    )
    if schema.shifted:
        families = (neighborhoods, distances)
    if not schema.shifted and not schema.domain.constraints:
        for infer in (
            infer_triangle,
            infer_blocks,
            infer_renewal,
            infer_walks,
            infer_crossing,
        ):
            yield infer.__name__, infer(schema, oracle, log)
    candidates = [model for family in families for model in family(schema)]
    candidates.extend(extra)
    base = tuple(candidates)
    if schema.shifted and not candidates:
        return
    scores = score_layout(schema) if not schema.shifted else None
    relations = list(hypotheses(schema))
    if (
        not candidates
        and not scores
        and not columns(schema)
        and not any(grids(schema))
        and not relations
        and not overlap_layout(schema)
    ):
        return
    rng = random.Random(args.seed)
    original = len(candidates)
    samples = []
    if args.hints:
        candidates.sort(key=lambda m: priority(m, args.hints), reverse=True)

    def probes():
        # Reuse earlier answers without consulting unseen entries of the disk cache.
        for obj, value in observations(schema, oracle):
            if schema.within_small(obj):
                yield obj, value
        if relations:
            for obj in assignment_probes(schema, relations, args.seed ^ 0x84AA, 12):
                yield obj, None
        for obj in training(schema, rng, args.hints):
            yield obj, None

    for obj, value in probes():
        key = schema.encode(obj)
        if key in seen:
            continue
        seen.add(key)
        expected = oracle.ask(obj) if value is None else value
        samples.append((obj, expected))
        matches = []
        for model in candidates:
            oracle.budget.remaining()
            if schema.same(expected, model.evaluate(obj)):
                matches.append(model)
        candidates = matches
        if schema.shifted and not candidates:
            return
    if candidates:
        log(
            "search",
            tried=original,
            consistent=len(candidates),
            observations=len(samples),
        )
        yield "grammar", candidates
    if schema.shifted:
        return
    if pool := infer_support(schema, oracle, relations, log):
        yield "constraints", pool
    if pool := infer_overlap(schema, oracle, args.seed, log):
        yield "constraints", pool
    for pool in subset_groups(schema, oracle, samples, args.seed, args.hints, log):
        if pool:
            yield "constraints", pool
    for obj, value in observations(schema, oracle, exclude=seen):
        samples.append((obj, value))
        seen.add(schema.encode(obj))
    if not scores:
        pool = [
            m
            for m in infer_costs(schema, samples, oracle.budget, log)
            if all(schema.same(m.evaluate(x), y) for x, y in samples)
        ]
        log("smt", consistent=len(pool))
        if pool:
            yield "constraints", pool
    if schema.domain.constraints:
        yield "envelope", infer_envelope(schema, oracle, log)
        return
    yield (
        "memory",
        [
            *infer_registers(schema, oracle, samples, args.seed, log),
            *infer_pairs(schema, oracle),
            *infer_boundary(schema, oracle, samples, args.seed, log),
            *infer_choices(schema, oracle, samples, args.seed, log),
        ],
    )
    infer = infer_scores if scores else infer_histories
    yield (
        "control",
        [
            *infer(schema, oracle, samples, args.seed, log),
            *infer_envelope(schema, oracle, log),
            *infer_weighted(schema, oracle, args.seed, log),
        ],
    )
    yield (
        "transform",
        [m for m in transforms(schema, base) if matches_observations(schema, m, oracle)],
    )
    yield "segments", infer_segments(schema, oracle, log)
