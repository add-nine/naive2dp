"""Generate candidates using input/output observations, then reserve fresh verification."""

import random

from actions import infer_actions
from additive_closure import infer_closure
from affine_selection import infer_discount
from aggregation import aggregations
from balanced import infer_cube_fold
from block_cost import infer_block_cost, infer_radial
from block_series import infer_blocks
from box_product import infer_geometric
from chains import infer_chains
from choices import columns, infer_choices
from component_laws import infer_boundary_product, infer_products
from components import infer_components
from composition import compositions
from constraints import infer_costs
from cost_language import infer_cost_language
from cut_automata import infer_latent
from cut_moments import infer_polynomial_cut
from cuts import infer_cut_language, infer_cuts
from cycle_index import infer_factor_words
from dictionary import infer_dictionary
from digit_product import infer_digits
from distances import distances
from dominance import infer_dominance
from factorization import infer_parallel
from flow_permutation import infer_run_assignment, infer_transport
from folds import folds
from frequencies import infer_frequencies
from frontend import priority
from graphs import graph_models
from grouped_choices import infer_differences
from history import infer_histories, matches_observations
from identify import observations
from image_count import Image
from indexed import grammar, layouts
from interleave import infer_interleave
from interval_measures import infer_cover, infer_measures, infer_thresholds
from interval_queries import infer_endpoints, infer_pivot_reward, infer_union
from interval_split import infer_pairs_split, infer_split
from isotonic import infer_projection
from label_inference import infer_labels
from lattice_paths import infer_lattice
from lifting import (
    grids,
    infer_boundary,
    infer_crossing,
    infer_distribution,
    infer_local_edits,
    infer_pairs,
    transforms,
)
from line_frontier import infer_visits_on_line
from link_scan import infer_chains as infer_links
from local_fold import infer_local
from marginals import infer_marginals
from marked_subsets import infer_central, infer_marked
from moments import infer_moments, infer_run_moments
from neighborhood import neighborhoods
from occurrence import infer_occurrences
from overlap import infer_overlap
from overlap import layout as overlap_layout
from packing_inference import infer_packing, infer_reuse
from pair_measure import infer_statistics
from parity_series import infer_parity
from partitions import infer_partitions
from passage import infer_passage
from path_observations import infer_walk_statistics
from planner import Planner, choose
from products import infer_valuations, products
from ranked import extensions, infer_order_maps, infer_ranks
from rational_kernels import infer_margins
from recurrence import infer_triangle
from reductions import reductions
from registers import infer_registers
from relations import infer_deletions
from renewal import infer_lags, infer_renewal, infer_strides
from reroot import infer_reroot, probe_contexts
from resource_vectors import infer_resources
from scalar_sequence import infer_sequence
from scores import infer_scores, score_layout
from segment_kernels import infer_runs
from segments import infer_segments
from selection import infer_envelope, infer_group_selection
from state_summary import infer_paths
from structures import infer_reduction, structural_models
from subsequences import infer_ordered, infer_subsequences
from subset_search import infer_rule, subset_groups
from support import hypotheses, infer_support
from support import probes as assignment_probes
from tally import infer_tallies
from tiles import infer_tiles
from tree_factors import infer_factors
from tree_profiles import infer_tree_profiles
from tree_series import infer_tree_series
from vector_series import infer_vector_series
from walks import infer_feedback, infer_kernel, infer_walks
from weighted_history import infer_weighted
from window_fold import infer_windows
from word_actions import infer_visits

__all__ = ["choose", "search"]

DISCOVERY = (
    infer_rule,
    infer_closure,
    infer_tree_profiles,
    infer_products,
    infer_boundary_product,
    infer_parity,
    infer_walk_statistics,
    infer_factor_words,
    infer_valuations,
    infer_measures,
    infer_cover,
    infer_thresholds,
    infer_radial,
    infer_union,
    infer_run_moments,
    infer_pivot_reward,
    infer_transport,
    infer_geometric,
    infer_margins,
    infer_cuts,
    infer_cut_language,
    infer_visits,
    infer_latent,
    infer_occurrences,
    infer_links,
    infer_polynomial_cut,
    infer_subsequences,
    infer_ranks,
    infer_cube_fold,
    infer_order_maps,
    infer_kernel,
    infer_feedback,
    infer_strides,
    infer_vector_series,
    infer_lattice,
    infer_actions,
    infer_tallies,
    infer_tiles,
    infer_labels,
    infer_block_cost,
    infer_group_selection,
    infer_discount,
    infer_runs,
    infer_marginals,
    infer_resources,
    infer_reuse,
    infer_packing,
    infer_deletions,
    infer_windows,
    infer_projection,
)

# Try cheaper one-dimensional scans before higher-dimensional range queries
# or general cost masks.
DEFERRED_DISCOVERY = (infer_dominance, infer_cost_language, infer_statistics)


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

    if any("layers" in f for f in schema.fields.values()) or any(
        t["kind"] == "query_cells" for t in schema.domain.constraints
    ):
        from layer_paths import infer_layer_paths

        yield "layered-components", infer_layer_paths(schema, oracle, args.seed, log)
        return
    if any(
        f.get("power_of_two") and f.get("element", {}).get("type") == "record" for f in schema.fields.values()
    ):
        from threshold_integral import infer_binary_margins

        yield "binary-margins", infer_binary_margins(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "column_limit" for t in schema.domain.constraints):
        from block_cost import infer_segment_budget

        yield "segment-budget", infer_segment_budget(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "substring_bound" for t in schema.domain.constraints):
        from substring_observations import infer_factor_ranks

        yield "factor-ranks", infer_factor_ranks(schema, oracle, args.seed, log)
        return
    if any("pair_shift" in f for f in schema.fields.values()):
        from interval_split import infer_merge_levels

        yield "merge-levels", infer_merge_levels(schema, oracle, args.seed, log)
        return
    if any(t.get("max_children") for t in schema.domain.constraints):
        from tree_factors import infer_tour_loads

        yield "tour-loads", infer_tour_loads(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "joint_permutation" for t in schema.domain.constraints):
        from numeric_grid import infer_elimination as eliminate_axes

        yield "priority-grid", eliminate_axes(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "equal_counts" for t in schema.domain.constraints):
        from counter_order import infer_counter_order

        yield "counter-order", infer_counter_order(schema, oracle, log)
        return
    if any(t["kind"] == "walk" for t in schema.domain.constraints):
        from numeric_grid import infer_moving_cut

        yield "moving-cut", infer_moving_cut(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "intervals" for t in schema.domain.constraints):
        from residue_fold import infer_residue_fold

        yield "residue-fold", infer_residue_fold(schema, oracle, log)
        return
    if any(t["kind"] == "constant_sum" for t in schema.domain.constraints):
        from passage import infer_elimination

        yield "geometric-elimination", infer_elimination(schema, oracle, args.seed, log)
        return
    if schema.domain.arities:
        from edge_counts import infer_edge_counts

        yield "edge-counts", infer_edge_counts(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "size_sum" for t in schema.domain.constraints):
        from degree_moments import infer_degrees

        yield "degree-moments", infer_degrees(schema, oracle, log)
        return
    if schema.kind == "rows" and "height" in schema.output:
        if "min_width" not in schema.output:
            from numeric_grid import infer_numeric

            yield "numeric-grid", infer_numeric(schema, oracle, args.seed, log)
            return
        from successors import infer_successors

        yield "event-successors", infer_successors(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "connected" for t in schema.domain.constraints):
        from graph_layers import infer_path_charges

        yield "path-charges", infer_path_charges(schema, oracle, args.seed, log)
        return
    if schema.kind == "vector" and any(t["kind"] == "symmetric" for t in schema.domain.constraints):
        from graph_layers import infer_terminal_pairs

        yield "terminal-pairs", infer_terminal_pairs(schema, oracle, args.seed, log)
        return
    if (
        schema.kind == "bool"
        and schema.derived
        and any(t["kind"] == "permutation" for t in schema.domain.constraints)
    ):
        from order_levels import infer_levels

        if levels := infer_levels(schema, oracle, args.seed, log):
            yield "ordered-levels", levels
            return
    if any(t["kind"] == "surjective" for t in schema.domain.constraints):
        from order_costs import infer_embedding, infer_representatives

        if models := infer_embedding(schema, oracle, args.seed, log):
            yield "periodic-embedding", models
            return

        yield "representatives", infer_representatives(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and schema.output.get("modulus") == 2 and not schema.lengths:
        from folded_walk import infer_folded

        if walks := infer_folded(schema, oracle, args.seed, log):
            yield "folded-walk", walks
            return
    if schema.kind == "modular" and not schema.lengths and len(schema.fields) in (2, 3):
        from quotient_words import infer_quotients

        if quotients := infer_quotients(schema, oracle, args.seed, log):
            yield "quotient-words", quotients
            return
    if (
        schema.kind in ("int", "int64")
        and len(schema.fields) == 2
        and any(r["kind"] == "permutation" for r in schema.domain.constraints)
    ):
        from paired_events import infer_events

        if events := infer_events(schema, oracle, log):
            yield "paired-events", events
            return
    if schema.kind == "int64" and len(schema.lengths) == 1:
        from actions import infer_sweep
        from bit_costs import infer_bit_costs
        from ordered_choices import infer_potential
        from spacing import infer_spacing

        if xor_costs := infer_bit_costs(schema, oracle, args.seed, log):
            yield "toggle-paths", xor_costs
            return
        if sweep := infer_sweep(schema, oracle, args.seed, log):
            yield "budget-sweep", sweep
            return
        if spacing := infer_spacing(schema, oracle, args.seed, log):
            yield "spacing-jumps", spacing
            return

        if choices := infer_potential(schema, oracle, args.seed, log):
            yield "choice-cuts", choices

    if schema.kind == "int64" and len(schema.lengths) == 2:
        from order_costs import infer_priced_cuts

        if models := infer_priced_cuts(schema, oracle, args.seed, log):
            yield "priced-cuts", models
            return
    if schema.kind == "vector" and schema.output.get("offset") == 1:
        from isotonic import infer_convex_path

        if paths := infer_convex_path(schema, oracle, args.seed, log):
            yield "convex-path", paths
            return
    if schema.kind == "vector" and "scale" in schema.output:
        from lattice_paths import infer_histogram

        yield "path-histogram", infer_histogram(schema, oracle, args.seed, log)
        return
    if schema.kind == "vector" and "pair_shift" in schema.output:
        from layer_series import infer_layer_series

        yield "layer-series", infer_layer_series(schema, oracle, log)
        return
    if schema.kind == "vector" and (schema.output.get("power_of_two") or schema.output.get("power_base")):
        from word_tensor import infer_tensor

        if tensors := infer_tensor(schema, oracle, args.seed, log):
            yield "word-tensor", tensors
            return
    if any(t["kind"] == "same_multiset" for t in schema.domain.constraints):
        from order_costs import infer_stable_keys

        yield "stable-keys", infer_stable_keys(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and len(schema.fields) == 6:
        from walks import infer_reflected_walk

        if models := infer_reflected_walk(schema, oracle, args.seed, log):
            yield "walk-stencil", models
            return
    if any(t["kind"] == "simple" for t in schema.domain.constraints):
        from color_sum import infer_color_sum

        yield "color-elimination", infer_color_sum(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and len(schema.fields) == 4:
        from grid_dynamics import infer_hamming

        if models := infer_hamming(schema, oracle, args.seed, log):
            yield "hamming-potential", models
            return
    if schema.conditional and not schema.filtered:
        return
    if schema.kind == "vector" and len(schema.fields) == 4 and schema.graphs and schema.output.get("modulus"):
        from tree_points import infer_tree_points

        if points := infer_tree_points(schema, oracle, log):
            yield "tree-points", points
            return
    if schema.filtered:
        from tree_updates import infer_messages
        from version_stream import infer_versions

        if versions := infer_versions(schema, oracle, args.seed, log):
            yield "version-fold", versions
            return

        yield "path-messages", infer_messages(schema, oracle, args.seed, log)
        return
    if any(t["kind"] == "permutation_rows" for t in schema.domain.constraints):
        from order_costs import infer_timed_orders

        if rule := next(
            (r for r in schema.domain.constraints if r["kind"] == "permutation_rows" and r.get("member")),
            None,
        ):
            yield "timed-orders", infer_timed_orders(schema, oracle, args.seed, log, rule)
            return
        from common_intervals import infer_intervals

        yield "common-intervals", infer_intervals(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and any(
        f.get("scale") == 2 and f["type"] == "string" for f in schema.fields.values()
    ):
        from closed_steps import infer_steps

        yield "closed-walk", infer_steps(schema, oracle, args.seed, log)
    if schema.kind == "modular" and any(
        t.get("scale") and t["type"] == "string" for t in schema.fields.values()
    ):
        from prefix_extrema import infer_extrema

        if stats := infer_extrema(schema, oracle, args.seed, log):
            yield "prefix-extrema", stats
            return
    if schema.kind == "vector" and any(t["kind"] == "parents" for t in schema.domain.constraints):
        from tree_resources import infer_tree_resources

        if hits := infer_tree_resources(schema, oracle, args.seed, log):
            yield "tree-resources", hits
            return
    if schema.kind == "vector" and schema.labels:
        from interval_packing import infer_sumsets
        from meet_game import infer_meet

        yield "resource-sums", infer_sumsets(schema, oracle, args.seed, log)

        yield "meet-game", infer_meet(schema, oracle, args.seed, log)
    if schema.kind in ("int", "int64") and len(schema.lengths) in (1, 2):
        from threshold_integral import infer_integral

        yield "threshold-integral", infer_integral(schema, oracle, args.seed, log)
    if any(t["kind"] == "partial_permutation" for t in schema.domain.constraints):
        from lattice_paths import infer_permutation_paths

        yield "permutation-paths", infer_permutation_paths(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and any(t["kind"] == "distinct" for t in schema.domain.constraints):
        from assignments import infer_insertions

        if inserts := infer_insertions(schema, oracle, args.seed, log):
            yield "end-insertions", inserts
            return
    if schema.kind == "bool" and len(schema.fields) == 2:
        from assignments import infer_pairs
        from participation import infer_chain_boundary

        yield "chain-boundary", infer_chain_boundary(schema, oracle, args.seed, log)

        yield "paired-blocks", infer_pairs(schema, oracle, args.seed, log)
    if schema.kind == "bool" and (
        schema.graphs or any(t["kind"] == "parents" for t in schema.domain.constraints)
    ):
        from quantified import infer_subtree_test

        yield "subtree-test", infer_subtree_test(schema, oracle, args.seed, log)
    if schema.kind == "modular" and any(
        t["kind"] == "permutation_columns" for t in schema.domain.constraints
    ):
        from quantified import infer_rectangle_chain

        yield "rectangle-chain", infer_rectangle_chain(schema, oracle, args.seed, log)
    if schema.kind == "modular" and any(t["kind"] == "noncollinear" for t in schema.domain.constraints):
        from plane import infer_hull

        yield "convex-chains", infer_hull(schema, oracle, args.seed, log)
    if schema.kind == "vector" and "modulus" in schema.output and len(schema.lengths) == 1:
        from adjacent_fold import infer_adjacent
        from walk_product import infer_walk_product

        if walks := infer_walk_product(schema, oracle, args.seed, log):
            yield "walk-product", walks
            return

        yield "adjacent-fold", infer_adjacent(schema, oracle, args.seed, log)
    if schema.kind == "modular" and any(t["kind"] == "permutation" for t in schema.domain.constraints):
        from color_orbits import infer_color_orbits
        from common_intervals import infer_cut_union

        if orbits := infer_color_orbits(schema, oracle, args.seed, log):
            yield "color-orbits", orbits
            return

        if cuts := infer_cut_union(schema, oracle, args.seed, log):
            yield "cut-union", cuts
            return
    if schema.kind == "vector" and any(t["kind"] == "permutation" for t in schema.domain.constraints):
        from order_costs import infer_cut_order
        from tree_profiles import infer_cartesian

        if orders := infer_cut_order(schema, oracle, args.seed, log):
            yield "block-extrema", orders
            return

        if subsets := infer_cartesian(schema, oracle, args.seed, log):
            yield "subtree-occupancy", subsets
    if schema.kind == "int64" and len(schema.fields) == 4 and len(schema.lengths) == 1:
        from lattice_paths import infer_lattice_actions

        yield "lattice-actions", infer_lattice_actions(schema, oracle, args.seed, log)
    if any(t["kind"] == "disjoint" for t in schema.domain.constraints):
        from excursions import infer_barriers

        if barriers := infer_barriers(schema, oracle, args.seed, log):
            yield "ordered-barrier", barriers
            return
        yield "ordered-visits", infer_visits_on_line(schema, oracle, args.seed, log)
        return
    if schema.kind == "modular" and len(schema.fields) == 2 and len(schema.lengths) == 1:
        from interval_measures import infer_gap

        if gaps := infer_gap(schema, oracle, args.seed, log):
            yield "gap-integral", gaps
            return
    if any(t["kind"] == "increasing" for t in schema.domain.constraints):
        from unrank import infer_merge_order
        from vector_series import infer_sparse_series

        if schema.kind == "modular" and len(schema.fields) == 3:
            yield "sparse-series", infer_sparse_series(schema, oracle, args.seed, log)

        if schema.kind == "vector" and (merge := infer_merge_order(schema, oracle, args.seed, log)):
            yield "order-completion", merge
            return
        from exchangeable import infer_reveal
        from isotonic import infer_motion
        from route_fold import infer_ordered_routes

        yield (
            "ordered-coordinates",
            infer_motion(schema, oracle, args.seed, log)
            or infer_ordered_routes(schema, oracle, args.seed, log)
            or infer_reveal(schema, oracle, args.seed, log),
        )
        return
    if any(t["kind"] == "endpoints" for t in schema.domain.constraints):
        yield "paired-endpoints", infer_endpoints(schema, oracle, args.seed, log)
        return
    if not schema.lengths and any(t["kind"] == "product_bound" for t in schema.domain.constraints):
        from rectangles import infer_growth

        if growth := infer_growth(schema, oracle, args.seed, log):
            yield "growth-product", growth
            return
    if schema.kind == "int64" and "modulus_field" in schema.output:
        from recurrence import infer_entry

        if entry := infer_entry(schema, oracle, log):
            yield "triangle-entry", entry
            return
        yield "component-division", infer_boundary_product(schema, oracle, args.seed, log)
        return
    if any(t["type"] == "row" and "[$i]." in k for k, t in schema.columns.items()):
        from walks import infer_edge_series

        # A row inside a record also represents the increments of a
        # multidimensional subset DP. Keep that search path available.
        if edges := infer_edge_series(schema, oracle, args.seed, log):
            yield "edge-series", edges
    if any("factor" in g for g in schema.graphs.values()):
        from tree_profiles import infer_equal_pieces

        yield "equal-pieces", infer_equal_pieces(schema, oracle, args.seed, log)
        return
    if any(t.get("scale") and t["type"] == "array" for t in schema.fields.values()):
        from window_fold import infer_batches

        yield "batches", infer_batches(schema, oracle, args.seed, log)
        return
    if schema.kind == "text":
        from constructions import infer_text

        yield "construction", infer_text(schema, oracle, args.seed, log)
        return
    if schema.kind == "vector" and isinstance(schema.output["length"], int) and len(schema.lengths) == 1:
        from balanced import infer_level_cuts

        yield "level-cuts", infer_level_cuts(schema, oracle, args.seed, log)
        from substring_observations import infer_substring_rows

        if languages := infer_substring_rows(schema, oracle, args.seed, log):
            yield "substring-rows", languages
    if schema.kind == "rows":
        from additive_closure import infer_separation
        from row_sequences import infer_rows

        if gaps := infer_separation(schema, oracle, getattr(args, "fragment", None)):
            yield "relative-gaps", gaps
        yield "rows", infer_rows(schema, oracle, args.seed, log)
        return
    if any(f["type"] == "group" or (f["type"] == "word" and "[$i]." in k) for k, f in schema.columns.items()):
        from word_grammar import infer_grammar

        yield "word-grammar", infer_grammar(schema, oracle, args.seed, log)
        return
    if any(
        f["type"] == "array" and f["element"]["type"] == "row" and "length" in f["element"]
        for f in schema.fields.values()
    ):
        from numeric_grid import infer_numeric
        from threshold_integral import infer_level_costs

        if levels := infer_level_costs(schema, oracle, args.seed, log):
            yield "level-costs", levels
            return
        yield "numeric-grid", infer_numeric(schema, oracle, args.seed, log)
        if any(
            f.get("add_length") or f.get("element", {}).get("offset") for f in schema.fields.values()
        ) or any(r["kind"] == "sum_upper" for r in schema.domain.constraints):
            return
    if any(f["type"] == "array" and f["element"]["type"] == "string" for f in schema.fields.values()):
        from grid_dynamics import infer_grid

        yield "grid-dynamics", infer_grid(schema, oracle, args.seed, log)
        if schema.domain.area:
            return
    if (
        (
            schema.kind in ("int", "int64", "string", "bool")
            or schema.kind == "vector"
            or (schema.kind == "modular" and any(f["type"] == "string" for f in schema.fields.values()))
        )
        and len(schema.fields) == 2
        and any(
            f["type"] == "string" or f.get("element", {}).get("type") == "word"
            for f in schema.fields.values()
        )
    ):
        from word_actions import infer_word_action

        yield "word-action", infer_word_action(schema, oracle, args.seed, log)
    if schema.kind == "modular" and schema.missing is not None:
        from graph_layers import infer_shortest
        from interval_queries import infer_differences_count

        if systems := infer_differences_count(schema, oracle, args.seed, log):
            yield "difference-count", systems

        yield "shortest-count", infer_shortest(schema, oracle, args.seed, log)
        return
    if schema.output.get("start"):
        from graph_layers import infer_terminals

        yield "terminal-set", infer_terminals(schema, oracle, args.seed, log)
        return
    if schema.kind == "vector" and schema.output.get("power_of_two"):
        from balanced import expansion

        yield "binary-expansion", expansion(schema, oracle, log)
        return
    if schema.kind == "vector" and any(
        v["type"] == "row" and "max_size" in v for v in schema.columns.values()
    ):
        from graph_layers import infer_requests

        yield "requests", infer_requests(schema, oracle, args.seed, log)
    if schema.kind == "vector" and len(schema.lengths) == 1:
        from exchangeable import infer_nested
        from threshold_integral import infer_level_envelope

        if envelope := infer_level_envelope(schema, oracle, args.seed, log):
            yield "level-envelope", envelope
            return

        if nested := infer_nested(schema, oracle, args.seed, log):
            yield "nested-draws", nested
            return

        from digit_fold import infer_prefix_digits

        if digits := infer_prefix_digits(schema, oracle, args.seed, log):
            yield "prefix-digits", digits
            return
    if schema.kind == "vector" and len(schema.lengths) == 2:
        from marginals import infer_prefix_budgets

        if curves := infer_prefix_budgets(schema, oracle, args.seed, log):
            yield "prefix-budgets", curves
            return

        from word_views import infer_products

        if products := infer_products(schema, oracle, args.seed, log):
            yield "min-product", products
            return

        from interval_queries import infer_intervals, infer_packing_series
        from rational_kernels import response
        from tree_updates import infer_tree_updates

        yield "dynamic-tree", infer_tree_updates(schema, oracle, args.seed, log)
        yield "packing-series", infer_packing_series(schema, oracle, args.seed, log)
        yield "linear-response", response(schema, oracle, args.seed, log)
        yield "restricted-scan", infer_intervals(schema, oracle, args.seed, log)
    if schema.kind == "modular" and len(schema.fields) == 2 and not schema.lengths:
        from digit_product import infer_digit_pairs
        from exchangeable import infer_threshold_orders
        from excursions import infer_excursion

        if pairs := infer_digit_pairs(schema, oracle, args.seed, log):
            yield "paired-radices", pairs
            return

        if excursions := infer_excursion(schema, oracle, log):
            yield "excursion", excursions
            return

        yield "threshold-orders", infer_threshold_orders(schema, oracle, args.seed, log)
        from recurrence import infer_entry

        if entry := infer_entry(schema, oracle, log):
            yield "triangle-entry", entry
            return
    if schema.kind == "modular" and 4 <= len(schema.fields) <= 6 and not schema.lengths:
        from diagonal_moments import infer_diagonal

        if diagonal := infer_diagonal(schema, oracle, log):
            yield "diagonal-moments", diagonal
            return
    if schema.kind == "modular" and len(schema.fields) == 3:
        from lattice_paths import infer_stairs
        from word_actions import infer_overwrite

        if actions := infer_overwrite(schema, oracle, args.seed, log):
            yield "overwrite-closure", actions
            return

        if stairs := infer_stairs(schema, oracle, args.seed, log):
            yield "stair-paths", stairs
            return
        from tree_profiles import infer_surface

        if surface := infer_surface(schema, oracle, log):
            yield "component-surface", surface
            return

        from character_product import infer_character

        if chars := infer_character(schema, oracle, log):
            yield "character-product", chars
            return

        yield "cost-distribution", infer_distribution(schema, oracle, args.seed, log)
    if schema.kind == "real" and len(schema.lengths) == 2:
        from graph_layers import infer_vertex_prices

        yield "vertex-prices", infer_vertex_prices(schema, oracle, args.seed, log)
    if schema.kind == "real" and not schema.lengths:
        from division import infer_allocation, infer_laws
        from exchangeable import infer_draws

        yield "kept-multisets", infer_draws(schema, oracle, args.seed, log)

        yield "allocation", infer_allocation(schema, oracle, args.seed, log)
        yield "stochastic-division", infer_laws(schema, oracle, args.seed, log)
    if any(t["type"] == "char" for t in schema.columns.values()):
        from updates import infer_updates

        yield "updates", infer_updates(schema, oracle, args.seed, log)
        return
    if schema.kind == "vector" and not schema.lengths:
        from participation import infer_occupancy
        from recurrence import infer_balance
        from residue_polynomial import infer_cyclic

        if cyclic := infer_cyclic(schema, oracle, log):
            yield "cyclic-binomial", cyclic
            return

        if occupancy := infer_occupancy(schema, oracle, log):
            yield "prefix-occupancy", occupancy
        if balanced := infer_balance(schema, oracle, args.seed, log):
            yield "balanced-rows", balanced
    if schema.kind == "vector" and (
        "modulus_field" in schema.output or (schema.output.get("offset") and "modulus" in schema.output)
    ):
        from recurrence import infer_stencil

        yield "coefficient-rows", infer_stencil(schema, oracle, log)
        if "modulus_field" in schema.output:
            return
    if schema.kind == "string" and schema.labels:
        from action_words import infer_words

        yield "action-words", infer_words(schema, oracle, args.seed, log)
        return
    if schema.kind in ("string", "vector") and not schema.lengths:
        from number_words import infer_alternation, infer_number_word
        from unrank import infer_multiple, infer_ranking

        if paths := infer_alternation(schema, oracle, args.seed, log):
            yield "alternating-path", paths
            return
        if spellings := infer_number_word(schema, oracle, log):
            yield "number-expression", spellings
        if multiples := infer_multiple(schema, oracle, log):
            yield "digit-residues", multiples

        yield "ranking", infer_ranking(schema, oracle, log)
    if schema.kind in ("indices", "string", "vector") and not schema.witness:
        from participation import infer_participation

        yield "participation", infer_participation(schema, oracle, args.seed, log)
        if schema.kind == "indices":
            return
    if schema.kind == "real_vector":
        yield "distribution", infer_reduction(schema, oracle, args.seed, log)
        return
    if schema.exponential:
        from balanced import infer_balanced

        yield "balanced", infer_balanced(schema, oracle, log)
        return
    if schema.kind == "string" and not schema.witness:
        from parallel_words import infer_buffered_word

        if schema.output.get("empty"):
            yield "buffered-word", infer_buffered_word(schema, oracle, args.seed, log)
            return
        from word_grammar import infer_concat

        if words := infer_concat(schema, oracle, log):
            yield "lex-product", words
        yield "ordering", infer_ordered(schema, oracle, args.seed, log)
        return

    from capacity_profile import infer_capacity
    from parallel_words import infer_orbit_alignment, infer_parallel_words
    from structures import infer_excursions

    if profile := infer_capacity(schema, oracle, args.seed, log):
        yield "capacity", profile

    if folds := infer_excursions(schema, oracle, args.seed, log):
        yield "walk-reductions", folds
    if arrivals := infer_visits_on_line(schema, oracle, args.seed, log):
        yield "first-visits", arrivals
    if aligned := infer_orbit_alignment(schema, oracle, args.seed, log):
        yield "orbit-alignment", aligned
    if parallel := infer_parallel_words(schema, oracle, args.seed, log):
        yield "parallel-words", parallel
    if matches := infer_run_assignment(schema, oracle, args.seed, log):
        yield "ordered-assignment", matches
    if images := [m for m in extra if isinstance(m, Image)]:
        yield "images", images
        extra = [m for m in extra if not isinstance(m, Image)]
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
    yield (
        "differences",
        collect((infer_components, infer_tree_series, infer_differences, infer_lags, infer_passage)),
    )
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
                    infer_marked,
                    infer_central,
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
    if not schema.shifted:
        yield "infer_triangle", infer_triangle(schema, oracle, log)
        yield "infer_walks", infer_walks(schema, oracle, log, args.seed)
    if not schema.shifted and not schema.domain.constraints:
        for infer in (
            infer_blocks,
            infer_renewal,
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
