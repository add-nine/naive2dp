"""Check one rational Bellman certificate. No dependency on the synthesis code."""

from fractions import Fraction
from graphlib import CycleError, TopologicalSorter


def check_bellman(text):
    values = {}
    graph = {}
    for line in text.splitlines():
        kind, *args = line.split()
        if kind == "state":
            i, value = args
            index = int(i)
            if index in values:
                raise ValueError("duplicate state")
            values[index] = None if value == "inf" else Fraction(value)
            graph[index] = []
        elif kind == "action" and graph:
            cost, *numbers = map(int, args)
            if not numbers or len(numbers) % 2 or cost < 0:
                raise ValueError("invalid action")
            graph[index].append((cost, list(zip(numbers[::2], numbers[1::2]))))
        else:
            raise ValueError("unknown certificate record")
    if not graph or set(graph) != set(range(len(graph))):
        raise ValueError("invalid state numbers")
    # Rank the graph independently; local equalities alone would admit spurious cycles.
    rank = TopologicalSorter()
    for i, actions in graph.items():
        targets = {j for _, edges in actions for _, j in edges if i != j}
        if not targets.issubset(values.keys()):
            raise ValueError("dangling transition")
        rank.add(i, *targets)
    try:
        order = list(rank.static_order())
    except CycleError:
        # With strictly positive costs, finite Bellman values bound the
        # expected duration of a tight policy. Check termination separately.
        if len(graph) > 64 or any(x is None for x in values.values()):
            raise ValueError("unsupported cyclic certificate") from None
        if any(cost <= 0 for actions in graph.values() for cost, _ in actions):
            raise ValueError("non-positive cyclic action") from None
        order = list(graph)
    parents = [[] for _ in graph]
    terminal = []
    for i in order:
        actions = graph[i]
        # Compare the claimed value to every feasible action. At least one must
        # attain equality in the original equation, including all self loops.
        value = values[i]
        if not actions and value != 0:
            raise ValueError("nonzero terminal")
        if not actions:
            terminal.append(i)
        tight = not actions
        for cost, edges in actions:
            if any(w <= 0 for w, _ in edges):
                raise ValueError("invalid branch weight")
            if not any(j != i for w, j in edges) or any(j != i and values[j] is None for _, j in edges):
                continue
            if value is None:
                raise ValueError("finite action at infinite state")
            residual = sum(w * (cost + values[j] - value) for w, j in edges)
            if residual < 0:
                raise ValueError("cheaper feasible action")
            if residual == 0:
                for _, j in edges:
                    parents[j].append(i)
                tight = True
        if value is not None and not tight:
            raise ValueError("no optimal action")
    proper = set(terminal)
    for j in terminal:
        for i in parents[j]:
            if i not in proper:
                proper.add(i)
                terminal.append(i)
    if any(v is not None and i not in proper for i, v in values.items()):
        raise ValueError("no tight path to a terminal state")
    if values[0] is None:
        raise ValueError("nonterminating initial state")
    return values[0]


def check_control(before, after):
    """Check equality of two partial additive functions on all decision words.

    At a live pair the difference in accumulated scores must be independent
    of the access path: any accepting continuation will expose a discrepancy.
    """

    if not before["edges"] or not before["edges"][0]:
        raise ValueError("missing action alphabet")
    arity = len(before["edges"][0])

    def live_states(model):
        rows, final = model["edges"], model["final"]
        n = len(rows)
        if not n or len(final) != n or type(model["initial"]) is not int:
            raise ValueError("invalid control dimensions")
        parents = [[] for _ in rows]
        for q, row in enumerate(rows):
            if len(row) != arity or (final[q] is not None and type(final[q]) is not int):
                raise ValueError("invalid control row")
            for edge in row:
                if edge is None:
                    continue
                target, cost = edge
                if type(target) is not int or not 0 <= target < n or type(cost) is not int:
                    raise ValueError("invalid control edge")
                parents[target].append(q)
        stack = [i for i, y in enumerate(final) if y is not None]
        live = set(stack)
        while stack:
            for p in parents[stack.pop()]:
                if p not in live:
                    live.add(p)
                    stack.append(p)
        return live

    left, right = live_states(before), live_states(after)
    if 0 not in left or 0 not in right:
        raise ValueError("empty control")
    pending = [(0, 0, before["initial"] - after["initial"])]
    differences = {}
    while pending:
        p, q, diff = pending.pop()
        if (p, q) in differences:
            if differences[p, q] != diff:
                raise ValueError("inconsistent accumulated cost")
            continue
        differences[p, q] = diff
        a, b = before["final"][p], after["final"][q]
        if (a is None) != (b is None) or (a is not None and a + diff != b):
            raise ValueError("changed acceptance or terminal cost")
        for u, v in zip(before["edges"][p], after["edges"][q]):
            live_u = u is not None and u[0] in left
            live_v = v is not None and v[0] in right
            if live_u != live_v:
                raise ValueError("lost or introduced an accepting continuation")
            if live_u:
                pending.append((u[0], v[0], diff + u[1] - v[1]))
    return len(differences)
