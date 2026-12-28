"""Choose discriminating observations and check auxiliary runs against the original oracle."""

UNKNOWN = object()


def priority(predictions=(), *, missing=0, same=lambda a, b: a == b, unknown=UNKNOWN):
    """Prefer a refutable disagreement, then the largest number of missing facts.

    The caller orders equally useful probes by increasing cost. A missing prediction
    is not a value: e.g. a new pivot provides evidence but refutes no equation yet.
    """
    known = []
    for value in predictions:
        if value is unknown:
            missing += 1
        else:
            known.append(value)
    return any(not same(known[0], v) for v in known[1:]), missing


def select(frontier, score):
    """Return the first maximally informative probe and whether it adds evidence."""
    (split, gain), best = max(((score(k), k) for k in frontier), key=lambda t: t[0])
    return best, split or gain > 0


def distinguish(pairs, predict, budget):
    """Seek a pair whose predicted responses split. Confirm it with fresh evidence."""
    for left, right in pairs:
        budget.remaining()
        values = predict(left), predict(right)
        if priority(values)[0]:
            return left, right, values


class Observations:
    """Share each checked auxiliary observation among the consumers of one instrument."""

    def __init__(self, schema, oracle, binary, role, limit, decode):
        self.schema = schema
        self.oracle = oracle
        self.binary = binary
        self.role = role
        self.limit = limit
        self.decode = decode
        self.cache = {}

    def __call__(self, x):
        self.oracle.budget.remaining()
        encoded = self.schema.encode(x)
        if encoded not in self.cache:
            # This checks the training domain and records the query for holdout exclusion.
            expected = self.oracle.ask(x)
            out, _ = self.oracle.budget.execute(
                [self.binary], encoded, self.oracle.timeout, self.oracle.memory, self.role, self.limit
            )
            lines = out.splitlines()
            if not lines:
                raise ValueError("instrument did not produce an answer")
            last = lines.pop()
            result = self.schema.answer(last, x) if self.schema.kind == "bool" else int(last)
            if not self.schema.same(result, expected):
                raise ValueError("instrument changed the answer")
            self.cache[encoded] = x, self.decode(x, lines, expected)
        return self.cache[encoded][1]


def image_observer(key, *, optional_output=False, declined=(StopIteration, RecursionError)):
    """Share the checked probe protocol across instruments, keeping their decoders separate."""
    from functools import wraps

    from continuations import Unsupported
    from contract import Failure

    unsupported = (Unsupported, ValueError, *declined)

    def decorate(infer):
        @wraps(infer)
        def observe(schema, oracle, source, compile_unit, make_source, record, log):
            def measure(code, decode):
                binary = compile_unit(make_source(schema, code), "image")
                trace = record[key] = {"queries": []}

                def collect(x, lines, y):
                    query = {"input": x}
                    value = decode(x, lines, y, query)
                    trace["queries"].append(query)
                    return value

                return Observations(schema, oracle, binary, "Image", 1 << 20, collect)

            try:
                return infer(schema, oracle, source, measure, log)
            except Failure as e:
                if e.kind not in (
                    "ImageError",
                    "ImageTimeout",
                    "ImageOutputLimit",
                    "ImageMemoryLimit",
                    "CompileError",
                ) and not (optional_output and e.kind == "InvalidOutput"):
                    raise
                record.setdefault(key, {})["declined"] = e.kind
            except unsupported:
                if key in record:
                    record[key]["declined"] = "unsupported"
            return []

        return observe

    return decorate
