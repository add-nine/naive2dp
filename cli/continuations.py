"""Replace the recursive argument of a layered C++ lambda with a one-step observer."""

import re
from dataclasses import dataclass

from contract import Failure
from project import oracle_header, oracle_value

# Accept a deliberately small C++ fragment. Keep literal contents opaque, and
# retain offsets so the compiler sees the original code up to the call site.
TOKEN = re.compile(
    r"""//[^\n]*|/\*.*?\*/|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\w+|->|&&|==|\+\+|\S""", re.DOTALL
)
NAME = r"[a-zA-Z_]\w*"


class Unsupported(Exception):
    pass


def check(condition):
    if not condition:
        raise Unsupported


@dataclass(frozen=True)
class Frame:
    prefix: str
    name: str
    depth: str
    shape: str
    seed: tuple
    acc: str
    step: str
    argument: str


def frame(schema, source):
    check(not (schema.domain.constraints or schema.domain.cases or schema.witness))
    check("auto" in source and "&&" in source and len(source) <= 1 << 18)
    tokens = [m for m in TOKEN.finditer(source) if not m[0].startswith(("//", "/*"))]

    def spelling(m):
        if m[0].startswith('"'):
            return '""'
        if m[0].startswith("'") and not re.fullmatch(r"'[a-zA-Z0-9]'", m[0]):
            return "'_'"
        return m[0]

    stream = " ".join(map(spelling, tokens))
    signature = re.search(
        rf"\b{schema.function} \( const Input & ({NAME}) \) \{{ ([^{{}}]*?)\bauto ({NAME}) = "
        rf"\[ & \] \( auto && ({NAME}) , int ({NAME}) , ([^()]+?) \) -> (bool|void) \{{ ",
        stream,
    )
    check(signature)
    arg, declarations, name, recur, pos, params, result = signature.groups()
    declarations = declarations.strip()
    start = signature.end()
    depth = 1
    for brace in re.finditer("[{}]", stream[start:]):
        depth += 1 if brace[0] == "{" else -1
        if not depth:
            break
    check(not depth)
    end = start + brace.start()
    body = stream[start:end].rstrip()
    tail = stream[end:]
    call = re.match(rf"\}} ; (return )?{name} \( {name} , 0 , ([^;]+?) \) ; (?:return ({NAME}) ; )?\}}", tail)
    check(call and bool(call[1]) == (result == "bool") and bool(call[3]) == (result == "void"))
    # The instrumented copy ends just before the initial recursive call.
    stop = stream.count(" ", 0, end) + 1
    check(stop < len(tokens) and tokens[stop][0] == ";")
    prefix = source[: tokens[stop].end()]
    guard = re.match(rf"if \( {pos} == {arg} \. ({NAME}) \) ", body)
    check(guard and guard[1] in schema.fields and schema.fields[guard[1]]["type"] == "int")
    length = guard[1]
    rest = body[guard.end() :]
    terminal = re.match(r"(?:\{ ([^{}]*) \}|(return [^;]* ;)) ", rest)
    check(terminal)
    base = terminal[1] or terminal[2]
    step = rest[terminal.end() :]
    # Each edge consumes exactly one layer. Reject indexing by other positions,
    # explicit length dependence and mutable captures in the recursive case.
    edge = rf"\b{recur} \( {recur} , {pos} \+ 1 , "
    check(re.search(edge, step))
    stripped = re.sub(edge, "", step)
    acc = call[3] or ""
    check(not re.search(rf"\b({recur}|{arg}|{pos})\b", base))
    check(not re.search(rf"\b{recur}\b|\b{arg} \. {length}\b", stripped))
    check(not acc or not re.search(rf"\b{acc}\b", stripped))
    check(not re.search(r"\b(static|thread_local|volatile|asm|throw|try|catch|goto)\b", body))
    if re.fullmatch(rf"(?:std : : )?vector < int > {NAME}", params):
        check(result == "void" and schema.kind == "vector")
        width = schema.output.get("length")
        check(isinstance(width, str) and width in schema.fields and schema.output.get("offset") == 1)
        check(re.fullmatch(rf"(?:std : : )?vector < int > \( {arg} \. {width} \+ 1 \)", call[2]))
        output_type = (
            rf"(?:Answer|(?:std : : )?vector < {NAME} >)" if "modulus" in schema.output else "Answer"
        )
        check(re.fullmatch(rf"{output_type} {acc} \( {arg} \. {width} \+ 1 \) ;", declarations))
        shape, seed = "row", ()
    else:
        types = params.split(" , ")
        check(1 <= len(types) <= 4 and all(re.fullmatch(rf"int {NAME}", p) for p in types))
        values = call[2].split(" , ")
        check(len(types) == len(values) and all(re.fullmatch(r"(- )?[0-9]{1,9}", v) for v in values))
        seed = tuple(int(v.replace(" ", "")) for v in values)
        shape = "truth" if result == "bool" else "count"
        check(schema.kind == ("bool" if shape == "truth" else "modular"))
    if shape == "truth":
        check(not declarations)
        stripped = re.sub(rf"\b{arg} \. {NAME} \[ {pos} \]", "", stripped)
        check(not re.search(rf"\b{arg}\b", stripped))
    elif shape == "count":
        check(re.fullmatch(rf"(?:{NAME}|long long) {acc} = 0 ;", declarations))
        # An alphabet size used in a hidden guard may invalidate extrapolation.
        loop = re.match(
            rf"for \( int ({NAME}) = 0 ; \1 < {arg} \. ({NAME}) ; (?:\+\+ \1|\1 \+\+) \)", stripped
        )
        check(loop and loop[2] in schema.fields)
        stripped = re.sub(rf"\b{pos} \?", "", stripped[loop.end() :])
        check(not re.search(rf"\b{arg}\b|\b\d+\b|[<>*/%+-]", stripped))
    check(not re.search(rf"\b{pos}\b", stripped))
    return Frame(prefix, name, length, shape, seed, acc, step, arg)


def probe_source(schema, f):
    # One fresh activation per request. The lambda's 'self' parameter is the
    # only point of intervention, so even short-circuit evaluation is observed.
    acc = oracle_value(schema, f.acc)
    row = f.shape == "row"
    if row:
        width = schema.output["length"]
        state = f"vector<int> n2_q({f.argument}.{width}+1); for(auto& v:n2_q) cin>>v;"
        child = "const vector<int>& n2_next"
        args, echo = "n2_q", "for(int v:n2_next) cout<<' '<<v;"
        check_width = "if(n2_q.size()!=n2_next.size()) exit(2);"
        reward = f"for(auto v:{acc}) cout<<' '<<v;"
    else:
        variables = [f"n2_r{i}" for i in range(len(f.seed))]
        args = ",".join(variables)
        state = f"int {args}; cin>>" + ">>".join(variables) + ";"
        child = ", ".join("int " + v for v in variables)
        echo = "cout" + "".join("<<' '<<" + v for v in variables) + ";"
        check_width = ""
        reward = f"cout<<' '<<{acc};"
    invoke = f"{f.name}(n2_child,n2_pos,{args})"
    if f.shape == "truth":
        run = f"""
        string n2_path; cin>>n2_path;
        int n2_used=1;
        struct N2Request {{}};
        auto n2_child=[&](auto&&,int at,{child})->bool{{
            if(at!=n2_pos+1 || n2_used>64) exit(2);
            if(n2_used==(int)n2_path.size()) {{
                cout<<'Q'; {echo}
                throw N2Request{{}};
            }}
            return n2_path[n2_used++]=='1';
        }};
        try {{
            bool n2_result={invoke};
            cout<<"R "<<n2_result;
        }} catch(const N2Request&) {{}}
        """
    else:
        run = f"""
        int n2_count=0;
        auto n2_child=[&](auto&&,int at,{child}){{
            if(at!=n2_pos+1 || ++n2_count>256) exit(2);
            {check_width}
            {echo}
        }};
        {invoke};
        cout<<" R"; {reward}
        """
    return (
        oracle_header(schema)
        + f.prefix
        + f"""
    int n2_pos; cin>>n2_pos;
    {state}
    {run}
    cout<<'\\n';
    return {f.acc or "false"};
}}
int main(){{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int count; if(!(cin>>count))return 0;
    while(count--) {{ auto x=read_input(); {schema.function}(x); }}
}}
"""
    )


class Probe:
    def __init__(self, schema, oracle, compile_unit, f):
        self.schema = schema
        self.oracle = oracle
        self.f = f
        self.binary = compile_unit(probe_source(schema, f), "continuation")
        self.requests = 0
        self.seen = set()

    def batch(self, queries):
        check(len(queries) <= 4096 and self.requests + len(queries) <= 65536)
        self.requests += len(queries)
        data = [str(len(queries))]
        for x, i, state, path in queries:
            check(0 <= i <= x[self.f.depth] and self.schema.within_small(x) and self.schema.domain.legal(x))
            text = self.schema.encode(x)
            self.seen.add(text)
            data.append(text + " ".join(map(str, (i, *state))) + (" p" + path if path is not None else ""))
        output, _ = self.oracle.budget.execute(
            [self.binary], "\n".join(data) + "\n", self.oracle.timeout, self.oracle.memory, "Probe"
        )
        lines = output.splitlines()
        check(len(lines) == len(queries))
        return [line.split() for line in lines]

    def edges(self, queries):
        rows = self.batch([(x, i, q, None) for x, i, q in queries])
        for values, (x, i, q) in zip(rows, queries, strict=True):
            check("R" in values)
            k = values.index("R")
            size = self.schema.answer_size(x)
            check(k % len(q) == 0 and len(values) == k + 1 + size)
            reward = tuple(map(int, values[k + 1 :]))
            children = [tuple(map(int, values[j : j + len(q)])) for j in range(0, k, len(q))]
            check(not (children if i == x[self.f.depth] else any(reward)))
            yield children, reward


def discover(schema, source, oracle, args, log, compile_unit):
    from subset import observations
    from transducers import boolean_machine, counting_machine, row_machine

    try:
        f = frame(schema, source)
        algorithm = {"truth": boolean_machine, "count": counting_machine, "row": row_machine}[f.shape]
        probe = Probe(schema, oracle, compile_unit, f)
        model, plan = algorithm(schema, probe)
        if plan.operations > args.max_operations or plan.peak_bytes > args.memory:
            raise Failure("ProductionTooLarge", "continuation model exceeds production limits")
        for x, y in observations(schema, oracle):
            oracle.budget.remaining()
            check(schema.same(model.evaluate(x), y))
        log("continuations", shape=f.shape, requests=probe.requests, inputs=len(probe.seen))
        return model, plan, probe
    except (Unsupported, ValueError):
        return None
    except Failure as error:
        if error.kind not in (
            "CompileError",
            "ProbeTimeout",
            "ProbeError",
            "ProbeOutputLimit",
            "ProbeMemoryLimit",
        ):
            raise
        log("continuations", declined=error.kind)
        return None


def recursive_model(schema, candidate, oracle, args, compile_unit, log, report):
    """Validate a symbolic recurrence separately from its production schedule."""
    import random
    from dataclasses import asdict

    from branching import Branching
    from contract import Schema
    from recurrence_graph import Observer
    from subset import observations

    try:
        finite = isinstance(candidate, Branching)
        model = candidate.close(oracle.budget) if finite else candidate
        plan = model.plan(schema)
        if plan.operations > args.max_operations or plan.peak_bytes > args.memory or plan.live_cells >= 2**31:
            raise Failure("ProductionTooLarge", "recursion table exceeds production limits")
        reference = model if finite else Observer(model, oracle, compile_unit)
        training = schema
        if not finite and model.eq.active != model.eq.keys:
            # Full history tuples can grow factorially even when the compressed
            # DP fits. Restrict only the auxiliary tracer. The submission is
            # still compared directly to the original oracle on the full window.
            _, lengths = model.eq.size(model.width)
            limits = dict(schema.small)
            for name in lengths:
                lo, hi = schema.small_bounds(name)
                limits[name] = [lo, max(lo, min(hi, 7 // len(lengths)))]
            window = schema.domain.bounds.window(limits)
            if window is not None:
                training = Schema(schema.data)
                training.small = window
        rng = random.Random(args.seed ^ 0x90F3)
        for i in range(4):
            oracle.ask(training.draw(rng, i + 3, size=i + 2))
        for x, y in observations(schema, oracle):
            if training.within_small(x):
                check(schema.same(reference.evaluate(x), y))
        info = model.describe()
        if not finite:
            info["trace"] = {"calls": reference.requests, "expanded": reference.expanded}
        if training is not schema:
            report["training_ranges"] = training.small
        report.update(assistance_level="O1", model=info, plan=asdict(plan))
        log("recursion", **info)
        return model.cpp(plan), reference
    except (Unsupported, RecursionError):
        return None
    except Failure as error:
        if error.kind != "CompileError" and not error.kind.startswith("Probe"):
            raise
        log("recursion", declined=error.kind)
        return None
