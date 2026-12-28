"""Generate C++ from inferred models and run the native scalar algorithms."""

import json
import os
from dataclasses import asdict
from pathlib import Path

from call_graph import discover as call_models
from checker import check_control
from contract import Failure, require
from decompose import Composition
from image_trace import observe
from indexed import NoSchedule
from kernels import Kernel, indexed_portfolio
from process import ROOT, execute, formatted, toolchain
from profiling import training_schemas
from project import oracle_call, oracle_header
from rewrites import obligations
from search import choose, search

HERE = ROOT / "cli"
MAIN = """
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if(cin.peek()==EOF) return 0;
    auto x = read_input();
    print_answer(solve(x));
}
"""


def solver_main(schema):
    if not schema.domain.cases:
        return MAIN
    return MAIN.replace(
        "auto x = read_input();",
        "int cases; cin>>cases; while(cases--){auto x=read_input();",
    ).replace("print_answer(solve(x));", "print_answer(solve(x));}")


def step_source(schema, source, exact, *, manual=False):
    require(schema.kind == "real", "step expects a real output contract")
    scalar = (
        "#include <boost/multiprecision/cpp_int.hpp>\nusing Scalar = boost::multiprecision::cpp_rational;"
        if exact
        else "using Scalar = long double;"
    )
    body = (HERE / "expectation.cpp.in").read_text()
    body = body.replace("// CYCLIC", (HERE / "cyclic.cpp.in").read_text())
    certificate = (HERE / "certificate.cpp.in").read_text() if exact else ""
    return "\n".join(
        [
            schema.header(),
            scalar,
            (HERE / "expectation.hpp").read_text(),
            source,
            body.replace("// CERTIFICATE", certificate),
            MAIN if exact and not manual else solver_main(schema),
        ]
    )


def oracle_source(schema, source, *, manual=False, worker=False):
    if schema.function == "step":
        return step_source(schema, source, True, manual=manual)
    header = oracle_header(schema)
    main = solver_main(schema) if manual else MAIN
    if worker:
        header += (HERE / "oracle_worker.hpp").read_text()
        main = MAIN.replace(
            "int main() {",
            """int main(int argc, char** argv) {
    if (argc == 3) n2dp_oracle::serve(atoi(argv[1]), atoi(argv[2]));""",
        )
    if schema.scored and not manual:
        # Score only permutations checked on the Python side. The same
        # executable and source are used for enumeration and evaluation.
        check = """
        if(argc==2 && string_view(argv[1])=="--score"){
            int count;
            cin>>count;
            while(count--){
                Answer p(x.@LENGTH);
                for(auto& v:p)if(!(cin>>v))return 1;
                using T=decltype(score(as_const(x),as_const(p)));
                static_assert(is_integral_v<T> && is_signed_v<T> && sizeof(T)<=8,
                              "score must return a signed integer of at most 64 bits");
                cout<<static_cast<long long>(score(as_const(x),as_const(p)))<<'\\n';
            }
            return 0;
        }
        """.replace("@LENGTH", schema.output["length"])
        main = main.replace("int main() {", "int main(int argc, char** argv) {").replace(
            "print_answer(solve(x));", check + "print_answer(solve(x));"
        )
    return header + source + "\n" + main.replace("solve(x)", oracle_call(schema))


def scalar_adapter(schema, source, args):
    if (
        schema.labels
        or schema.missing is not None
        or schema.domain.cases
        or schema.domain.constraints
        or schema.shifted
        or any(c.get("offset") or c.get("spaced") for c in schema.columns.values())
        or len(schema.lengths) != 1
        or len(schema.fields) != 2
        or schema.kind not in ("int", "int64", "bool", "modular")
    ):
        return None
    n = next(iter(schema.lengths))
    key = next(k for k in schema.fields if k != n)
    s = schema.fields[key]
    low, high = schema.fields[n]["min"], schema.fields[n]["max"]
    read = [r for row in schema.data["input"] for r in row["read"]]
    if s["type"] == "string" and read in ([n, key], [key]):
        spec = f"dp::word({json.dumps(s['alphabet'])},{low},{high})"
        if read == [n, key]:
            spec = f"dp::sized({spec})"
        key_type, encode, decode = "string", "a", f"x.{key}=data;"
    elif s["type"] == "array" and s["element"]["type"] in ("int", "int64") and read == [n, key + "[$i]"]:
        item = s["element"]
        if schema.small_bounds(key + "[$i]") != (item["min"], item["max"]):
            raise Failure(
                "OracleRangeInsufficient",
                "scalar array analysis requires the full element range",
            )
        spec = f"dp::array(dp::integer({item['min']},{item['max']}),{low},{high})"
        key_type = "vector<long long>"
        encode = "dp::detail::encode_numbers(a)"
        decode = f"istringstream input(data);long long v;while(input>>v)x.{key}.push_back(v);"
    else:
        return None
    require(
        schema.small_bounds(n)[0] == low,
        "scalar analysis requires the declared minimum length",
    )
    result = "worker.query(" + encode + ")"
    if schema.kind == "modular":
        result = f"dp::ModInt<{schema.output['modulus']}>({result})"
    return (
        oracle_header(schema)
        + "\n"
        + source
        + "\n"
        + (HERE / "bridge.hpp").read_text()
        + f"""
#define NAIVE2DP_CLI_PROVENANCE
#include <naive2dp/naive2dp.hpp>
namespace dp = naive2dp;
int main() {{
    ScalarWorker worker({max(1, int(args.oracle_limit * 1000))}, [](const string& data) {{
        Input x{{}}; {decode} x.{n}=x.{key}.size();
        return {oracle_call(schema)};
    }});
    ofstream trace(".n2dp/queries.txt");
    auto oracle=[&](const {key_type}& a) {{
        trace << {encode} << '\\n';
        return {result};
    }};
    dp::Options options;
    options.seed={args.seed}ULL;
    options.time_limit=chrono::milliseconds({int(args.budget * 1000)});
    options.memory_limit={args.memory}ULL;
    options.auto_oracle_max_length={schema.small_bounds(n)[1]}ULL;
    return dp::run(oracle,{spec},options);
}}
"""
    )


def from_source(schema, source, oracle, args, log, compile_unit, report, attempt):
    from continuations import discover, recursive_model

    if candidate := getattr(args, "recursion", None):
        result = attempt(recursive_model, schema, candidate, oracle, args, compile_unit, log, report)
        if result:
            code, reference = result
            return (
                formatted(schema.header() + code + solver_main(schema)),
                reference,
                set(),
            )

    traced = attempt(discover, schema, source, oracle, args, log, compile_unit)
    if traced:
        model, plan, probe = traced
        report.update(
            assistance_level="O1",
            interventions={"requests": probe.requests, "inputs": len(probe.seen)},
        )
        return emit(schema, (model, plan, probe.seen), report)

    candidate = getattr(args, "layered", None)
    if candidate:
        plan = candidate.plan(schema)
        if plan.fits(args) and plan.live_cells < 2**31:
            from frontier import Frontier, observe_projection

            info = candidate.describe()
            probes = set()
            if isinstance(candidate, Frontier):
                info["trace"], probes = observe_projection(candidate, schema, oracle, compile_unit, args.seed)
            report.update(assistance_level="O1", model=info, plan=asdict(plan))
            log(
                "plan",
                schedule=plan.schedule,
                operations=plan.operations,
                cells=plan.live_cells,
                bytes=plan.peak_bytes,
            )
            return (
                formatted(schema.header() + candidate.cpp() + solver_main(schema)),
                None,
                probes,
            )
        log(
            "recursion",
            declined="ProductionTooLarge",
            operations=plan.operations,
            bytes=plan.peak_bytes,
        )
        raise NoSchedule("layered recurrence exceeds production limits")


def check_rewrites(model, plan, report, path=()):
    if isinstance(model, Composition):
        for i, (child, child_plan) in enumerate(model.children, 1):
            check_rewrites(child, child_plan, report, (*path, i))
        return
    local = obligations(model, plan)
    if local:
        report.setdefault("local_checks", []).extend(
            dict(check, part=path) if path else check for check in local
        )
        scope = "local IR rewrite obligations only"
        if scope not in report["evidence"]["proof_scope"]:
            report["evidence"]["proof_scope"].append(scope)
    if getattr(model, "discovery", None):
        before = model.discovery["before_normalization"]
        try:
            pairs = check_control(before, asdict(model.machine))
        except ValueError as error:
            raise Failure("CertificateRejected", str(error)) from error
        report.setdefault("local_checks", []).append(
            {
                "rule": "preserve acceptance and cost under control normalization",
                "result": "equivalent",
                "reachable_pairs": pairs,
                "scope": "finite control IR only",
                **({"part": path} if path else {}),
            }
        )
        report["evidence"]["proof_scope"].append("control normalization on all decision words only")


def emit(schema, result, report):
    model, plan, seen = result
    report.update(model=model.describe(), plan=asdict(plan))
    topology = report["model"].get("topology")
    if topology == "ranked gaps" and model.mod:
        report["assistance_level"] = "O1"
        report["evidence"]["proof_scope"].append("explicit modulus in the rank column only")
    if topology == "image":
        report["assistance_level"] = "O1"
        report["evidence"]["proof_scope"].append("image equality on traced inputs only")
    if topology in ("choice", "guarded-flow"):
        report["assistance_level"] = "O1"
        report["local_checks"] = [
            {"rule": c, "scope": f"{topology} IR only", "result": "checked"} for c in model.checks
        ]
        report["evidence"]["proof_scope"].append(f"local {topology} transformations only")
    if isinstance(model, Kernel):
        return model.source, model, seen
    check_rewrites(model, plan, report)
    return (
        formatted(schema.header() + model.cpp(plan) + solver_main(schema)),
        model,
        seen,
    )


def native(schema, source, oracle, args, log, compile_unit, report, infeasible):
    adapter = scalar_adapter(schema, source, args)
    if adapter is None:
        if infeasible:
            raise infeasible
        raise Failure("GrammarExhausted", "no model consistent with the observations and contract")
    engine = compile_unit(adapter, "derive")
    env = dict(os.environ, NAIVE2DP_CLANG_FORMAT=toolchain()[1], NAIVE2DP_EXPLAIN="1")
    cpp, diagnostic = execute(
        [engine],
        "",
        oracle.budget.remaining(),
        args.memory,
        "Derivation",
        16 << 20,
        env,
    )
    if not cpp.startswith("// naive2dp:"):
        if infeasible:
            raise infeasible
        raise Failure("GrammarExhausted", diagnostic)
    for line in diagnostic.splitlines():
        if line.startswith("n2dp-plan "):
            plan = json.loads(line.removeprefix("n2dp-plan "))
            if plan["operations"] > args.max_operations or plan["peak_bytes"] > args.memory:
                raise Failure(
                    "ProductionTooLarge",
                    "selected scalar algorithm exceeds production limits",
                )
            report["plan"] = {"schedule": "scalar", **plan}
            log("plan", **report["plan"])
    report.update(model={"topology": "scalar", "diagnostics": diagnostic.splitlines()})
    log("adapter", result=diagnostic.splitlines()[-1] if diagnostic else "validated")
    observed = set()
    n = next(iter(schema.lengths))
    key = next(k for k in schema.fields if k != n)
    with Path(".n2dp/queries.txt").open() as file:
        for line in file:
            values = (
                line.rstrip("\n") if schema.fields[key]["type"] == "string" else list(map(int, line.split()))
            )
            observed.add(schema.encode({n: len(values), key: values}))
    report["adapter_queries"] = len(observed)
    return cpp, None, observed


def instruments(schema, source):
    """Import an observer only when its input representation may be present."""
    if "set" in source and any(r["kind"] == "ballot" for r in schema.domain.constraints):
        from image_bounds import observe as bounds

        yield bounds, "interval equality only for the observed finite images"
    if (
        ("while" in source or schema.lengths or any(t["kind"] == "prime" for t in schema.domain.constraints))
        and "vector" in source
        and "&&" in source
    ):
        from word_layers import observe as layers

        yield layers, "word transitions or terminal contributions on the instrumented inputs only"
    if schema.kind == "modular" and schema.lengths and "vector" in source and "&&" in source:
        from support_game import observe as support

        yield support, "decision diagram for the inferred pointwise moves on finite sets only"
    if "string" in source and "&&" in source:
        from game_values import observe as games

        yield games, "game values of the recovered local move graph only"
    if "next_permutation" in source:
        from permutation_observations import observe as permutations

        yield permutations, "individual permutation increments on traced inputs only"
    if "<<" in source and (
        not schema.lengths or any(r["kind"] == "permutation" for r in schema.domain.constraints)
    ):
        from mask_observations import observe as masks

        yield masks, "subset transitions or increments on traced inputs only"


def synthesize(schema, source, oracle, args, log, compile_unit, report, *, witnesses=()):
    if schema.output.get("any_witness"):
        from witness_blocks import observe as blocks

        candidates = (
            []
            if witnesses
            else blocks(
                schema, oracle, getattr(args, "fragment", source), compile_unit, oracle_source, report, log
            )
        )
        if not candidates:
            raise Failure("GrammarExhausted", "could not verify a witness for each parameter")
        result = choose(schema, candidates, args, log, set(oracle.observed))
        if not result:
            raise Failure("ProductionTooLarge", "witness table exceeds the declared resource limit")
        report["assistance_level"] = "O1"
        report["evidence"]["proof_scope"].append(
            "independent predicate on selected permutations only; the full enumeration order is not preserved"
        )
        return emit(schema, result, report)
    if schema.scored:
        from constructions import infer_permutations

        candidates = infer_permutations(schema, oracle, args.seed, log)
        if not candidates:
            raise Failure("GrammarExhausted", "no permutation rule matched the observed scores")
        result = choose(schema, candidates, args, log, set(oracle.observed))
        if not result:
            raise Failure("ProductionTooLarge", "permutation plan exceeds the declared resource limit")
        return emit(schema, result, report)
    if schema.function == "step":
        report.update(
            assistance_level="O2",
            model={
                "topology": "dag+self-loop or finite positive-cost cycle",
                "operators": ["decision", "chance"],
                "storage": "long double",
            },
            plan={
                "schedule": "bellman",
                "symbolic_operations": "O((states + branches) log states + policy iterations × (states³ + branches))",
            },
        )
        return formatted(step_source(schema, source, False)), None, set()
    infeasible = None

    def attempt(infer, *params, **options):
        nonlocal infeasible
        try:
            return infer(*params, **options)
        except NoSchedule as error:
            log("infeasible", stage_name=infer.__name__, reason=str(error))
            infeasible = error
            return None

    # Source-level transformations cannot use projected oracle replies.
    # After a refutation, work from the observed answers instead.
    # The local continuation parser does not need compiler hints. It can
    # handle short-circuiting bodies outside the expression grammar.
    if not witnesses and (
        args.analyze or "&&" in source or getattr(args, "recursion", None) or getattr(args, "layered", None)
    ):
        candidate = attempt(
            from_source,
            schema,
            source,
            oracle,
            args,
            log,
            compile_unit,
            report,
            attempt,
        )
        if candidate:
            return candidate

    if not witnesses:
        for observe_source, scope in instruments(schema, source):
            families = observe_source(
                schema, oracle, getattr(args, "fragment", source), compile_unit, oracle_source, report, log
            )
            if families and (selected := choose(schema, families, args, log, set(oracle.observed))):
                report["assistance_level"] = "O1"
                report["evidence"]["proof_scope"].append(scope)
                return emit(schema, selected, report)

    extra = (
        [] if schema.shifted else indexed_portfolio(schema, source, args, oracle, compile_unit, log, report)
    )
    images = []
    if not witnesses and not schema.shifted:
        fragment = getattr(args, "fragment", source)
        images = observe(schema, oracle, fragment, compile_unit, oracle_source, report)
        extra.extend(images)
    report.pop("training_ranges", None)
    windows = training_schemas(schema) if "profile" in report and not (witnesses or images) else (schema,)
    for window in windows:
        if "profile" in report:
            report.setdefault("search_ranges", []).append(window.small)
            log("search-ranges", ranges=window.small)
        try:
            with oracle.window(window):
                found = attempt(
                    search,
                    window,
                    oracle,
                    args,
                    log,
                    extra,
                    trace=report.setdefault("search_flow", []),
                    witnesses=witnesses,
                )
        except Failure as error:
            if window is schema or error.kind not in (
                "OracleRangeInsufficient",
                "ProductionTooLarge",
            ):
                raise
            log("widen", reason=error.kind)
            continue
        if found:
            if "profile" in report:
                report["training_ranges"] = window.small
            return emit(schema, found, report)

    if not witnesses and not schema.shifted:
        models = call_models(schema, oracle, fragment, compile_unit, oracle_source, report)
        if models:
            selected = choose(schema, models, args, log, set(oracle.observed))
            if selected:
                report["assistance_level"] = "O1"
                report["evidence"]["proof_scope"].append(
                    "additive calls and projected transitions on traced inputs only"
                )
                return emit(schema, selected, report)
            infeasible = NoSchedule("call recurrence exceeds production limits")

    return native(schema, source, oracle, args, log, compile_unit, report, infeasible)
