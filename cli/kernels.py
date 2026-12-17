"""Bridge the C++ generating-function solver into the indexed plan search."""

import math
import os
from dataclasses import dataclass

from contract import Failure, require
from indexed import Plan, layouts
from process import ROOT, STATE, execute, toolchain
from project import oracle_call, oracle_header


@dataclass(frozen=True)
class Kernel:
    column: str
    bound: str
    length: str
    modulus: int
    operation: str
    source: str

    def describe(self):
        return {
            "topology": "scan",
            "learner": "IndexedNumericProblem",
            "operator": self.operation,
            "column": self.column,
            "bound": self.bound,
            "modulus": self.modulus,
        }

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = schema.fields[self.bound]["max"]
        if self.operation == "Shift":
            yield Plan("total", "O(N)", n, 1, 8, "size_t")
        elif self.operation == "OnePlusShift":
            # Includes the sparse map used before the C++ runtime switches to a dense table.
            yield Plan(
                "sparse-product",
                "O(N K log(K+2))",
                n * (k + 1) * (k + 2).bit_length(),
                2 * (k + 1) + n,
                128 * (k + 1) + 8 * n,
                "modint",
            )
        elif self.operation == "WeightedChoice" and self.modulus == 998244353 and n > 128 and k > 64:
            if min(n + 1, 2 * k + 1) <= 1 << 23:
                yield Plan(
                    "product-tree",
                    "O(N log² N + N min(K,64))",
                    n * (64 + 4 * n.bit_length() ** 2),
                    16 * (n + 1),
                    64 * (n + 1),
                    "modint",
                )
        else:
            yield Plan("polynomial", "O(N (K+1))", 2 * n * (k + 1), 2 * (k + 1), 8 * (k + 1), "modint")

    def evaluate(self, obj):
        k = obj[self.bound]
        if self.operation == "Shift":
            return int(sum(obj[self.column]) == k)
        # Truncated polynomial product. No dependency on the C++ kernel implementation.
        values = {0: 1}
        for x in obj[self.column]:
            if self.operation == "WeightedChoice":
                terms = ((0, 1), (1, x))
            elif self.operation == "Geometric":
                terms = [(i, 1) for i in range(min(x, k) + 1)]
            else:
                terms = ((0, 1), (x, 1))
            dest = {}
            for i, count in values.items():
                for delta, weight in terms:
                    if i + delta <= k:
                        dest[i + delta] = (dest.get(i + delta, 0) + count * weight) % self.modulus
            values = dest
        return values.get(k, 0)


def possible_kernel(schema, oracle, n, k, a, modulus):
    """Rule out every supported generating function before compiling the adapter."""
    lo, hi = schema.small_bounds(n)
    start, end = schema.small_bounds(k)
    lower, upper = schema.small_bounds(a + "[$i]")
    size = min(hi, max(2, lo))
    candidates = [
        Kernel(a, k, n, modulus, name, "")
        for name in ("Shift", "OnePlusShift", "Geometric", "WeightedChoice")
    ]
    # Repeated small weights let multiple choices land on the same coefficient.
    for x in dict.fromkeys((min(upper, max(1, lower)), lower)):
        for t in dict.fromkeys((min(end, max(start, 2)), start)):
            obj = {n: size, k: t, a: [x] * size}
            if not schema.within_small(obj) or not schema.domain.legal(obj):
                continue
            y = oracle.ask(obj)
            candidates = [m for m in candidates if m.evaluate(obj) == y]
            if not candidates:
                return False
    return True


def indexed_portfolio(schema, source, args, oracle, compile_unit, log, report):
    if schema.domain.structural or schema.domain.cases or schema.kind != "modular" or len(schema.fields) != 3:
        return []
    modulus = schema.output["modulus"]
    if any(modulus % d == 0 for d in range(2, math.isqrt(modulus) + 1)):
        return []
    layout = next(layouts(schema), None)
    if not layout:
        return []
    n, k, cols = layout
    if len(cols) != 1 or cols[0].attr:
        return []
    a = cols[0].array
    read = [r for row in schema.data["input"] for r in row["read"]]
    if read != [n, k, a + "[$i]"]:
        return []
    low, high = schema.small_bounds(n)
    minimum, maximum = schema.small_bounds(a + "[$i]")
    start, end = schema.small_bounds(k)
    if low > 8 or end > 512:
        return []
    horizon = min(high, max(low, 5))
    limits = ""
    bounds = schema.domain.bounds
    if bounds.order:
        if any(edge.right != n for edges in bounds.parents.values() for edge in edges):
            return []
        rows = []
        for size in range(horizon + 1):
            weight = bounds.upper(a + "[*]", {n: size}, maximum) if size else minimum
            index = bounds.upper(k, {n: size}, end)
            if size >= low and (weight < minimum or index < start):
                return []
            rows.append(f"{{{max(weight, minimum)}LL,{max(index, start)}}}")
        limits = "p.oracle_limits={" + ",".join(rows) + "};"
    if not possible_kernel(schema, oracle, n, k, a, modulus):
        log("indexed", kernel="none", reason="coefficient mismatch")
        return []
    adapter = (
        oracle_header(schema)
        + source
        + "\n"
        + (ROOT / "cli/bridge.hpp").read_text()
        + f"""
#define NAIVE2DP_CLI_PROVENANCE
#include <naive2dp/naive2dp.hpp>
namespace dp = naive2dp;
int main() {{
    using Scalar = dp::ModInt<{modulus}>;
    ScalarWorker worker({max(1, int(args.oracle_limit * 1000))}, [](const string& text){{
        istringstream in(text);
        Input x{{}};
        in >> x.{k};
        for (long long v; in >> v;) x.{a}.push_back(v);
        x.{n}=x.{a}.size();
        return {oracle_call(schema)};
    }});
    ofstream trace(".n2dp/coefficients.txt");
    dp::IndexedNumericProblem<Scalar> p;
    p.minimum={minimum}; p.maximum={maximum}; p.oracle_max_value={maximum};
    p.min_length={low}; p.oracle_max_length={horizon};
    {limits}
    p.min_index={start}; p.oracle_max_index={min(end, start + 10)};
    p.oracle=[&](const dp::NumericWord& a, size_t k){{
        string input=to_string(k)+" "+dp::detail::encode_numbers(a);
        auto y=worker.query(input);
        trace<<y<<' '<<input<<'\\n';
        return Scalar(y);
    }};
    dp::Options opts;
    opts.seed={args.seed}ULL;
    opts.random_cases=8;
    opts.memory_limit={args.memory}ULL;
    auto result=dp::learn(p,opts);
    if(result.status==dp::Status::OracleError){{cerr<<result.message;return 1;}}
    if (!result) return 0;
    switch (result.model->kernel) {{
        case dp::IndexedKernel::Shift: cout<<"Shift\\n";break;
        case dp::IndexedKernel::OnePlusShift: cout<<"OnePlusShift\\n";break;
        case dp::IndexedKernel::Geometric: cout<<"Geometric\\n";break;
        case dp::IndexedKernel::WeightedChoice: cout<<"WeightedChoice\\n";break;
    }}
    cout<<dp::emit_cpp(result,p);
}}
"""
    )
    binary = compile_unit(adapter, "indexed")
    env = dict(os.environ, NAIVE2DP_CLANG_FORMAT=toolchain()[1])
    result, _ = execute([binary], "", oracle.budget.remaining(), args.memory, "Derivation", 16 << 20, env)
    observations = 0
    with (STATE / "coefficients.txt").open() as stream:
        for row in stream:
            answer, index, *items = map(int, row.split())
            obj = {n: len(items), k: index, a: items}
            require(
                schema.within_small(obj) and schema.domain.legal(obj), "kernel query outside oracle domain"
            )
            oracle.record(obj, schema.answer(str(answer), obj))
            observations += 1
    report["adapter_queries"] = observations
    operation, _, code = result.partition("\n")
    log("indexed", kernel=operation or "none", queries=observations)
    if not operation:
        return []
    if not code.startswith("// naive2dp:"):
        raise Failure("DerivationError", "invalid indexed code")
    return [Kernel(a, k, n, modulus, operation, code)]
