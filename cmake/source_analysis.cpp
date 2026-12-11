// GCC's plugin headers require this include order.
// clang-format off
#include "gcc-plugin.h"
#include "plugin-version.h"
#include "context.h"
#include "tree.h"
#include "tree-pass.h"
#include "gimple.h"
#include "gimple-iterator.h"
#include "function.h"
#include "basic-block.h"
// clang-format on

#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

int plugin_is_GPL_compatible;

namespace {

using std::string;
using std::string_view;

string_view identifier(tree id) {
    return id && TREE_CODE(id) == IDENTIFIER_NODE ? IDENTIFIER_POINTER(id) : "";
}

string_view declaration_name(tree decl) {
    return decl ? identifier(DECL_NAME(decl)) : "";
}

string_view record_name(tree type) {
    while (type && (TREE_CODE(type) == REFERENCE_TYPE || TREE_CODE(type) == POINTER_TYPE))
        type = TREE_TYPE(type);
    if (!type || TREE_CODE(type) != RECORD_TYPE || !TYPE_NAME(type)) return "";
    auto decl = TYPE_NAME(type);
    if (TREE_CODE(decl) != TYPE_DECL) return identifier(decl);
    auto original = DECL_ORIGINAL_TYPE(decl);
    if (original && original != type) return record_name(original);
    return declaration_name(decl);
}

bool from_standard_library(tree decl) {
    for (auto ctx = DECL_CONTEXT(decl); ctx;) {
        if (TREE_CODE(ctx) == NAMESPACE_DECL) {
            auto name = declaration_name(ctx);
            if (name == "std" || name == "__gnu_cxx") return true;
        }
        if (TYPE_P(ctx)) ctx = TYPE_CONTEXT(ctx);
        else if (DECL_P(ctx)) ctx = DECL_CONTEXT(ctx);
        else break;
    }
    return false;
}

string symbol(tree decl) {
    return string(identifier(DECL_ASSEMBLER_NAME(decl)));
}

enum Origin : unsigned {
    Plain = 1,
    Sequence = 2,
    Cursor = 4,
    ElementAddress = 8,
    Element = 16,
    Extent = 32
};

enum Effect : unsigned {
    Equality = 1,
    Order = 2,
    Numeric = 4,
    Opaque = 8,
    Predicate = 16
};

bool comparison(tree_code op) {
    return op == EQ_EXPR || op == NE_EXPR || op == LT_EXPR ||
           op == LE_EXPR || op == GT_EXPR || op == GE_EXPR;
}

bool conversion(tree_code op) {
    return op == NOP_EXPR || op == CONVERT_EXPR || op == VIEW_CONVERT_EXPR;
}

struct Call {
    unsigned origin, effect;
};

struct Facts {
    unsigned effects = 0;
    std::set<long long> constants;
    std::set<string> dependencies;
    std::set<long long> lengths;
};

class Uses {
    tree input;
    std::map<tree, unsigned> origins;

    unsigned origin(tree t) const {
        if (!t) return 0;
        auto found = origins.find(t);
        unsigned v = found == origins.end() ? 0 : found->second;
        switch (TREE_CODE(t)) {
        case SSA_NAME:
            if (SSA_NAME_IS_DEFAULT_DEF(t) && SSA_NAME_VAR(t) == input) return Sequence | v;
            return v;
        case PARM_DECL:
            return (t == input ? Sequence : Plain) | v;
        case ADDR_EXPR:
            return origin(TREE_OPERAND(t, 0));
        case MEM_REF:
        case INDIRECT_REF: {
            auto addr = origin(TREE_OPERAND(t, 0));
            return addr & (ElementAddress | Cursor) ? Element | v : addr | v;
        }
        default:
            return CONSTANT_CLASS_P(t) ? Plain : v;
        }
    }

    void add(tree t, unsigned bits) {
        if (t && bits) origins[t] |= bits;
    }

    Call identify_call(gcall *stmt) const {
        const auto f = gimple_call_fndecl(stmt);
        const auto name = declaration_name(f);
        const auto n = gimple_call_num_args(stmt);
        const auto receiver = n ? origin(gimple_call_arg(stmt, 0)) : 0;
        unsigned args = 0;
        for (unsigned i = 0; i < n; ++i) args |= origin(gimple_call_arg(stmt, i));
        bool standard = f && from_standard_library(f);
        if (standard && (receiver & Sequence)) {
            if (name == "size" || name == "ssize") return {Extent, 0};
            if (name == "empty") return {Plain, 0};
            if (name == "begin" || name == "end" || name == "cbegin" || name == "cend" ||
                name == "data") return {Cursor, 0};
            if (name == "operator[]" || name == "at" || name == "front" || name == "back") {
                auto address = gimple_call_lhs(stmt);
                auto type = address ? TREE_TYPE(address) : nullptr;
                auto via_address = type && (POINTER_TYPE_P(type) || TREE_CODE(type) == REFERENCE_TYPE);
                unsigned access = n > 1 && (origin(gimple_call_arg(stmt, 1)) & Element) ? Numeric : 0;
                return {via_address ? ElementAddress : Element, access};
            }
        }
        if (standard && (receiver & Cursor)) {
            if (name == "operator*" || name == "operator->" || name == "operator[]") return {ElementAddress, 0};
            if (name == "operator++" || name == "operator--" || name == "operator+") return {Cursor, 0};
            if (name == "operator==" || name == "operator!=" || name == "operator<=>" ||
                name == "operator-" || name == "distance") return {Plain, 0};
        }
        if (args & (Element | ElementAddress | Cursor | Sequence)) return {0, Opaque};
        return {0, 0};
    }

    void propagate(gimple *stmt) {
        switch (gimple_code(stmt)) {
        case GIMPLE_PHI: {
            auto phi = as_a<gphi *>(stmt);
            for (unsigned i = 0; i < gimple_phi_num_args(phi); ++i)
                add(gimple_phi_result(phi), origin(gimple_phi_arg_def(phi, i)));
            break;
        }
        case GIMPLE_CALL: {
            auto call = as_a<gcall *>(stmt);
            add(gimple_call_lhs(call), identify_call(call).origin);
            break;
        }
        case GIMPLE_ASSIGN: {
            auto op = gimple_assign_rhs_code(stmt);
            auto a = origin(gimple_assign_rhs1(stmt)), b = origin(gimple_assign_rhs2(stmt));
            auto lhs = gimple_assign_lhs(stmt);
            if (comparison(op) || TREE_CODE(TREE_TYPE(lhs)) == BOOLEAN_TYPE) add(lhs, Plain);
            else add(lhs, a | b | origin(gimple_assign_rhs3(stmt)));
            break;
        }
        default:
            break;
        }
    }

    unsigned compare(tree_code op, tree lhs, tree rhs, Facts& facts) const {
        auto a = origin(lhs), b = origin(rhs);
        if ((a | b) & Extent) {
            tree bound = a & Extent ? rhs : lhs;
            if (bound && TREE_CODE(bound) == INTEGER_CST && tree_fits_shwi_p(bound) && facts.lengths.size() < 16)
                facts.lengths.insert(tree_to_shwi(bound));
        }
        if (!((a | b) & Element)) return 0;
        if (a == Element && b == Element) return op == EQ_EXPR || op == NE_EXPR ? Equality : Order;
        tree constant = (a & Element) ? rhs : lhs;
        if (constant && TREE_CODE(constant) == INTEGER_CST && tree_fits_shwi_p(constant)) {
            auto x = tree_to_shwi(constant);
            if (facts.constants.size() < 16 || facts.constants.count(x)) {
                facts.constants.insert(x);
                return Predicate;
            }
        }
        return Numeric;
    }

    unsigned effect(gimple *stmt, Facts& facts) const {
        switch (gimple_code(stmt)) {
        case GIMPLE_CALL:
            return identify_call(as_a<gcall *>(stmt)).effect;
        case GIMPLE_COND:
            return compare(gimple_cond_code(stmt), gimple_cond_lhs(stmt), gimple_cond_rhs(stmt), facts);
        case GIMPLE_ASSIGN: {
            auto op = gimple_assign_rhs_code(stmt);
            auto a = origin(gimple_assign_rhs1(stmt)), b = origin(gimple_assign_rhs2(stmt));
            if (comparison(op)) return compare(op, gimple_assign_rhs1(stmt), gimple_assign_rhs2(stmt), facts);
            if (!((a | b | origin(gimple_assign_rhs3(stmt))) & (Element | ElementAddress))) return 0;
            auto lhs = gimple_assign_lhs(stmt);
            if (TREE_CODE(lhs) != SSA_NAME && TREE_CODE(lhs) != VAR_DECL) return Opaque;
            if (conversion(op) || get_gimple_rhs_class(op) == GIMPLE_SINGLE_RHS) return 0;
            return Numeric;
        }
        case GIMPLE_RETURN:
            return origin(gimple_return_retval(as_a<greturn *>(stmt))) & Element ? Numeric : 0;
        case GIMPLE_SWITCH:
            return origin(gimple_switch_index(as_a<gswitch *>(stmt))) & Element ? Numeric : 0;
        case GIMPLE_ASM:
            return Opaque;
        default:
            return 0;
        }
    }

  public:
    explicit Uses(tree input)
        : input(input) {
    }

    Facts inspect(const std::vector<gimple *>& stmts) {
        // SSA dependencies can go backwards around loops. Iterate to the least fixed point.
        for (;;) {
            auto previous = origins;
            for (auto stmt : stmts) propagate(stmt);
            if (origins == previous) break;
        }
        Facts facts;
        for (auto stmt : stmts) {
            facts.effects |= effect(stmt, facts);
            if (is_gimple_call(stmt)) {
                auto call = as_a<gcall *>(stmt);
                if (!gimple_call_num_args(call) || !(origin(gimple_call_arg(call, 0)) & (Sequence | Cursor))) continue;
                auto method = declaration_name(gimple_call_fndecl(call));
                if (method == "size" || method == "empty") facts.dependencies.insert("extent");
                if (method == "begin" || method == "end") facts.dependencies.insert("iteration");
                if (method == "at" || method == "operator[]") facts.dependencies.insert("index");
            } else if (gimple_code(stmt) == GIMPLE_ASSIGN && (origin(gimple_assign_lhs(stmt)) & Element) &&
                       TREE_CODE(gimple_assign_lhs(stmt)) == MEM_REF) facts.dependencies.insert("element-write");
            else if (gimple_code(stmt) == GIMPLE_RETURN && (origin(gimple_return_retval(as_a<greturn *>(stmt))) & Element))
                facts.dependencies.insert("element-result");
        }
        return facts;
    }
};

const pass_data data{GIMPLE_PASS, "naive2dp_analysis", OPTGROUP_NONE, TV_NONE, PROP_ssa, 0, 0, 0, 0};

const char *output = nullptr;
std::map<string, Facts> functions;
std::set<string> oracles;
bool indirect_oracle = false;

bool automatic_run(tree f) {
    if (!f || declaration_name(f) != "run") return false;
    const auto ctx = DECL_CONTEXT(f);
    if (!ctx || TREE_CODE(ctx) != NAMESPACE_DECL || declaration_name(ctx) != "naive2dp") return false;
    auto args = DECL_ARGUMENTS(f);
    if (!args || !DECL_CHAIN(args)) return false;
    auto spec = record_name(TREE_TYPE(DECL_CHAIN(args)));
    return spec == "ArrayInput" || spec == "TextInput" || spec == "QueryInput" || spec == "IndexedTextInput";
}

struct Analysis : gimple_opt_pass {
    explicit Analysis(gcc::context *ctx)
        : gimple_opt_pass(data, ctx) {
    }

    unsigned int execute(function *fn) override {
        if (!DECL_SOURCE_FILE(fn->decl) || string_view(DECL_SOURCE_FILE(fn->decl)) != main_input_filename)
            return 0;
        std::vector<gimple *> stmts;
        basic_block bb;
        FOR_EACH_BB_FN(bb, fn) {
            for (auto it = gsi_start_phis(bb); !gsi_end_p(it); gsi_next(&it)) stmts.push_back(gsi_stmt(it));
            for (auto it = gsi_start_bb(bb); !gsi_end_p(it); gsi_next(&it)) {
                auto stmt = gsi_stmt(it);
                stmts.push_back(stmt);
                if (is_gimple_call(stmt) && automatic_run(gimple_call_fndecl(stmt))) {
                    tree target = gimple_call_arg(stmt, 0);
                    if (TREE_CODE(target) == ADDR_EXPR && TREE_CODE(TREE_OPERAND(target, 0)) == FUNCTION_DECL)
                        oracles.insert(symbol(TREE_OPERAND(target, 0)));
                    else indirect_oracle = true;
                }
            }
        }
        auto arg = DECL_ARGUMENTS(fn->decl);
        if (arg) {
            auto type = record_name(TREE_TYPE(arg));
            if (type == "vector" || type == "span" || type == "basic_string" || type == "basic_string_view") functions[symbol(fn->decl)] = Uses(arg).inspect(stmts);
        }
        return 0;
    }
};

void finish(void *, void *) {
    const char *hint = "unknown";
    const Facts *facts = nullptr;
    if (!indirect_oracle && oracles.size() == 1) {
        auto it = functions.find(*oracles.begin());
        if (it != functions.end()) {
            facts = &it->second;
            auto flags = facts->effects;
            if (!(flags & Opaque)) {
                if (flags == Predicate) hint = "partition";
                else if (flags & (Numeric | Predicate)) hint = "numeric";
                else if (flags & Order) hint = "order";
                else if (flags & Equality) hint = "equality";
            }
        }
    }
    if (auto f = std::fopen(output, "w")) {
        std::fprintf(f, "%s\n", hint);
        if (facts) {
            for (auto x : facts->constants) std::fprintf(f, "%lld\n", x);
            for (auto n : facts->lengths) std::fprintf(f, "length %lld\n", n);
            for (auto& fact : facts->dependencies) std::fprintf(f, "fact %s\n", fact.c_str());
            for (auto item : {std::pair{Equality, "equality"}, std::pair{Order, "order"}, std::pair{Numeric, "arithmetic"}, std::pair{Opaque, "opaque"}})
                if (facts->effects & item.first) std::fprintf(f, "fact %s\n", item.second);
        }
        std::fclose(f);
    }
}

} // namespace

int plugin_init(plugin_name_args *plugin, plugin_gcc_version *version) {
    if (!plugin_default_version_check(version, &gcc_version)) return 1;
    for (int i = 0; i < plugin->argc; ++i)
        if (string_view(plugin->argv[i].key) == "output") output = plugin->argv[i].value;
    if (!output) return 1;
    register_pass_info pass{new Analysis(g), "ssa", 1, PASS_POS_INSERT_AFTER};
    register_callback(plugin->base_name, PLUGIN_PASS_MANAGER_SETUP, nullptr, &pass);
    register_callback(plugin->base_name, PLUGIN_FINISH, finish, nullptr);
    return 0;
}
