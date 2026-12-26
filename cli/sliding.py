"""Emit a single pass for any number of additive statistics of equal-width intervals."""


def sliding_cpp(terms, initial, update, *, circular=False):
    """Each term maps an array index to the contribution at that position."""
    declarations = "".join(f"long long {name}=0;" for name in terms)

    def change(op, index):
        return "".join(f"{name}{op}={term(index)};" for name, term in terms.items())

    incoming = "(l+k)%n" if circular else "l+k"
    steps = "n-1" if circular else "n-k"
    body = change("+", "i")
    if len(terms) > 1:
        body = "{" + body + "}"
    fill = f"for(int i=0;i<k;++i){body}" if terms else ""
    return f"""{declarations}
        {fill}
        {initial}
        // 左端を除き、右端を加えて同じ長さの区間を順に調べる。
        for(int l=0;l<{steps};++l){{
            {change("-", "l")}
            {change("+", incoming)}
            {update}
        }}
    """
