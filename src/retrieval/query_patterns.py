
INTENT_PATTERNS = {

    "RELATIONSHIP": (
        r"\b(cause|causes|caused|affect|affects|"
        r"influence|impact|relationship|related|"
        r"contribute|contributes|promote|promotes|"
        r"lead to|result in|monitor|monitors)\b"
    ),

    "TEMPORAL": (
        r"\b(when|before|after|during|between|"
        r"historical|recent|trend|annual|monthly|"
        r"over time|last year)\b"
    ),

    "NUMERICAL": (
        r"\b(how much|how many|concentration|"
        r"measurement|measurements|value|values|"
        r"level|levels|average|maximum|minimum|"
        r"greater than|less than|above|below)\b"
    ),

    "COMPLEX": (
        r"\b(compare|comparison|contrast|"
        r"contradiction|contradictions|conflicting|"
        r"difference|differences|investigate|"
        r"multiple sources|across documents)\b"
    ),

    "SEMANTIC": (
        r"\b(what|why|how|explain|describe|"
        r"summarize|understand|meaning)\b"
    )
}
