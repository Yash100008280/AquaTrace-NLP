
import math

from itertools import combinations

from src.reasoning.context_comparator import (
    ContextComparator
)


class ContradictionDetector:

    def __init__(
        self,
        relative_tolerance=0.01,
        absolute_tolerance=1e-9,
        nli_model=None
    ):

        for value in [
            relative_tolerance,
            absolute_tolerance
        ]:

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Invalid numerical tolerance."
                )

        self.relative_tolerance = relative_tolerance

        self.absolute_tolerance = absolute_tolerance

        self.context_comparator = ContextComparator()

        self.nli_model = nli_model

    def compare_measurements(self, first, second):

        context = self.context_comparator.compare(
            first,
            second
        )

        result = {

            "fact_a": first.get("fact_id"),

            "fact_b": second.get("fact_id"),

            "context": context,

            "absolute_difference": None,

            "verification_status": "unverified",

            "source_a": first.get("source_path"),

            "source_b": second.get("source_path")
        }

        def decision(label, reason):

            return {

                **result,

                "label": label,

                "reason": reason
            }

        # Step 1: Compare scientific parameters,
        # units and claim types.
        for field in [

            "parameter",
            "normalized_unit",
            "claim_type"
        ]:

            if context[field] == "different":

                return decision(

                    "NOT_COMPARABLE",

                    f"Different {field}."
                )

            if context[field] == "unknown":

                return decision(

                    "INSUFFICIENT_CONTEXT",

                    f"Missing {field}."
                )

        # Only compare point measurement candidates.
        if first.get("claim_type") != "measurement_candidate":

            return decision(

                "NOT_COMPARABLE",

                "Claims are not measurement candidates."
            )

        # Step 2: Compare observation context.
        for field in [

            "location",
            "date",
            "measurement_id"
        ]:

            if context[field] == "different":

                return decision(

                    "CONTEXT_DIFFERENCE",

                    f"Different {field}."
                )

        # Step 3: Exclude ranges and inequalities.
        for fact in [first, second]:

            if (

                fact.get("operator") != "="

                or fact.get("upper_value") is not None
            ):

                return decision(

                    "NOT_COMPARABLE",

                    "Range or inequality requires "
                    "interval reasoning."
                )

        # Step 4: Validate normalized values.
        try:

            a = float(first["normalized_value"])

            b = float(second["normalized_value"])

        except (KeyError, TypeError, ValueError):

            return decision(

                "INSUFFICIENT_CONTEXT",

                "Missing or invalid numerical values."
            )

        if not math.isfinite(a) or not math.isfinite(b):

            return decision(

                "INSUFFICIENT_CONTEXT",

                "Non-finite numerical values."
            )

        result["absolute_difference"] = abs(a - b)

        close = math.isclose(

            a,

            b,

            rel_tol=self.relative_tolerance,

            abs_tol=self.absolute_tolerance
        )

        result["numerically_close"] = close

        # Step 5: Establish measurement identity.
        same_event = all(

            context[field] == "same"

            for field in [

                "location",
                "date",
                "measurement_id"
            ]
        )

        if close:

            if same_event:

                return decision(

                    "EQUIVALENT",

                    "Same identified event and "
                    "numerically close values."
                )

            return decision(

                "NUMERICAL_AGREEMENT",

                "Values agree, but measurement "
                "identity is uncertain."
            )

        if not same_event:

            return decision(

                "INSUFFICIENT_CONTEXT",

                "Different values without sufficient "
                "evidence of the same measurement event."
            )

        return decision(

            "POTENTIAL_CONTRADICTION",

            "Different values for the same "
            "identified measurement event."
        )

    def compare_text(
        self,
        premise,
        hypothesis,
        threshold=0.9
    ):

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        # Lazy loading: only load NLI when needed.
        if self.nli_model is None:

            from src.language_understanding.nli import (
                InferenceModel
            )

            self.nli_model = InferenceModel()

        forward = self.nli_model.compare(

            premise,

            hypothesis
        )

        reverse = self.nli_model.compare(

            hypothesis,

            premise
        )

        forward_score = forward["scores"][
            "contradiction"
        ]

        reverse_score = reverse["scores"][
            "contradiction"
        ]

        score = min(
            forward_score,
            reverse_score
        )

        truncated = (

            forward.get("truncated", False)

            or reverse.get("truncated", False)
        )

        if truncated:

            label = "INSUFFICIENT_CONTEXT"

        elif score >= threshold:

            label = "POTENTIAL_TEXT_CONTRADICTION"

        else:

            label = "NO_STRONG_CONTRADICTION_SIGNAL"

        return {

            "premise": premise,

            "hypothesis": hypothesis,

            "label": label,

            "contradiction_score": score,

            "forward": forward,

            "reverse": reverse,

            "truncated": truncated,

            "verification_status": "unverified"
        }

    def scan_measurements(
        self,
        facts,
        max_pairs=500
    ):

        if max_pairs <= 0:

            raise ValueError(
                "max_pairs must be positive."
            )

        comparisons = []

        examined = 0

        truncated = False

        for first, second in combinations(facts, 2):

            # Skip obviously unrelated parameters.
            if first.get("parameter") != second.get("parameter"):
                continue

            if examined >= max_pairs:

                truncated = True

                break

            examined += 1

            comparisons.append(

                self.compare_measurements(
                    first,
                    second
                )
            )

        conflicts = [

            item

            for item in comparisons

            if item["label"]
            == "POTENTIAL_CONTRADICTION"
        ]

        return {

            "examined_pairs": examined,

            "comparisons": comparisons,

            "potential_conflicts": conflicts,

            "conflict_count": len(conflicts),

            "truncated": truncated
        }
