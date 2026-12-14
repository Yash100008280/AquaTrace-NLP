
class ContextComparator:

    @staticmethod
    def compare_field(first, second, field):

        a = first.get(field)
        b = second.get(field)

        if a is None or b is None:
            return "unknown"

        if not str(a).strip() or not str(b).strip():
            return "unknown"

        if str(a).casefold() == str(b).casefold():
            return "same"

        return "different"

    def compare(self, first, second):

        context = {}

        for field in [

            "parameter",
            "normalized_unit",
            "claim_type",
            "location",
            "date",
            "measurement_id"

        ]:

            context[field] = self.compare_field(
                first,
                second,
                field
            )

        # A location extracted from ambiguous
        # context must not be treated as certain.
        if any(

            fact.get("location_status")
            != "single_candidate"

            for fact in [first, second]
        ):

            context["location"] = "unknown"

        # Only compare precise observation dates.
        if any(

            fact.get("date_status")
            != "single_candidate"

            or fact.get("date_precision") != "day"

            for fact in [first, second]
        ):

            context["date"] = "unknown"

        return context
