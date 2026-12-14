import re

from src.preprocessing.tokenizer import tokenize


class ClaimExtractor:

    STOPWORDS = {
        "a", "an", "the", "is", "are",
        "was", "were", "of", "in", "on",
        "at", "to", "for", "with", "by",
        "what", "how", "why", "which",
        "does", "do", "did",
    }

    def __init__(self, min_words=6, max_words=80):
        self.min_words = min_words
        self.max_words = max_words

    def keywords(self, text):
        terms = set()

        for token in tokenize(text):
            token = token.lower()

            if token in self.STOPWORDS:
                continue

            # Normalize simple plural forms.
            if (
                len(token) > 4
                and token.endswith("s")
                and not token.endswith(("ss", "us", "is"))
            ):
                token = token[:-1]

            terms.add(token)

        return terms

    def similarity(self, first, second):
        a = self.keywords(first)
        b = self.keywords(second)
        union = a | b

        if not union:
            return 0.0

        return len(a & b) / len(union)

    @staticmethod
    def split_sentences(text):
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
            if sentence.strip()
        ]

    @staticmethod
    def decompose_claim(sentence):
        # Separate independent numerical assertions
        # from preceding qualitative assertions.
        pattern = (
            r"\s+and\s+"
            r"(?=there\s+(?:are|is|were|was)\s+)"
        )

        parts = re.split(
            pattern,
            sentence,
            maxsplit=1,
            flags=re.IGNORECASE,
        )

        if len(parts) == 1:
            return [sentence]

        first = parts[0].strip()
        second = parts[1].strip()

        # Only apply this rule to numerical clauses.
        if not re.search(r"\d", second):
            return [sentence]

        first = first.rstrip(".") + "."

        return [
            first,
            sentence,
        ]

    def extract(self, query, evidence, max_claims=5):
        if max_claims <= 0:
            raise ValueError("max_claims must be positive.")

        candidates = {}

        for document in evidence:
            # Preserve alternative passages from evidence aggregation.
            passages = [document["text"]]
            passages.extend(
                item["text"]
                for item in document.get("retrieval_history", [])
                if item.get("text")
            )

            for passage in dict.fromkeys(passages):
                atomic_sentences = []

                for original_sentence in self.split_sentences(passage):
                    atomic_sentences.extend(
                        self.decompose_claim(original_sentence)
                    )

                for sentence in atomic_sentences:
                    word_count = len(sentence.split())

                    if not (self.min_words <= word_count <= self.max_words):
                        continue

                    if sentence.endswith("?"):
                        continue

                    # Reject navigation and referral sentences.
                    if re.search(
                        r"\b(?:visit|click here|read more|"
                        r"for more information|for information regarding|"
                        r"learn more|as explained above)\b",
                        sentence,
                        flags=re.IGNORECASE,
                    ):
                        continue

                    relevance = self.similarity(query, sentence)

                    if relevance == 0:
                        continue

                    evidence_score = document.get("evidence_score", 0.0)

                    score = (
                        0.6 * relevance
                        + 0.4 * evidence_score
                    )

                    # Prioritize definitions for definition questions.
                    if re.match(
                        r"^\s*(what is|what are|define)\b",
                        query,
                        flags=re.IGNORECASE,
                    ):
                        terms = self.keywords(query)

                        for term in terms:
                            pattern = (
                                rf"\b{re.escape(term)}s?\b"
                                r"(?:\s*,[^,]{1,80},)?"
                                r"\s+(?:is|are|refers to|means)\b"
                            )

                            if re.search(
                                pattern,
                                sentence,
                                flags=re.IGNORECASE,
                            ):
                                score += 0.5
                                break

                    key = " ".join(sentence.casefold().split())

                    origin = {
                        "chunk_id": document["chunk_id"],
                        "source_path": document.get("source_path"),
                        "locator": document.get("locator"),
                    }

                    if key not in candidates:
                        candidates[key] = {
                            "claim": sentence,
                            "claim_score": score,
                            "query_similarity": relevance,
                            "origins": [origin],
                        }
                    else:
                        item = candidates[key]

                        if origin not in item["origins"]:
                            item["origins"].append(origin)

                        item["claim_score"] = max(
                            item["claim_score"],
                            score,
                        )

        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                -item["claim_score"],
                item["claim"],
            ),
        )

        selected = ranked[:max_claims]

        for index, item in enumerate(selected, start=1):
            item["claim_id"] = f"C{index}"
            item["verification_status"] = "unverified"

        return selected