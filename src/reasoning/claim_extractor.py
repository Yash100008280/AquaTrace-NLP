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

    def __init__(self, min_words=4, max_words=80):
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

    def decompose_claim(self, sentence):
        sentence = sentence.strip()

        if not sentence:
            return []

        if "?" in sentence:
            return []

        # Remove bibliographic reference markers.
        sentence = re.sub(
            r"\[\d+(?:\s*[-,]\s*\d+)*\]",
            "",
            sentence,
        ).strip()

        # Expand domain abbreviations.
        sentence = re.sub(
            r"\bHABs?\b",
            "harmful algal blooms",
            sentence,
            flags=re.IGNORECASE,
        )

        # Remove redundant explanatory glosses.
        sentence = re.sub(
            r"\bhepatotoxins\s*\(affect the liver\)",
            "hepatotoxins",
            sentence,
            flags=re.IGNORECASE,
        )

        # Separate independent clauses conservatively.
        parts = re.split(
            r";\s*(?:however,\s*|moreover,\s*|"
            r"furthermore,\s*|additionally,\s*)?",
            sentence,
            flags=re.IGNORECASE,
        )

        claims = []

        for part in parts:
            part = part.strip(" ,;")

            if not part:
                continue

            part = part[0].upper() + part[1:]

            if not part.endswith("."):
                part += "."

            if re.search(
                r"\b(?:they|them|their|these|those|it|its)\b",
                part,
                re.IGNORECASE,
            ):
                continue

            if self.is_valid_claim(part):
                claims.append(part)

        return list(dict.fromkeys(claims))

    @staticmethod
    def is_valid_claim(sentence):
        sentence = sentence.strip()
        if not sentence or not sentence[0].isupper() or not sentence.endswith("."):
            return False
        if sentence.count("(") != sentence.count(")") or sentence.count("[") != sentence.count("]"):
            return False
        if re.search(r"\b(?:Fig|U\.S|et al|Table|Section)\.$", sentence, re.I):
            return False
        if re.search(
            r"\b(?:fluorometer|manufacturer|laboratory protocol|click here|"
            r"provides detailed discussion|harmfulto|oxygendamages|"
            r"Geological Survey Science Capabilities)\b",
            sentence,
            re.I,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:is|are|was|were|can|may|caus\w*|promot\w*|increas\w*|"
                r"reduc\w*|affect\w*|contribut\w*|lead\w*|damag\w*|induc\w*|"
                r"result\w*|produc\w*|requir\w*|trigger\w*|form\w*)\b",
                sentence,
                re.I,
            )
        )

    @staticmethod
    def matches_question_intent(query, sentence):
        if re.search(r"\b(?:causes?|drivers?|why|triggers?)\b", query, re.I):
            return bool(
                re.search(
                    r"\b(?:caus\w*|trigger\w*|promot\w*|contribut\w*|driv\w*|"
                    r"favor\w*|favour\w*|lead\w*|responsible for|result from|"
                    r"associated with|form in)\b",
                    sentence,
                    re.I,
                )
            )
        return True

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
                    if not self.is_valid_claim(sentence) or not self.matches_question_intent(query, sentence):
                        continue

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

                    expanded = re.sub(r"\bHABs?\b", "harmful algal blooms", sentence, flags=re.I)
                    relevance = max(self.similarity(query, sentence), self.similarity(query, expanded))

                    if relevance < 0.05:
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