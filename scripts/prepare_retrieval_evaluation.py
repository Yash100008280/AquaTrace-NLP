
import json
import csv
import random

from pathlib import Path

from src.retrieval.adaptive_retriever import (
    AdaptiveRetriever
)

from src.retrieval.search import load_chunks


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "evaluation" / "retrieval"


QUESTIONS = {

    "EXACT": [

        "microcystin",

        "chlorophyll-a",

        "eutrophication",

        "hypoxia",

        "Maumee River",

        "total phosphorus",

        "cyanobacteria",

        "Microcystis aeruginosa",

        "dissolved oxygen",

        "Lake Erie Action Plan"
    ],

    "SEMANTIC": [

        "What are harmful algal blooms?",

        "Why are cyanobacterial blooms dangerous?",

        "How can drinking water become contaminated?",

        "Explain nutrient enrichment in freshwater lakes.",

        "What are the health effects of algal toxins?",

        "How can harmful algal blooms be prevented?",

        "Explain the environmental effects of hypoxia.",

        "How are algal blooms monitored?",

        "What is the purpose of bloom forecasting?",

        "Why is Lake Erie vulnerable to algal blooms?"
    ],

    "RELATIONSHIP": [

        "How does phosphorus contribute to algal blooms?",

        "How does agricultural runoff affect Lake Erie?",

        "What is the relationship between algae and oxygen?",

        "How does nitrogen influence cyanobacterial growth?",

        "How does water temperature affect bloom development?",

        "Which organisms produce microcystin?",

        "How do conservation practices reduce nutrient loading?",

        "How does rainfall affect agricultural runoff?",

        "Which organizations monitor harmful algal blooms?",

        "How do harmful algal blooms affect aquatic ecosystems?"
    ],

    "TEMPORAL": [

        "Find phosphorus measurements in 2020.",

        "Find phosphorus measurements in 2021.",

        "Find phosphorus measurements in 2022.",

        "Find phosphorus measurements in 2023.",

        "Find nitrogen measurements in 2020.",

        "Find nitrogen measurements in 2023.",

        "Find monitoring information from 2022.",

        "Find bloom forecasting information from 2023.",

        "Find water quality observations between 2020 and 2023.",

        "Find Lake Erie mitigation policy information from 2025."
    ],

    "NUMERICAL": [

        "Find phosphorus concentrations above 0.1 mg/L.",

        "Find phosphorus concentrations below 1 mg/L.",

        "Find nitrogen concentrations above 1 mg/L.",

        "Find dissolved oxygen below 2 mg/L.",

        "Find dissolved oxygen above 5 mg/L.",

        "Find water temperatures above 20 °C.",

        "Find phosphorus concentrations above 500 µg/L.",

        "Find chlorophyll-a concentration measurements.",

        "Find microcystin concentration measurements.",

        "Find total phosphorus measurements in mg/L."
    ],

    "COMPLEX": [

        "Compare the roles of nitrogen and phosphorus in bloom formation.",

        "Investigate the relationship between agriculture and Lake Erie water quality.",

        "Compare monitoring and forecasting approaches for harmful algal blooms.",

        "Compare the environmental and human health impacts of algal blooms.",

        "Investigate phosphorus reduction strategies across multiple sources.",

        "Compare phosphorus measurements in 2022 and 2023.",

        "Explain how agricultural runoff can lead to oxygen depletion.",

        "Investigate how harmful algal blooms can affect drinking water safety.",

        "Compare evidence about nutrient loading and bloom severity.",

        "Investigate how monitoring supports mitigation policy."
    ]
}


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    queries_path = OUTPUT / "queries.json"

    annotation_path = (
        OUTPUT / "relevance_annotations.csv"
    )

    if queries_path.exists() or annotation_path.exists():

        raise FileExistsError(
            "Evaluation files already exist. "
            "Back them up before regenerating."
        )

    retriever = AdaptiveRetriever()

    chunks = {

        chunk["chunk_id"]: chunk

        for chunk in load_chunks()
    }

    queries = []

    rows = []

    random_generator = random.Random(42)

    counter = 0

    for category, questions in QUESTIONS.items():

        for question in questions:

            counter += 1

            query_id = f"Q{counter:03d}"

            queries.append({

                "query_id": query_id,

                "query": question,

                "category": category,

                "review_status": "pending"
            })

            response = retriever.search(

                question,

                mode="all",

                top_k=20,

                candidate_k=20
            )

            if response["errors"]:

                raise RuntimeError(
                    f"{query_id}: "
                    f"{response['errors']}"
                )

            pool = {}

            for execution in (
                response["executions"].values()
            ):

                for result in execution["results"]:

                    chunk_id = result["chunk_id"]

                    if chunk_id not in chunks:

                        raise KeyError(chunk_id)

                    pool[chunk_id] = chunks[chunk_id]

            candidates = list(pool.values())

            random_generator.shuffle(candidates)

            for candidate in candidates:

                rows.append({

                    "query_id": query_id,

                    "category": category,

                    "query": question,

                    "chunk_id": candidate["chunk_id"],

                    "source_path": candidate["source_path"],

                    "locator": candidate["locator"],

                    "text": candidate["text"],

                    "relevance": "",

                    "notes": ""
                })

            print(

                query_id,

                category,

                "Candidates:", len(candidates)
            )

    with queries_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            queries,
            file,
            indent=2,
            ensure_ascii=False
        )

    with annotation_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[

                "query_id",

                "category",

                "query",

                "chunk_id",

                "source_path",

                "locator",

                "text",

                "relevance",

                "notes"
            ]
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\nQuestions:", len(queries))

    print("Annotation rows:", len(rows))

    print("Saved:", queries_path)

    print("Saved:", annotation_path)


if __name__ == "__main__":

    main()
