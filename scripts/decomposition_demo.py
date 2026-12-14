
import json

from src.reasoning.query_decomposer import (
    QueryDecomposer
)


def main():

    decomposer = QueryDecomposer(
        max_subqueries=5
    )

    print("\nAquaTrace Query Decomposition")

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = decomposer.decompose(
            query
        )

        print(

            json.dumps(

                result,

                indent=4,

                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
