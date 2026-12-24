
from src.database.database import SQLDatabase


def main():
    database = SQLDatabase()

    questions = [
        "How many papers are stored in the database?",
        "Which papers were published in 2020?",
        "Who are the authors of Retrieval-Augmented Generation?",
        "What are the publication year and authors of the Transformer paper?",
        "How many papers did each author write?",
        "Which authors contributed to more than one paper?"
    ]

    for index, question in enumerate(questions, start=1):

        print("\n" + "=" * 70)
        print(f"TEST {index}")
        print("=" * 70)

        print("\nQUESTION:")
        print(question)

        result = database.query(question)

        print("\nGENERATED SQL:")
        print(result.get("generated_sql"))

        print("\nRESULT:")
        if result["success"]:
            for row in result["rows"]:
                print(row)

            print("\nSTATUS: SUCCESS")
        else:
            print("\nSTATUS: FAILED")
            print("ERROR:", result["error"])


if __name__ == "__main__":
    main()
