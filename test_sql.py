import sqlite3

db = sqlite3.connect("data/database/researchmate.db")

query = """
SELECT
    p.title,
    p.publication_year,
    GROUP_CONCAT(a.full_name, ', ')
FROM papers p
JOIN paper_authors pa ON p.id = pa.paper_id
JOIN authors a ON a.id = pa.author_id
GROUP BY p.id
ORDER BY p.id;
"""

for row in db.execute(query):
    print("\n", row)

db.close()
