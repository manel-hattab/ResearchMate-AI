import sqlite3

db = sqlite3.connect("data/database/researchmate.db")

query = """
SELECT p.title, p.publication_year
FROM papers p
JOIN paper_authors pa ON p.id = pa.paper_id
JOIN authors a ON a.id = pa.author_id
WHERE a.full_name LIKE ?;
"""

results = db.execute(query, ("%Patrick Lewis%",)).fetchall()

print("Publications de Patrick Lewis :")
for row in results:
    print(row)

db.close()
