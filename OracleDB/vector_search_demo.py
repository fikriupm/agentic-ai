"""
Oracle AI Vector Search Demo
============================
Search products by meaning, not by keywords.

  1. Load an embedding model on your Mac (all-MiniLM-L6-v2, 384 numbers per vector).
  2. Connect to Oracle Database 23ai Free (runs in Docker).
  3. Create a table with a VECTOR column.
  4. Insert 10 products. Each description becomes a vector.
  5. Similarity search: "gear for exercising at home".
  6. Vector + SQL WHERE: "protection for water sports" AND price < 100.

The video puts the password in the code. We read it from .env instead:
  ORACLE_DB_PASSWORD=...

Run:  uv run --isolated --no-project --python 3.12 --with oracledb --with sentence-transformers --with python-dotenv python OracleDB/vector_search_demo.py
"""
import array
import os

import oracledb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# 1. Load an embedding model locally
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Connect to Oracle Database
conn = oracledb.connect(
    user="vector_user",
    password=os.environ["ORACLE_DB_PASSWORD"],  # video: password="vector123"
    dsn="localhost:1521/FREEPDB1",
)

# 3. Create a table with a VECTOR column
with conn.cursor() as cur:
    try:
        cur.execute("DROP TABLE products PURGE")
    except oracledb.DatabaseError:
        pass  # Table doesn't exist yet - that's fine
    cur.execute("""
        CREATE TABLE products (
            id        NUMBER PRIMARY KEY,
            name      VARCHAR2(200),
            descr     VARCHAR2(4000),
            price     NUMBER,
            category  VARCHAR2(100),
            embedding VECTOR(384, FLOAT32)
        )
    """)

# 4. Insert sample data with embeddings
products = [
    (1, "Running Shoes", "Lightweight trail running shoes with cushioned sole", 89.99, "Footwear"),
    (2, "Hiking Boots", "Waterproof leather hiking boots for mountain terrain", 149.99, "Footwear"),
    (3, "Tennis Racket", "Professional carbon fiber tennis racket, 300g", 199.99, "Sports"),
    (4, "Yoga Mat", "Non-slip exercise yoga mat, 6mm thick, eco-friendly", 29.99, "Fitness"),
    (5, "Basketball", "Official size indoor-outdoor composite basketball", 34.99, "Sports"),
    (6, "Climbing Harness", "Adjustable rock climbing safety harness with gear loops", 79.99, "Outdoor"),
    (7, "Swimming Goggles", "Anti-fog UV protection competition swim goggles", 24.99, "Aquatics"),
    (8, "Cycling Helmet", "Aerodynamic road bike helmet with ventilation", 69.99, "Cycling"),
    (9, "Camping Tent", "Two-person waterproof dome tent for backpacking", 129.99, "Outdoor"),
    (10, "Fitness Tracker", "Wrist-worn heart rate and step counter smart band", 49.99, "Electronics"),
]

with conn.cursor() as cur:
    for pid, name, descr, price, category in products:
        # Generate embedding from the description text
        embedding = model.encode(descr)

        # Convert numpy array → Python array.array (required by python-oracledb)
        vec = array.array("f", embedding.tolist())

        cur.execute(
            "INSERT INTO products (id, name, descr, price, category, embedding) "
            "VALUES (:1, :2, :3, :4, :5, :6)",
            [pid, name, descr, price, category, vec],
        )
    conn.commit()
print(f"Inserted {len(products)} products with embeddings.\n")

# 5. Similarity Search (Exact)
# Find the 3 most similar products to a natural-language query.
query = "gear for exercising at home"
query_vec = array.array("f", model.encode(query).tolist())

print(f"{'=' * 60}")
print("  SIMILARITY SEARCH")
print(f"  Query: '{query}'")
print("  (No product contains 'gear', 'exercising', or 'home')")
print(f"{'=' * 60}")

with conn.cursor() as cur:
    cur.execute(
        """
        SELECT name, descr, price,
               VECTOR_DISTANCE(embedding, :qvec, COSINE) AS distance
        FROM   products
        ORDER BY VECTOR_DISTANCE(embedding, :qvec, COSINE)
        FETCH FIRST 3 ROWS ONLY
        """,
        {"qvec": query_vec},
    )
    for name, descr, price, dist in cur:
        print(f"\n  {name} (${price:.2f})")
        print(f"    {descr}")
        print(f"    Cosine Distance: {dist:.4f}")

# 6. Vector + Relational Search
# Oracle's superpower: combine semantic search with SQL WHERE clauses.
# Find similar products that are ALSO under $100.
query2 = "protection for water sports"
query_vec2 = array.array("f", model.encode(query2).tolist())

print(f"\n\n{'=' * 60}")
print("  COMBINED VECTOR + RELATIONAL SEARCH")
print(f"  Query: '{query2}' WHERE price < 100")
print("  (No product mentions 'protection' or 'water sports')")
print(f"{'=' * 60}")

with conn.cursor() as cur:
    cur.execute(
        """
        SELECT name, descr, price, category,
               VECTOR_DISTANCE(embedding, :qvec, COSINE) AS distance
        FROM   products
        WHERE  price < 100
        ORDER BY VECTOR_DISTANCE(embedding, :qvec, COSINE)
        FETCH FIRST 5 ROWS ONLY
        """,
        {"qvec": query_vec2},
    )
    for name, descr, price, category, dist in cur:
        print(f"\n  {name} (${price:.2f}) [{category}]")
        print(f"    {descr}")
        print(f"    Cosine Distance: {dist:.4f}")

conn.close()
