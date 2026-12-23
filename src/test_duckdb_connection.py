import duckdb

print("Connecting to DuckDB...")

connection = duckdb.connect()

print("Connection established!")

result = connection.execute("SELECT 1").fetchone()

print("Query result:", result)

connection.close()

print("Database connection closed.")