import psycopg # PostgreSQL database adapter for Python
from sentence_transformers import SentenceTransformer # Library to convert sentences into vectors (embeddings)
import os
from dotenv import load_dotenv

# Load database credentials from the .env file
load_dotenv()


# 1. Load the AI Model
# 'all-MiniLM-L6-v2' is a lightweight model that converts text into 384-dimensional vectors
print("Loading AI model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Connect to the Docker Database
# We use port 5433 because the local PostgreSQL is using 5432
try:
    # Establish a connection to the PostgreSQL database running in Docker
    conn = psycopg.connect(
        host=os.getenv("DB_HOST"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASS"),
        port=os.getenv("DB_PORT")
    )

    cur = conn.cursor()
    print("Connected to Database successfully!")
except Exception as e:
    print(f"Connection Error: {e}")
    exit()

# 3. List of sentences to be saved in the Database
sentences = [
    "Fruits are healthy",
    "I have a new car",
    "Apples are good for health",
    "Exercises improve your physical strength",
    "Vegetables are a great source of vitamins",
    "The new electric vehicle has a long range",
    "Fast food can lead to health issues",
    "Regular jogging is good for the heart"
]

print("\nSaving data to 'AI_Data' table...")

# Loop through each sentence and save it to the DB
for text in sentences:
    # Convert text into a list of numbers (Vector)
    embedding = model.encode(text).tolist() 
    
    # Insert data while avoiding duplicates using 'ON CONFLICT DO NOTHING'
    cur.execute('''
        INSERT INTO "AI_Data" (content, embedding) 
        VALUES (%s, %s) 
        ON CONFLICT (content) DO NOTHING
    ''', (text, embedding))

conn.commit() # Save the changes to the database
print("All data processed and saved successfully!")

# 4. User Interaction (Search)
print("\n--- AI Semantic Search Initialized ---")
while True:
    # Get the search query from the user
    query = input("\nEnter what you want to search (or type 'exit' to quit): ")

    if query.lower() == 'exit':
        print("Closing the system.")
        break

    # Convert the search query into a vector
    query_embedding = model.encode(query).tolist()

    # Search for the most relevant result in the database using Cosine Similarity (<=>)
    # We use '::vector' to cast the input list as a vector type in PostgreSQL
    cur.execute('''
        SELECT content,  (1 - (embedding <=> %s::vector)) * 100 AS score FROM "AI_Data" 
        ORDER BY embedding <=> %s::vector 
        LIMIT 3
    ''', (query_embedding, query_embedding))
    
    results = cur.fetchall() # Fetch the results from the database query

    # Display the result
    print(f"Top 3 result for: '{query}'")
    if results:
        for i, row in enumerate(results, 1):# row[0] is the content, row[1] is the score
            content = row[0]
            score = row[1]
            print(f"{i}. {content} (Match: {score:.2f}%)") # Print the content and the similarity score in percentage

    else:
        print("No matches found.")

# Close the database connection
cur.close()
conn.close()
