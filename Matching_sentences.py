from sentence_transformers import SentenceTransformer, util

# 1. Model එක load කරගැනීම
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. අපේ දත්ත ලැයිස්තුව (Database එක)
corpus = [
    "Fruits are healthy", 
    "Apples are good for health",
    "I have a new car",
    "Orange is orange in color",
    "It is a pumpkin",
    "I love fast driving",
    "Vegetables are good for your body",
    "Orange is a tasty fruit"
]

# Corpus එකේ තියෙන දත්ත Vectors බවට පත් කරගනිමු
corpus_embeddings = model.encode(corpus)

print("--- AI Semantic Search ---")

while True:
    # 3. User ගෙන් search query එක ලබා ගැනීම
    user_query = input("\nEnter what you want to search (or type 'exit' to stop): ")

    if user_query.lower() == 'exit':
        break
        
    print("\nSearching...")
    # 4. User සර්ච් කරපු දේ Vector එකක් බවට හැරවීම
    query_embedding = model.encode(user_query)

    # 5. වඩාත්ම ගැලපෙන ප්‍රතිඵල 2ක් සෙවීම
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=3)

    print(f"\nResults for: '{user_query}'")
    for hit in hits[0]:
        index = hit['corpus_id']
        score = hit['score']
        print(f"-> {corpus[index]} (Match: {score*100:.2f}%)")
