from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

# ඉංග්‍රීසි වාක්‍ය පාවිච්චි කරමු (Error එක නැති කරගන්න)
sentences = [
    "Fruits are healthy", 
    "Apples are good for health",
    "I have a new car",
    "Orange is orange in color",
    "It is a pumpkin" 
]

embeddings = model.encode(sentences)

# සමානකම් බලමු
sim1 = util.cos_sim(embeddings[0], embeddings[1])
sim2 = util.cos_sim(embeddings[0], embeddings[2])
sim3 = util.cos_sim(embeddings[1], embeddings[2])
sim4 = util.cos_sim(embeddings[0], embeddings[3])
sim5 = util.cos_sim(embeddings[2], embeddings[4])
sim6 = util.cos_sim(embeddings[3], embeddings[4])

# සිංහල අකුරු නැතුව print කරලා බලමු
print("Similarity between 1 and 2:", sim1.item())
print("Similarity between 1 and 3:", sim2.item())
print("Similarity between 2 and 3:", sim3.item())
print("Similarity between 1 and 4:", sim4.item())
print("Similarity between 3 and 5:", sim5.item())
print("Similarity between 4 and 5:", sim6.item())
