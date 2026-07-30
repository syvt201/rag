import heapq 
import ollama
from vector_database import VectorDatabase

class Retriever:
    def __init__(self, vector_db: VectorDatabase, embedding_model_id: str):
        self.vector_db = vector_db.get_vector_db()
        self.embedding_model = embedding_model_id
        
    def cosine_similarity(self, a, b):
        dot_product = sum(a_i * b_i for a_i, b_i in zip(a, b))
        norm_a = sum(a_i ** 2 for a_i in a) ** 0.5
        norm_b = sum(b_i ** 2 for b_i in b) ** 0.5
        return dot_product / (norm_a * norm_b)

    def retrieve(self, query, top_k=3):
        priority_queue = []
        embedding_query = ollama.embed(model=self.embedding_model, input=query)['embeddings'][0]
        for chunk, embedding in self.vector_db:
            similarity = self.cosine_similarity(embedding_query, embedding)
            heapq.heappush(priority_queue, (similarity, chunk))
            if len(priority_queue) > top_k:
                heapq.heappop(priority_queue)
            
        return priority_queue