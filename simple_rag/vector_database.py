import ollama

class VectorDatabase:
    def __init__(self, embedding_model_id):
        self.embedding_model = embedding_model_id
        self.__vector_db = []
        
    def add_chunk_to_database(self, chunk):
        embedding_vector = ollama.embed(model=self.embedding_model, input=chunk)['embeddings'][0]
        self.__vector_db.append((chunk, embedding_vector))
    
    def get_vector_db(self):
        return self.__vector_db