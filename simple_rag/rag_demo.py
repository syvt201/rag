from dataset import load_dataset
from vector_database import VectorDatabase
from retriever import Retriever
import ollama

DATASET_FILE = "cat-facts.txt"
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

dataset = load_dataset(DATASET_FILE)
vector_db = VectorDatabase(EMBEDDING_MODEL)
retriever = Retriever(vector_db, EMBEDDING_MODEL)

for i, chunk in enumerate(dataset):
    vector_db.add_chunk_to_database(chunk)
    print(f"Added chunk {i + 1}/{len(dataset)} to the database", end='\r')

while True:
    input_query = input("Ask me a question or enter QUIT to quit: ")
    if input_query == "QUIT":
        break
    
    retrieved_knowledge = retriever.retrieve(input_query)
    
    print(f"Retrieved knowledge: ")
    for similarity, chunk in retrieved_knowledge:
        print(f" - (similarity: {similarity: .2f}) {chunk}")
    
    instruction_prompt = f'''You are a helpful chatbot.
                            Use only the following pieces of context to answer the question. Don't make up any new information:
                            {'\n'.join([f' - {chunk}' for _, chunk in retrieved_knowledge])}
                        '''
                        
    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {'role': 'system', 'content': instruction_prompt},
            {'role': 'user', 'content': input_query},
        ],
        stream=True,
    )
    
    print('Chatbot response:')
    for chunk in stream:
        print(chunk['message']['content'], end='', flush=True)
    print("\n\n")