import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from app.agent.utils import clean_text
from sentence_transformers import SentenceTransformer
load_dotenv()

llm_groq=ChatGroq(model="openai/gpt-oss-120b",api_key=os.getenv("GROQ_API_KEY"))
embedding=SentenceTransformer("all-MiniLM-L6-v2")



def News_Ingestion_Agent(dataset:dict)->dict:
    """This agent is to insert the data into the state of the graph with clean format 
    """
    stories=[]
    
    for data in dataset:
        
        stories.append({
            "id": data["id"] if hasattr(data,'id') else None,
            "source": data["source"] if hasattr(data,'=ource') else None,
            "url": data["url"] if hasattr(data,'url') else None,
            "title": clean_text(data["title"] if hasattr(data,'title') else None),
            "body": clean_text(data["body"] if hasattr(data,'body') else None),
            "published_at": data["published_at"] if hasattr(data,'published_at') else None,
        })
    
    return {"stories":stories}

def Deduplication_Agent(state:dict)->dict:  
    titles = state["stories"]["title"]
    ids = state["stories"]["id"]

   
    embedding_vectors = embedding.encode(titles)
    similarity_matrix = embedding.similarity(titles, titles)

    duplicate_ids = set()

    for i in range(len(titles)):
        for j in range(i + 1, len(titles)):  
            if similarity_matrix[i][j] > 0.95:   # threshold for similarity
                duplicate_ids.add(ids[j])  # store duplicate's ID

    
    if duplicate_ids:
        
        filtered_titles = []
        filtered_ids = []

        for title, sid in zip(titles, ids):
            if sid not in duplicate_ids:
                filtered_titles.append(title)
                filtered_ids.append(sid)

        state["stories"]["title"] = filtered_titles
        state["stories"]["id"] = filtered_ids

    return state
    

def Entity_Extraction_Agent():
    pass

def Stock_Impact_Analysis_Agent():
    pass

def Storage_Indexing_Agent():
    pass

def Query_Processing_Agent():
    pass