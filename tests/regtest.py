from dotenv import load_dotenv; load_dotenv()
from src.rag.retriever import InvestmentGuideRAG

rag = InvestmentGuideRAG()
print('Backend:', 'SentenceTransformer (Dense)' if rag._embedder else 'Scikit-Learn TF-IDF')
print('Gemini Synthesis:', 'Active' if rag._client else 'Offline (Raw Passages)')
print('Indexed Chunks:', len(rag.documents))
print('-' * 50)

queries = [
    'How does inflation affect my goals?',          # Direct match
    'How much money should I keep for a rainy day?', # Semantic/synonym match -> Emergency Fund
    'What is the cricket score today?',              # Out-of-domain -> should return 0 sources
    'do we need insurance ? what are its benefits',
    'Can mutual fund be used as saving tool ?'
]

for q in queries:
    res = rag.retrieve(q, top_k=2)
    print(f'Q: {q}')
    print(f'   Top Score: {res.top_score} | Matches: {[s["title"] for s in res.sources]}')
