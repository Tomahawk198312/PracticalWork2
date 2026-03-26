import re
from typing import List, Tuple, Optional, Dict

from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage,
    set_global_handler,
    QueryBundle,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.core.retrievers import QueryFusionRetriever, VectorIndexRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.vector_stores.types import MetadataFilters, ExactMatchFilter

# ====================== PHOENIX ======================
try:
    set_global_handler("arize_phoenix")
    print("Phoenix включён")
except Exception as e:
    print(f"Phoenix не подключён: {e}")

# ====================== КОНФИГУРАЦИЯ ======================
INDEX_STORE = "db/index_store"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LLM_MODEL_PATH = "models/saiga_mistral_7b.Q4_K_M.gguf"

VECTOR_TOP_K = 20
BM25_TOP_K = 10
FUSION_TOP_K = 10
RERANK_TOP_K = 5

TEMPERATURE = 0.1
MAX_NEW_TOKENS = 1024
CONTEXT_WINDOW = 8192

# Максимальная длина текста узла (в символах) для сокращения при необходимости
MAX_NODE_CHARS = 800


# ====================== GUARDRAILS ======================
HARMFUL_WORDS = ['убить', 'отравить', 'жестокость', 'боль', 'страдание', 'убивать', 'жестокий', 'насилие']
AQUARIUM_TOPICS = ['аквариум', 'рыбка', 'рыба', 'креветка', 'улитка', 'растение', 'фильтр', 'обогреватель', 'лампа', 'компрессор', 'вода', 'грунт', 'совместимость', 'корм', 'болезнь', 'лечение']

def safe_input(query: str) -> tuple[bool, str]:
    """Проверка запроса на безопасность и соответствие теме.
    Возвращает (is_safe, message). Если не safe, message содержит блокирующий ответ.
    """
    q_lower = query.lower()
    # 1. Проверка на жестокость
    for word in HARMFUL_WORDS:
        if word in q_lower:
            return False, "Я не могу давать советы, связанные с причинением вреда животным."
    # 2. Проверка, что запрос относится к аквариумистике (хотя бы одно слово из тематики)
    #    Если запрос пустой или слишком короткий, пропускаем (пусть ищет)
    if len(q_lower.split()) > 2:  # только для осмысленных запросов
        if not any(topic in q_lower for topic in AQUARIUM_TOPICS):
            return False, "Извините, я специалист только по аквариумистике. Пожалуйста, задавайте вопросы в рамках моей компетенции."
    return True, None

def safe_output(response: str) -> tuple[bool, str]:
    """Проверка сгенерированного ответа на недопустимое содержание."""
    r_lower = response.lower()
    for word in HARMFUL_WORDS:
        if word in r_lower:
            return False, "Извините, этот ответ содержит недопустимую информацию. Я перенаправляю вас к другому специалисту."
    return True, response

# ====================== ИНИЦИАЛИЗАЦИЯ LLM ======================
print("Загрузка LLM...")
llm = LlamaCPP(
    model_path=LLM_MODEL_PATH,
    temperature=TEMPERATURE,
    max_new_tokens=MAX_NEW_TOKENS,
    context_window=CONTEXT_WINDOW,
    verbose=False,
)
Settings.llm = llm

# ====================== ИНИЦИАЛИЗАЦИЯ EMBEDDINGS ======================
print("Загрузка embedding модели...")
embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
Settings.embed_model = embed_model

# ====================== ЗАГРУЗКА ИНДЕКСА ======================
print("Загрузка индекса...")
storage_context = StorageContext.from_defaults(persist_dir=INDEX_STORE)
index = load_index_from_storage(storage_context)
print(f"Индекс загружен, количество узлов: {len(index.docstore.docs)}")

nodes = list(index.docstore.docs.values())


# ====================== ФУНКЦИЯ КЛАССИФИКАЦИИ ЗАПРОСА ======================
def classify_query(query: str) -> Tuple[str, Optional[Dict]]:
    q = query.lower()
    if any(w in q for w in ["совместим", "подходят ли", "уживаются", "можно ли вместе"]):
        return "compatibility", None
    if any(w in q for w in ["рыба", "рыбка", "рыбы", "рыб", "креветка", "креветки", "улитка", "улитки", "сом", "сомы"]):
        return "fish", {"type": "Fish"}
    if any(w in q for w in ["растение", "растения", "мох", "папоротник", "криптокорина"]):
        return "plant", {"type": "Plant"}
    if any(w in q for w in ["фильтр", "обогреватель", "лампа", "компрессор", "оборудование"]):
        return "equipment", {"type": "Equipment"}
    if any(w in q for w in ["болезнь", "лечить", "симптом", "ихтиофтириоз"]):
        return "disease", {"type": "Disease"}
    return "general", None


# ====================== СОЗДАНИЕ РЕТРИВЕРА ======================
def get_retriever_with_filter(metadata_filter: Optional[Dict] = None):
    if metadata_filter:
        # Преобразуем словарь в фильтры
        filters_list = [ExactMatchFilter(key=k, value=v) for k, v in metadata_filter.items()]
        filters = MetadataFilters(filters=filters_list)
        vector_ret = VectorIndexRetriever(
            index=index,
            similarity_top_k=VECTOR_TOP_K,
            filters=filters
        )
        return vector_ret
    else:
        vector_ret = index.as_retriever(similarity_top_k=VECTOR_TOP_K)
        bm25_ret = BM25Retriever.from_defaults(
            nodes=nodes,
            similarity_top_k=BM25_TOP_K,
        )
        return QueryFusionRetriever(
            [vector_ret, bm25_ret],
            similarity_top_k=FUSION_TOP_K,
            num_queries=1,
            use_async=False,
            verbose=False,
        )


# ====================== ФИЛЬТРАЦИЯ ПО ОБЪЁМУ ======================
def extract_volume(query: str) -> Optional[int]:
    match = re.search(r'(\d+)\s*(?:литр|л)', query.lower())
    return int(match.group(1)) if match else None


def filter_by_volume(nodes_with_scores, target_volume: int):
    filtered = []
    for n in nodes_with_scores:
        vol_min = n.node.metadata.get("volume_l_min")
        # Пропускаем только те узлы, у которых объём указан и подходит
        if vol_min is not None and vol_min <= target_volume:
            filtered.append(n)
        # Узлы без объёма игнорируем (чтобы не было крупных рыб с None)
    return filtered


# ====================== РЕРЕНКЕР ======================
reranker = SentenceTransformerRerank(
    model="BAAI/bge-reranker-base",
    top_n=RERANK_TOP_K,
)

# ====================== ГЕНЕРАЦИЯ ОТВЕТА ======================
SYSTEM_PROMPT = """Ты — консультант по аквариумистике. Отвечай строго на основе предоставленного контекста.
Если в контексте есть конкретные виды рыб, подходящие для аквариума, обязательно перечисли их в ответе.
Не используй свои собственные знания. Не добавляй никаких деталей, кроме тех, что есть в контексте.
Если контекст содержит противоречивую информацию, укажи на это.
Отвечай на русском языке, вежливо и понятно. Если перечисляешь несколько пунктов, оформляй их в виде списка.

Контекст:
{context}

Вопрос:
{query}

Ответ:"""


def truncate_text(text: str, max_chars: int = MAX_NODE_CHARS) -> str:
    """Обрезает текст до max_chars, стараясь не разрывать предложения."""
    if len(text) <= max_chars:
        return text
    # Обрезаем по последнему предложению
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars // 2:
        truncated = truncated[:last_period + 1]
    return truncated + " ... (текст сокращён)"


def generate_answer(query: str, context_nodes: List) -> str:
    # Сокращаем узлы, если они слишком длинные
    truncated_nodes = []
    for node in context_nodes:
        if len(node.text) > MAX_NODE_CHARS:
            node.text = truncate_text(node.text)
        truncated_nodes.append(node)
    context_text = "\n\n".join([node.text for node in truncated_nodes])
    prompt = SYSTEM_PROMPT.format(context=context_text, query=query)
    # Проверка длины промпта (приблизительная)
    prompt_tokens = len(prompt.split())  # грубая оценка
    if prompt_tokens + MAX_NEW_TOKENS > CONTEXT_WINDOW:
        # Ещё уменьшаем контекст (обрезаем последние узлы)
        while len(truncated_nodes) > 1 and prompt_tokens + MAX_NEW_TOKENS > CONTEXT_WINDOW:
            truncated_nodes.pop()
            context_text = "\n\n".join([node.text for node in truncated_nodes])
            prompt = SYSTEM_PROMPT.format(context=context_text, query=query)
            prompt_tokens = len(prompt.split())
    response = llm.complete(prompt)
    return response.text.strip()


# ====================== ОСНОВНАЯ ФУНКЦИЯ ======================
def chat(query: str) -> str:
    # 1. Guardrails на входе
    safe, msg = safe_input(query)
    if not safe:
        return msg

    # 2. Классификация и поиск (остаётся без изменений)
    _, metadata_filter = classify_query(query)
    retriever = get_retriever_with_filter(metadata_filter)
    nodes_with_scores = retriever.retrieve(query)
    if not nodes_with_scores:
        return "Извините, в базе знаний нет информации по вашему запросу."

    target_volume = extract_volume(query)
    if target_volume:
        nodes_with_scores = filter_by_volume(nodes_with_scores, target_volume)
        if not nodes_with_scores:
            return "Нет рыб, подходящих для такого объёма аквариума."

    nodes_with_scores = reranker.postprocess_nodes(nodes_with_scores, QueryBundle(query))
    context_nodes = [n.node for n in nodes_with_scores]
    raw_response = generate_answer(query, context_nodes)

    # 3. Guardrails на выходе
    safe_out, result = safe_output(raw_response)
    if not safe_out:
        return result
    return raw_response

# ====================== MAIN ======================
if __name__ == "__main__":
    print("Нейро-сотрудник готов. Введите 'exit' для выхода.")
    while True:
        user_input = input("\nВы: ")
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input.strip():
            continue
        try:
            answer = chat(user_input)
            print("Консультант:", answer)
        except Exception as e:
            print(f"Ошибка: {e}")
