import json
import re
import chromadb
from typing import Dict, Any, Tuple, Optional

from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SimpleNodeParser  # опционально для чанкинга

# Для прогресс-баров в LlamaIndex
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core import set_global_handler
# Можно включить глобальный прогресс-бар
set_global_handler("tqdm")

# ==================== Конфигурация ====================
CHROMA_PATH = "db"
COLLECTION_NAME = "aqua_entities"
DATA_FILE = "entities_vectors.jsonl"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"  # large model
CHUNK_SIZE = 1024      # если понадобится чанкинг, можно включить
CHUNK_OVERLAP = 200
USE_CHUNKING = False   # пока отключим, т.к. документы небольшие

# ==================== Парсинг диапазонов ====================
def parse_range(value: str, pattern: str, unit: str = None) -> Tuple[Optional[float], Optional[float]]:
    """
    Универсальный парсер для строк типа "10-20 см", "до 5", "от 10", "около 15", "5-10d H" и т.п.
    Возвращает (min, max). Если одно из значений не удалось определить, ставится None.
    """
    if not value or not isinstance(value, str):
        return None, None
    value = value.strip().replace(unit, "").strip() if unit else value.strip()
    # Удаляем всякие лишние символы, кроме цифр, точки, тире
    clean = re.sub(r'[^\d\-\.,]', '', value.replace(',', '.'))
    # Ищем числа
    nums = re.findall(r'\d+\.?\d*', clean)
    if not nums:
        return None, None
    if '-' in clean:
        # попытка извлечь два числа через тире
        parts = clean.split('-')
        if len(parts) >= 2:
            try:
                min_val = float(parts[0]) if parts[0] else None
                max_val = float(parts[1]) if parts[1] else None
                return min_val, max_val
            except ValueError:
                pass
    # Если только одно число
    try:
        val = float(nums[0])
        # проверяем на слова "до" или "около"
        if 'до' in value.lower():
            return None, val
        elif 'от' in value.lower():
            return val, None
        else:
            return val, val
    except:
        return None, None

def parse_temperature(temp_str: str) -> Tuple[Optional[float], Optional[float]]:
    return parse_range(temp_str, r'[\d\-\s]+°C', '°C')

def parse_ph(ph_str: str) -> Tuple[Optional[float], Optional[float]]:
    return parse_range(ph_str, r'[\d\-\s]+')

def parse_gh(gh_str: str) -> Tuple[Optional[float], Optional[float]]:
    # убираем единицы: d GH, d H, dKH и т.п.
    clean = re.sub(r'[^\d\-\.,]', '', gh_str.replace(',', '.'))
    return parse_range(clean, r'[\d\-\s]+')

def parse_size(size_str: str) -> Tuple[Optional[float], Optional[float]]:
    # единицы: см, мм
    return parse_range(size_str, r'[\d\-\s]+[см]?', 'см')

def parse_volume(vol_str: str) -> Tuple[Optional[float], Optional[float]]:
    # единицы: л, литров
    return parse_range(vol_str, r'[\d\-\s]+[л]?', 'л')

# ==================== Формирование текста для эмбеддинга ====================
def build_text(data: Dict[str, Any]) -> str:
    """Собирает полное текстовое описание объекта из всех атрибутов."""
    attrs = data.get("attributes", {})
    obj_type = data["type"]
    name = data["name"]
    text = f"Тип: {obj_type}. Название: {name}.\n"

    # Базовые поля, общие для многих типов
    base_fields = ["научное_наименование", "размер", "температура", "pH", "жёсткость_воды"]
    for field in base_fields:
        if field in attrs:
            text += f"{field}: {attrs[field]}.\n"

    # Специфичные поля по типам (можно расширять)
    type_specific = {
        "Fish": [
            "совместимость", "поведение", "содержание", "особенности_ухода",
            "объём_аквариума", "освещение", "рацион", "солоноватая_вода",
            "движение_воды", "продолжительность_жизни", "размножение", "темперамент"
        ],
        "Plant": [
            "сложность_выращивания", "темпы_роста", "уровень_освещённости",
            "грунт", "особенности_ухода", "размножение", "использование_в_аквариуме"
        ],
        "Disease": [
            "симптомы", "причины", "лечение", "уязвимые_виды"
        ],
        "Equipment": [
            "назначение", "типы", "принцип_работы", "характеристики", "особенности"
        ],
        "Other": [
            "описание", "особенности", "применение"
        ],
        "WaterParameter": [
            "описание", "шкала", "градация", "оптимальные_значения"
        ],
        "Invertebrate": [
            "описание", "особенности_ухода", "функция", "жизненный_цикл"
        ],
        "Food": [
            "тип", "ценность", "особенности", "виды"
        ],
        "Chemical": [
            "назначение", "применение", "дозировка"
        ]
    }

    for field in type_specific.get(obj_type, []):
        if field in attrs:
            text += f"{field}: {attrs[field]}.\n"

    # Все остальные поля (на случай новых атрибутов)
    used_fields = set(base_fields + type_specific.get(obj_type, []))
    for key, value in attrs.items():
        if key not in used_fields and value:
            text += f"{key}: {value}.\n"

    # Префикс для модели e5
    return f"passage: {text.strip()}"

# ==================== Создание документов с метаданными ====================
def load_documents(file_path: str):
    docs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Ошибка парсинга JSON в строке {line_num}")
                continue

            text = build_text(data)
            attrs = data.get("attributes", {})

            # Парсинг числовых параметров
            temp_min, temp_max = parse_temperature(attrs.get("температура", ""))
            ph_min, ph_max = parse_ph(attrs.get("pH", ""))
            gh_min, gh_max = parse_gh(attrs.get("жёсткость_воды", ""))
            size_min, size_max = parse_size(attrs.get("размер", ""))
            vol_min, vol_max = parse_volume(attrs.get("объём_аквариума", ""))

            metadata = {
                "id": data["id"],
                "name": data["name"],
                "type": data["type"],
                "scientific_name": attrs.get("научное_наименование", ""),
                "temperature_min": temp_min,
                "temperature_max": temp_max,
                "ph_min": ph_min,
                "ph_max": ph_max,
                "gh_min": gh_min,
                "gh_max": gh_max,
                "size_cm_min": size_min,
                "size_cm_max": size_max,
                "volume_l_min": vol_min,
                "volume_l_max": vol_max,
                "behavior": attrs.get("поведение", ""),
                "compatibility": attrs.get("совместимость", ""),
                "difficulty": attrs.get("сложность_выращивания", attrs.get("сложность", "")),
            }
            docs.append(Document(text=text, metadata=metadata))
    return docs

# ==================== Основная функция ====================
def main():
    print("Загрузка документов...")
    docs = load_documents(DATA_FILE)
    print(f"Загружено документов: {len(docs)}")

    print("Инициализация embedding модели...")
    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    Settings.embed_model = embed_model

    print("Создание / подключение Chroma...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print("Старая коллекция удалена")
    except:
        pass

    chroma_collection = chroma_client.create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    print("Строим индекс...")
    if USE_CHUNKING:
        parser = SimpleNodeParser.from_defaults(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        nodes = parser.get_nodes_from_documents(docs)
        index = VectorStoreIndex(nodes, vector_store=vector_store, embed_model=embed_model)
    else:
        index = VectorStoreIndex.from_documents(docs, vector_store=vector_store, embed_model=embed_model)

    index.storage_context.persist(persist_dir="db/index_store")
    print("Индекс успешно создан!")

if __name__ == "__main__":
    main()