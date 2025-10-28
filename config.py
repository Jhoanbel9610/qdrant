import os
from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv

# Aquí cargamos las variables de entorno desde el archivo .env
# Con esto todas las variables en .env estarán disponibles como variables de entorno
load_dotenv()

@dataclass
class Config:
    """
    Esta clase contiene toda la configuración del sistema RAG.
    Aquí se definen los límites de recursos y parámetros operacionales.
    """
    
    # Esta es la carpeta donde se colocan los documentos a procesar
    INPUT_FOLDER: str = "documentos_input"
    
    # Esta carpeta almacena los modelos descargados para reutilizarlos
    MODELS_CACHE: str = "modelos_cache"
    
    # Aquí se guardan los logs de ejecución para debugging
    LOGS_FOLDER: str = "logs"
    
    # Este es el peso máximo total de archivos a procesar (en bytes)
    # 100MB = 100 * 1024 * 1024 bytes
    MAX_FILE_SIZE_MB: int = 100
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
    
    # Este límite controla el uso de RAM (50% de 32GB = 16GB)
    # Con esto evitamos que el sistema se quede sin memoria
    MAX_RAM_USAGE_GB: float = 16.0
    MAX_RAM_USAGE_BYTES: int = int(MAX_RAM_USAGE_GB * 1024 * 1024 * 1024)
    
    # Estos son los modelos que el sistema evaluará automáticamente
    # Con esta lista el sistema elegirá el más adecuado para tus documentos
    EMBEDDING_MODELS: List[dict] = None
    
    # Este tamaño de chunk asegura que los fragmentos sean manejables
    # Con 1000 caracteres obtenemos contexto suficiente sin sobrecargar
    CHUNK_SIZE: int = 1000
    
    # Este overlap ayuda a mantener contexto entre chunks consecutivos
    # Con 200 caracteres de overlap no perdemos información en los bordes
    CHUNK_OVERLAP: int = 200
    
    # Este batch controla cuántos chunks se procesan simultáneamente
    # Con 32 chunks por batch optimizamos velocidad sin saturar la RAM
    BATCH_SIZE: int = 32
    
    # Configuración de Qdrant
    # Esta URL conecta con Qdrant en memoria (más rápido para desarrollo)
    #QDRANT_HOST: str = ":memory:"
    QDRANT_HOST: str = "qdrant_storage"
    
    # Este es el nombre de la colección donde se guardan los vectores
    # Con este nombre identificamos nuestra base de datos vectorial
    COLLECTION_NAME: str = "documentos_rag"
    
    # Configuración de OpenAI (GPT-4o-mini)
    # Esta API key se lee desde el archivo .env o desde variables de entorno
    # Con esto protegemos la API key sin hardcodearla en el código
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Este es el modelo de OpenAI que usaremos para generar respuestas
    # GPT-4o-mini es eficiente y económico para RAG
    OPENAI_MODEL: str = "gpt-4o-mini"
    
    # Extensiones soportadas
    # Esta lista define qué tipos de archivo puede procesar el sistema
    SUPPORTED_EXTENSIONS: List[str] = None
    
    def __post_init__(self):
        """
        Este método inicializa las listas después de crear el objeto.
        Con esto evitamos problemas de mutabilidad en dataclasses.
        """
        if self.EMBEDDING_MODELS is None:
            # Aquí definimos todos los modelos con sus características
            # Con esta información el sistema puede elegir el mejor modelo
            self.EMBEDDING_MODELS = [
                {
                    "name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    "dimensions": 384,
                    "description": "Multilingüe ideal para español",
                    "downloads": "30M+"
                }
            ]
            #Otros modelos del script de jhoan
            """{
                    "name": "sentence-transformers/all-MiniLM-L6-v2",
                    "dimensions": 384,
                    "description": "Rápido y eficiente para propósito general",
                    "downloads": "150M+"
                },
                {
                    "name": "sentence-transformers/all-mpnet-base-v2",
                    "dimensions": 768,
                    "description": "Mayor precisión y calidad semántica",
                    "downloads": "50M+"
                },
                {
                    "name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                    "description": "Optimizado para retrieval",
                    "downloads": "20M+"
                },
                {
                    "name": "intfloat/e5-base-v2",
                    "dimensions": 768,
                    "description": "Entrenado en datos masivos",
                    "downloads": "15M+"
                },"""
        
        if self.SUPPORTED_EXTENSIONS is None:
            # Estas son todas las extensiones de archivo que podemos procesar
            # Con esta lista validamos los archivos antes de procesarlos
            self.SUPPORTED_EXTENSIONS = [
                '.txt', '.pdf', '.docx', '.doc', '.jpg', '.jpeg', '.png'
            ]
        
        # Aquí creamos las carpetas necesarias si no existen
        # Con esto aseguramos que el sistema puede escribir archivos
        os.makedirs(self.INPUT_FOLDER, exist_ok=True)
        os.makedirs(self.MODELS_CACHE, exist_ok=True)
        os.makedirs(self.LOGS_FOLDER, exist_ok=True)
    
    def update_max_file_size(self, size_mb: int):
        """
        Este método permite ajustar el límite de tamaño de archivos.
        Con esto puedes adaptar el sistema a las necesidades específicas.
        """
        self.MAX_FILE_SIZE_MB = size_mb
        self.MAX_FILE_SIZE_BYTES = size_mb * 1024 * 1024