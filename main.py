import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from config import Config
from document_processor import DocumentProcessor
from embedding_analyzer import EmbeddingAnalyzer
from vector_store import VectorStore

from openai import OpenAI

class RAGSystem:
    """
    Esta clase orquesta todo el sistema RAG.
    Con ella coordinamos el procesamiento, análisis y almacenamiento de documentos.
    """
    
    def __init__(self, config: Config):
        """
        Este constructor inicializa el sistema RAG completo.
        Con esto preparamos todos los componentes necesarios.
        """
        self.config = config
        self._setup_logging()
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Inicializando sistema RAG...")
        
        # Aquí inicializo los componentes principales
        self.document_processor = DocumentProcessor(config)
        self.embedding_analyzer = EmbeddingAnalyzer(config)
        self.vector_store = None
        
        # Aquí verifico que la API key esté configurada
        if not config.OPENAI_API_KEY:
            self.logger.warning("OPENAI_API_KEY no está configurada")
        
        self.logger.info("Sistema RAG inicializado correctamente")
    
    def _setup_logging(self):
        """
        Este método configura el sistema de logging.
        Con esto registramos todas las operaciones en archivos.
        """
        # Aquí creo el nombre del archivo de log con timestamp
        log_filename = f"rag_system_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        log_path = Path(self.config.LOGS_FOLDER) / log_filename
        
        # Aquí configuro el formato del log
        # Con esto obtengo logs informativos y bien estructurados
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_path, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def process_and_store_documents(self):
        """
        Este método procesa todos los documentos y los almacena.
        Con esto ejecutamos el pipeline completo de ingesta de documentos.
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("FASE 1: ANÁLISIS Y SELECCIÓN DEL MODELO DE EMBEDDINGS")
        self.logger.info("="*70)
        
        # Aquí analizo todos los modelos y seleccionamos el mejor
        best_model_name, best_model, model_info = self.embedding_analyzer.analyze_all_models()
        
        # Aquí inicializo Qdrant con las dimensiones del mejor modelo
        vector_size = model_info['config']['dimensions']
        self.vector_store = VectorStore(self.config, vector_size)
        
        self.logger.info("\n" + "="*70)
        self.logger.info("FASE 2: PROCESAMIENTO Y ALMACENAMIENTO DE DOCUMENTOS")
        self.logger.info("="*70)
        
        # Aquí preparo los batches para procesamiento eficiente
        batch_texts = []
        batch_metadatas = []
        total_chunks = 0
        
        # Aquí proceso cada documento generando chunks
        # Con el generador evitamos cargar todo en memoria simultáneamente
        for chunk_text, metadata in tqdm(
            self.document_processor.process_all_documents(),
            desc="Procesando documentos"
        ):
            # Aquí agrego el chunk al batch actual
            batch_texts.append(chunk_text)
            batch_metadatas.append(metadata)
            
            # Aquí verifico si el batch está completo
            if len(batch_texts) >= self.config.BATCH_SIZE:
                # Con esto proceso el batch cuando alcanza el tamaño óptimo
                self._process_and_store_batch(batch_texts, batch_metadatas)
                total_chunks += len(batch_texts)
                
                # Aquí limpio el batch para el siguiente
                batch_texts = []
                batch_metadatas = []
                
                # Aquí libero memoria después de cada batch
                self.document_processor.free_memory()
        
        # Aquí proceso el último batch si quedaron chunks
        if batch_texts:
            self._process_and_store_batch(batch_texts, batch_metadatas)
            total_chunks += len(batch_texts)
        
        # Aquí muestro el resumen final
        self.logger.info("\n" + "="*70)
        self.logger.info("RESUMEN DEL PROCESAMIENTO")
        self.logger.info("="*70)
        self.logger.info(f"Total de chunks procesados: {total_chunks}")
        self.logger.info(f"Modelo utilizado: {best_model_name}")
        
        # Aquí obtengo información de la base de datos
        collection_info = self.vector_store.get_collection_info()
        self.logger.info(f"Documentos en Qdrant: {collection_info.get('points_count', 0)}")
        self.logger.info("="*70 + "\n")
    
    def _process_and_store_batch(self, texts: List[str], metadatas: List[Dict]):
        """
        Este método procesa y almacena un batch de chunks.
        Con esto genero embeddings y los guardamos en Qdrant eficientemente.
        """
        try:
            # Aquí genero los embeddings para todo el batch
            # Con esto aprovechamos la eficiencia del procesamiento en lotes
            self.logger.info(f"Generando embeddings para {len(texts)} chunks...")
            embeddings = self.embedding_analyzer.encode_batch(texts)
            
            # Aquí almaceno el batch completo en Qdrant
            self.logger.info(f"Almacenando batch en Qdrant...")
            self.vector_store.add_documents_batch(texts, embeddings, metadatas)
            
            self.logger.info(f"Batch de {len(texts)} chunks procesado exitosamente")
        
        except Exception as e:
            self.logger.error(f"Error procesando batch: {str(e)}")
    
    def query(self, question: str, top_k: int = 5) -> str:
        """
        Este método realiza una consulta al sistema RAG.
        Con esto buscamos información relevante y genero una respuesta.
        """
        try:
            self.logger.info(f"\nConsulta recibida: {question}")
            
            # Aquí verifico que el vector store esté inicializado
            if self.vector_store is None:
                return "Error: El sistema no ha sido inicializado. Ejecute process_and_store_documents() primero."
            
            # Aquí convierto la pregunta a embedding
            # Con esto podemos buscar documentos similares
            query_embedding = self.embedding_analyzer.encode_batch([question])[0]
            
            # Aquí buscamos los documentos más relevantes
            self.logger.info(f"Buscando los {top_k} documentos más relevantes...")
            search_results = self.vector_store.search(query_embedding, top_k=top_k)
            
            if not search_results:
                return "No se encontraron documentos relevantes para tu consulta."
            
            # Aquí construyo el contexto con los resultados
            # Con esto le damos información al LLM para generar la respuesta
            context_parts = []
            for idx, result in enumerate(search_results, 1):
                # Aquí formateo cada resultado con su metadata
                context_parts.append(
                    f"[Documento {idx} - {result['filename']} - Página {result['page']} - Score: {result['score']:.3f}]\n"
                    f"{result['text']}\n"
                )
            
            context = "\n".join(context_parts)
            
            # Aquí construyo el prompt para GPT
            # Con esto le damos instrucciones claras al LLM
            prompt = f"""Eres un asistente experto que responde preguntas basándose en documentos proporcionados.

    CONTEXTO DE LOS DOCUMENTOS:
    {context}

    PREGUNTA DEL USUARIO:
    {question}

    INSTRUCCIONES:
    - Responde basándote ÚNICAMENTE en la información del contexto proporcionado
    - Si la información no está en el contexto, indica claramente que no tienes esa información
    - Menciona de qué documento proviene la información cuando sea relevante
    - Sé claro, conciso y preciso en tu respuesta

    RESPUESTA:"""

            # Aquí llamo a la API de OpenAI con la nueva sintaxis
            self.logger.info("Generando respuesta con GPT-4o-mini...")
            
            # Para openai >= 1.0.0
            
            client = OpenAI(api_key=self.config.OPENAI_API_KEY)
            
            response = client.chat.completions.create(
                model=self.config.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "Eres un asistente útil que responde preguntas basándose en documentos."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_completion_tokens=1000 
            )
                        
            # Aquí extraemos la respuesta generada
            answer = response.choices[0].message.content
            
            self.logger.info("Respuesta generada exitosamente")
            return answer
        
        except Exception as e:
            self.logger.error(f"Error en consulta: {str(e)}")
            return f"Error procesando la consulta: {str(e)}"
    
    def interactive_mode(self):
        """
        Este método inicia un modo interactivo de consultas.
        Con esto el usuario puede hacer preguntas de forma continua.
        """
        print("\n" + "="*70)
        print("MODO INTERACTIVO - Sistema RAG")
        print("="*70)
        print("Escribe 'salir' para terminar\n")
        
        while True:
            # Aquí espero la pregunta del usuario
            question = input("\nTu pregunta: ").strip()
            
            if question.lower() in ['salir', 'exit', 'quit']:
                print("\n¡Chaoo!")
                break
            
            if not question:
                print("Por favor escribe una pregunta válida")
                continue
            
            # Aquí proceso la pregunta y muestro la respuesta
            print("\nProcesando...")
            answer = self.query(question)
            
            print("\n" + "="*70)
            print("RESPUESTA:")
            print("="*70)
            print(answer)
            print("="*70)


def main():
    """
    Esta función principal ejecuta todo el sistema.
    Con esto orquestamos el flujo completo desde inicialización hasta consultas.
    """
    print("\n" + "="*70)
    print("SISTEMA RAG CON ANÁLISIS AUTOMÁTICO DE EMBEDDINGS")
    print("="*70 + "\n")
    
    # Aquí creo la configuración del sistema
    config = Config()
    
    # Aquí verifico que la API key esté configurada
    if not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY no está configurada")
        print("\nPara configurarla:")
        print("1. Crea un archivo .env en la raíz del proyecto")
        print("2. Agrega la línea: OPENAI_API_KEY=tu-api-key-real")
        print("3. Guarda el archivo y vuelve a ejecutar")
        return
    
    # Aquí puedes ajustar el límite de archivos si lo necesitas
    # config.update_max_file_size(150)  # Para 150MB por ejemplo
    
    # Aquí inicializo el sistema RAG
    rag_system = RAGSystem(config)
    
    try:
        # Aquí ejecuto el procesamiento completo de documentos
        rag_system.process_and_store_documents()
        
        print("\nSistema listo para consultas!")
        print("\nOpciones:")
        print("1. Modo interactivo (consultas continuas)")
        print("2. Consulta única")
        
        choice = input("\nElige una opción (1 o 2): ").strip()
        
        if choice == "1":
            # Aquí iniciamos el modo interactivo
            rag_system.interactive_mode()
        
        elif choice == "2":
            # Aquí proceso una consulta única
            question = input("\nTu pregunta: ").strip()
            if question:
                answer = rag_system.query(question)
                print("\n" + "="*70)
                print("RESPUESTA:")
                print("="*70)
                print(answer)
                print("="*70 + "\n")
        
        else:
            print("Opción no válida")
    
    except KeyboardInterrupt:
        print("\n\nProceso interrumpido por el usuario")
    except Exception as e:
        print(f"\nError: {str(e)}")
        traceback.print_exc()


if __name__ == "__main__":
    main()