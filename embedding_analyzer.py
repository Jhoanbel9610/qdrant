import logging
import time
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from config import Config

class EmbeddingAnalyzer:
    """
    Esta clase analiza y selecciona el mejor modelo de embeddings.
    Con ella evaluamos todos los modelos disponibles y elegimos el óptimo.
    """
    
    def __init__(self, config: Config):
        """
        Este constructor inicializa el analizador.
        Con esto preparamos el sistema para evaluar modelos.
        """
        self.config = config
        # Este logger registra el análisis de cada modelo
        self.logger = logging.getLogger(__name__)
        self.best_model = None
        self.best_model_name = None
    
    def load_model(self, model_name: str) -> SentenceTransformer:
        """
        Este método carga un modelo de embeddings.
        Con esto descargamos y preparamos cada modelo para evaluación.
        """
        try:
            self.logger.info(f"Cargando modelo: {model_name}")
            
            # Aquí cargamos el modelo desde HuggingFace
            # Con cache_folder reutilizamos modelos ya descargados
            model = SentenceTransformer(
                model_name,
                cache_folder=self.config.MODELS_CACHE
            )
            
            self.logger.info(f"Modelo {model_name} cargado exitosamente")
            return model
        
        except Exception as e:
            self.logger.error(f"Error cargando modelo {model_name}: {str(e)}")
            return None
    
    def generate_test_samples(self) -> List[str]:
        """
        Este método genera textos de prueba para evaluar modelos.
        Con estos samples probamos diferentes aspectos del lenguaje.
        """
        # Estos textos representan diferentes casos de uso en RAG
        # Con ellos evaluamos la capacidad del modelo en distintos contextos
        return [
            "El sistema de gestión documental permite organizar archivos de manera eficiente.",
            "La documentación técnica es esencial para el mantenimiento del software.",
            "Los procedimientos operativos estándar mejoran la calidad del trabajo.",
            "¿Cómo puedo configurar el sistema de autenticación?",
            "Instrucciones para la instalación del módulo de reportes.",
            "Análisis financiero del primer trimestre del año fiscal.",
            "Resultados de la auditoría de seguridad informática.",
            "Políticas de privacidad y protección de datos personales.",
            "Manual de usuario para la plataforma de gestión empresarial.",
            "Especificaciones técnicas del módulo de integración con APIs."
        ]
    
    def evaluate_model(self, model: SentenceTransformer, test_samples: List[str]) -> Dict[str, float]:
        """
        Este método evalúa el rendimiento de un modelo.
        Con esto medimos velocidad, calidad y eficiencia de cada modelo.
        """
        metrics = {}
        
        # Aquí medimos el tiempo de encoding
        # Con esto evaluamos la velocidad del modelo
        start_time = time.time()
        embeddings = model.encode(test_samples, show_progress_bar=False)
        encoding_time = time.time() - start_time
        
        # Esta métrica indica qué tan rápido procesa el modelo
        metrics['encoding_speed'] = len(test_samples) / encoding_time
        
        # Aquí calculamos la similitud semántica promedio
        # Con esto evaluamos la calidad de las representaciones
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                # Aquí calculamos la similitud coseno entre embeddings
                sim = cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
                similarities.append(sim)
        
        # Esta métrica indica la coherencia semántica del modelo
        metrics['avg_similarity'] = np.mean(similarities)
        metrics['std_similarity'] = np.std(similarities)
        
        # Aquí calculamos la varianza de los embeddings
        # Con esto medimos la capacidad de discriminación del modelo
        metrics['embedding_variance'] = np.var(embeddings)
        
        # Esta métrica combina velocidad y calidad
        # Con esto obtenemos un score global del modelo
        metrics['quality_score'] = (
            0.3 * metrics['encoding_speed'] / 10 +  # Normalizado a velocidad
            0.4 * (1 - metrics['avg_similarity']) +  # Preferimos diversidad moderada
            0.3 * min(metrics['embedding_variance'] / 0.1, 1.0)  # Capacidad discriminativa
        )
        
        return metrics
    
    def analyze_all_models(self) -> Tuple[str, SentenceTransformer, Dict]:
        """
        Este método analiza todos los modelos disponibles.
        Con esto encontramos el modelo más adecuado para nuestros documentos.
        """
        self.logger.info("Iniciando análisis de modelos de embeddings")
        
        # Aquí generamos los textos de prueba
        test_samples = self.generate_test_samples()
        
        results = {}
        best_score = -1
        best_model_info = None
        
        # Aquí evaluamos cada modelo de la configuración
        for model_config in self.config.EMBEDDING_MODELS:
            model_name = model_config['name']
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Evaluando modelo: {model_name}")
            self.logger.info(f"Descripción: {model_config['description']}")
            self.logger.info(f"Dimensiones: {model_config['dimensions']}")
            
            # Aquí cargamos el modelo
            model = self.load_model(model_name)
            
            if model is None:
                continue
            
            # Aquí evaluamos el modelo con nuestras métricas
            metrics = self.evaluate_model(model, test_samples)
            
            # Aquí guardamos los resultados
            results[model_name] = {
                'model': model,
                'config': model_config,
                'metrics': metrics
            }
            
            # Aquí mostramos los resultados de esta evaluación
            self.logger.info(f"Velocidad de encoding: {metrics['encoding_speed']:.2f} textos/seg")
            self.logger.info(f"Similitud promedio: {metrics['avg_similarity']:.4f}")
            self.logger.info(f"Varianza embeddings: {metrics['embedding_variance']:.4f}")
            self.logger.info(f"Score de calidad: {metrics['quality_score']:.4f}")
            
            # Aquí determinamos si este es el mejor modelo hasta ahora
            if metrics['quality_score'] > best_score:
                best_score = metrics['quality_score']
                best_model_info = {
                    'name': model_name,
                    'model': model,
                    'config': model_config,
                    'metrics': metrics
                }
                self.logger.info(f"Nuevo mejor modelo encontrado!")
        
        if best_model_info:
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"MEJOR MODELO SELECCIONADO:")
            self.logger.info(f"Nombre: {best_model_info['name']}")
            self.logger.info(f"Score: {best_model_info['metrics']['quality_score']:.4f}")
            self.logger.info(f"Dimensiones: {best_model_info['config']['dimensions']}")
            self.logger.info(f"{'='*60}\n")
            
            # Aquí guardamos el mejor modelo para uso posterior
            self.best_model = best_model_info['model']
            self.best_model_name = best_model_info['name']
            
            return (
                best_model_info['name'],
                best_model_info['model'],
                best_model_info
            )
        
        else:
            self.logger.error("No se pudo cargar ningún modelo")
            raise Exception("No se pudo seleccionar un modelo de embeddings")
    
    def get_best_model(self) -> Tuple[str, SentenceTransformer]:
        """
        Este método retorna el mejor modelo encontrado.
        Con esto accedemos al modelo seleccionado para su uso.
        """
        if self.best_model is None:
            # Aquí ejecutamos el análisis si no se ha hecho
            self.analyze_all_models()
        
        return self.best_model_name, self.best_model
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Este método codifica un lote de textos a embeddings.
        Con esto convertimos texto a vectores usando el mejor modelo.
        """
        if self.best_model is None:
            # Aquí nos aseguramos de tener un modelo cargado
            self.get_best_model()
        
        # Aquí generamos los embeddings para el batch de textos
        # Con show_progress_bar=False evitamos salida innecesaria
        embeddings = self.best_model.encode(
            texts,
            show_progress_bar=False,
            batch_size=self.config.BATCH_SIZE
        )
        
        return embeddings