import logging
import uuid
import os
from typing import List, Dict, Tuple
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import numpy as np
from config import Config

class VectorStore:
    """
    Esta clase gestiona la base de datos vectorial Qdrant.
    Con ella almacenamos y buscamos embeddings eficientemente.
    """
    
    def __init__(self, config: Config, vector_size: int):
        """
        Este constructor inicializa la conexión con Qdrant.
        Con esto preparamos la base de datos vectorial para uso.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.vector_size = vector_size
        
        # Aquí inicializamos el cliente de Qdrant según el tipo de host
        self._initialize_client()
        
        # Aquí creamos la colección si no existe
        self._initialize_collection()
    
    def _initialize_client(self):
        """
        Este método inicializa el cliente de Qdrant correctamente.
        Con esto detectamos si usar memoria, disco local o servidor remoto.
        """
        host = self.config.QDRANT_HOST
        
        if host == ":memory:":
            # Con :memory: usamos almacenamiento en RAM
            self.client = QdrantClient(location=":memory:")
            self.logger.info("Usando Qdrant en memoria (los datos no persisten al cerrar)")
        
        elif host.startswith("http://") or host.startswith("https://"):
            # Con http/https conectamos a servidor remoto
            self.client = QdrantClient(url=host)
            self.logger.info(f"Conectando a servidor Qdrant en {host}")
        
        else:
            # Cualquier otra cosa es una ruta de archivo local
            # Aquí nos aseguramos de que la carpeta exista
            os.makedirs(host, exist_ok=True)
            self.client = QdrantClient(path=host)
            self.logger.info(f"Usando almacenamiento persistente en: {os.path.abspath(host)}")
    
    def _initialize_collection(self):
        """
        Este método crea la colección en Qdrant.
        Con esto preparamos el espacio de almacenamiento vectorial.
        """
        try:
            # Aquí verificamos si la colección ya existe
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.config.COLLECTION_NAME in collection_names:
                # Si existe, la eliminamos para empezar limpio
                self.logger.info(f"Eliminando colección existente: {self.config.COLLECTION_NAME}")
                self.client.delete_collection(self.config.COLLECTION_NAME)
            
            # Aquí creamos la colección nueva
            # Con Distance.COSINE usamos similitud coseno para búsquedas
            self.client.create_collection(
                collection_name=self.config.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )
            
            self.logger.info(f"Colección '{self.config.COLLECTION_NAME}' creada exitosamente")
            self.logger.info(f"Dimensión de vectores: {self.vector_size}")
        
        except Exception as e:
            self.logger.error(f"Error inicializando colección: {str(e)}")
            raise
   
    def add_documents_batch(self, texts: List[str], embeddings: np.ndarray, metadatas: List[Dict]):
        """
        Este método agrega un lote de documentos a Qdrant.
        Con esto almacenamos chunks con sus embeddings y metadata eficientemente.
        """
        try:
            # Aquí validamos que todos los arrays tengan el mismo tamaño
            if len(texts) != len(embeddings) or len(texts) != len(metadatas):
                raise ValueError("Las longitudes de texts, embeddings y metadatas no coinciden")
            
            # Aquí creamos los puntos para Qdrant
            points = []
            for idx, (text, embedding, metadata) in enumerate(zip(texts, embeddings, metadatas)):
                # Aquí generamos un ID único para cada punto
                point_id = str(uuid.uuid4())
                
                # Aquí preparamos el payload con texto y metadata
                # Con esto almacenamos toda la información del chunk
                payload = {
                    "text": text,
                    "source": metadata.get("source", ""),
                    "filename": metadata.get("filename", ""),
                    "page": metadata.get("page"),
                    "chunk_id": metadata.get("chunk_id", 0),
                    "total_chunks": metadata.get("total_chunks", 0)
                }
                
                # Aquí creamos el punto con su vector y payload
                point = PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload=payload
                )
                
                points.append(point)
            
            # Aquí insertamos todos los puntos en Qdrant
            # Con esto almacenamos el batch completo de una vez
            self.client.upsert(
                collection_name=self.config.COLLECTION_NAME,
                points=points
            )
            
            self.logger.info(f"Batch de {len(points)} documentos agregado exitosamente")
        
        except Exception as e:
            self.logger.error(f"Error agregando batch de documentos: {str(e)}")
            raise
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, filter_dict: Dict = None) -> List[Dict]:
        """
        Este método busca documentos similares a un query.
        Con esto encontramos los chunks más relevantes para una pregunta.
        """
        try:
            # Aquí preparamos el filtro si se proporciona
            query_filter = None
            if filter_dict:
                # Con esto podemos filtrar por archivo, página, etc.
                conditions = []
                for key, value in filter_dict.items():
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                    )
                query_filter = Filter(must=conditions)
            
            # Aquí ejecutamos la búsqueda en Qdrant
            # Con esto encontramos los vectores más cercanos al query
            search_results = self.client.search(
                collection_name=self.config.COLLECTION_NAME,
                query_vector=query_embedding.tolist(),
                limit=top_k,
                query_filter=query_filter
            )
            
            # Aquí convertimos los resultados a un formato más usable
            results = []
            for result in search_results:
                # Con esto extraemos toda la información relevante
                results.append({
                    "text": result.payload.get("text", ""),
                    "score": result.score,
                    "source": result.payload.get("source", ""),
                    "filename": result.payload.get("filename", ""),
                    "page": result.payload.get("page"),
                    "chunk_id": result.payload.get("chunk_id", 0)
                })
            
            return results
        
        except Exception as e:
            self.logger.error(f"Error en búsqueda: {str(e)}")
            return []
    
    def get_collection_info(self) -> Dict:
        """
        Este método obtiene información de la colección.
        Con esto podemos verificar el estado de nuestra base de datos.
        """
        try:
            # Aquí obtenemos la información completa de la colección
            info = self.client.get_collection(self.config.COLLECTION_NAME)
            
            return {
                "name": info.name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status
            }
        
        except Exception as e:
            self.logger.error(f"Error obteniendo info de colección: {str(e)}")
            return {}
    
    def count_documents(self) -> int:
        """
        Este método cuenta los documentos en la colección.
        Con esto verificamos cuántos chunks hemos almacenado.
        """
        try:
            info = self.client.get_collection(self.config.COLLECTION_NAME)
            return info.points_count
        except Exception as e:
            self.logger.error(f"Error contando documentos: {str(e)}")
            return 0
    
    def clear_collection(self):
        """
        Este método limpia toda la colección.
        Con esto podemos empezar de cero si es necesario.
        """
        try:
            self.client.delete_collection(self.config.COLLECTION_NAME)
            self._initialize_collection()
            self.logger.info("Colección limpiada exitosamente")
        except Exception as e:
            self.logger.error(f"Error limpiando colección: {str(e)}")