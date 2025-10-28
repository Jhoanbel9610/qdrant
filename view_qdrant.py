#!/usr/bin/env python
"""
Este script permite visualizar y explorar el contenido de Qdrant.
Con este script puedes ver todos los documentos almacenados en la BD vectorial.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import json
import os
from typing import List, Dict, Optional
from pathlib import Path

class QdrantViewer:
    """
    Esta clase facilita la visualización de contenido en Qdrant.
    Con ella puedes explorar y consultar tu base de datos vectorial.
    """
    
    def __init__(self, host: str = ":memory:", collection_name: str = "documentos_rag"):
        """
        Este constructor inicializa el visor de Qdrant.
        Con esto nos conectamos a la base de datos vectorial.
        """
        # Aquí inicializamos el cliente según el tipo de host
        if host == ":memory:":
            self.client = QdrantClient(location=":memory:")
        elif host.startswith("http://") or host.startswith("https://"):
            self.client = QdrantClient(url=host)
        else:
            self.client = QdrantClient(path=host)
        
        self.collection_name = collection_name
        
        print(f"Conectado a Qdrant: {host}")
        print(f"Coleccion: {collection_name}")
    
    def list_collections(self):
        """
        Este método lista todas las colecciones disponibles.
        Con esto vemos qué bases de datos vectoriales existen.
        """
        print("\n" + "="*70)
        print("COLECCIONES DISPONIBLES")
        print("="*70)
        
        # Aquí obtenemos todas las colecciones
        collections = self.client.get_collections().collections
        
        if not collections:
            print("No hay colecciones creadas")
            return
        
        # Aquí mostramos información de cada colección
        for col in collections:
            print(f"\n{col.name}")
            
            # Aquí obtenemos detalles de la colección
            info = self.client.get_collection(col.name)
            print(f"Vectores: {info.vectors_count}")
            print(f"Puntos: {info.points_count}")
            print(f"Estado: {info.status}")
    
    def get_collection_info(self):
        """
        Este método obtiene información detallada de la colección.
        Con esto vemos estadísticas de nuestra base de datos.
        """
        try:
            print("\n" + "="*70)
            print(f"INFORMACION DE LA COLECCION: {self.collection_name}")
            print("="*70)
            
            # Aquí obtenemos la información completa
            info = self.client.get_collection(self.collection_name)
            
            print(f"\nEstadisticas:")
            print(f"Total de vectores: {info.vectors_count}")
            print(f"Total de puntos: {info.points_count}")
            print(f"Estado: {info.status}")
            
            # Aquí mostramos configuración de vectores
            print(f"\nConfiguracion de vectores:")
            if hasattr(info.config.params, 'vectors'):
                vectors_config = info.config.params.vectors
                if hasattr(vectors_config, 'size'):
                    print(f"Dimensiones: {vectors_config.size}")
                if hasattr(vectors_config, 'distance'):
                    print(f"Metrica de distancia: {vectors_config.distance}")
            
            return info
        
        except Exception as e:
            print(f"Error obteniendo informacion: {str(e)}")
            return None
    
    def scroll_all_points(self, limit: int = 100):
        """
        Este método recupera todos los puntos de la colección.
        Con esto vemos todos los documentos almacenados.
        """
        try:
            print("\n" + "="*70)
            print(f"DOCUMENTOS EN LA COLECCION (limite: {limit})")
            print("="*70)
            
            # Aquí recuperamos los puntos usando scroll
            # Con scroll obtenemos todos los documentos eficientemente
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True,
                with_vectors=False  # No necesitamos los vectores para visualizar
            )
            
            if not points:
                print("\nNo hay documentos en la coleccion")
                return []
            
            print(f"\nTotal recuperado: {len(points)} documentos\n")
            
            # Aquí mostramos cada documento
            for idx, point in enumerate(points, 1):
                print(f"\n{'─'*70}")
                print(f"Documento #{idx}")
                print(f"{'─'*70}")
                print(f"ID: {point.id}")
                
                # Aquí mostramos el payload (metadata y contenido)
                if point.payload:
                    print(f"\nMetadata:")
                    for key, value in point.payload.items():
                        if key == 'text':
                            # Para el texto, mostramos solo un preview
                            text_preview = value[:200] + "..." if len(value) > 200 else value
                            print(f"{key}: {text_preview}")
                        else:
                            print(f"{key}: {value}")
            
            return points
        
        except Exception as e:
            print(f"Error recuperando documentos: {str(e)}")
            return []
    
    def search_by_filename(self, filename: str, limit: int = 10):
        """
        Este método busca documentos por nombre de archivo.
        Con esto filtras los chunks de un archivo específico.
        """
        try:
            print("\n" + "="*70)
            print(f"BUSQUEDA POR ARCHIVO: {filename}")
            print("="*70)
            
            # Aquí creamos el filtro para buscar por filename
            # Con esto filtramos solo los documentos del archivo especificado
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename)
                    )
                ]
            )
            
            # Aquí ejecutamos la búsqueda con filtro
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=filter_condition,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
            
            if not points:
                print(f"\nNo se encontraron documentos para: {filename}")
                return []
            
            print(f"\nEncontrados {len(points)} chunks del archivo\n")
            
            # Aquí mostramos cada chunk encontrado
            for idx, point in enumerate(points, 1):
                print(f"\n{'─'*70}")
                print(f"Chunk #{idx}")
                print(f"{'─'*70}")
                
                if point.payload:
                    chunk_id = point.payload.get('chunk_id', 'N/A')
                    total_chunks = point.payload.get('total_chunks', 'N/A')
                    page = point.payload.get('page', 'N/A')
                    text = point.payload.get('text', '')
                    
                    print(f"Chunk: {chunk_id}/{total_chunks}")
                    print(f"Pagina: {page}")
                    print(f"\nTexto:")
                    print(f"{text[:300]}..." if len(text) > 300 else text)
            
            return points
        
        except Exception as e:
            print(f"Error en busqueda: {str(e)}")
            return []
    
    def get_unique_files(self):
        """
        Este método obtiene la lista de archivos únicos en la colección.
        Con esto ves qué archivos están almacenados en la BD.
        """
        try:
            print("\n" + "="*70)
            print("ARCHIVOS EN LA COLECCION")
            print("="*70)
            
            # Aquí recuperamos todos los puntos
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,  # Límite alto para obtener todos
                with_payload=True,
                with_vectors=False
            )
            
            # Aquí extraemos los nombres únicos de archivo
            files = {}
            for point in points:
                if point.payload:
                    filename = point.payload.get('filename')
                    if filename:
                        if filename not in files:
                            files[filename] = {
                                'chunks': 0,
                                'source': point.payload.get('source', 'N/A')
                            }
                        files[filename]['chunks'] += 1
            
            if not files:
                print("\nNo se encontraron archivos")
                return {}
            
            print(f"\nTotal de archivos: {len(files)}\n")
            
            # Aquí mostramos cada archivo con sus estadísticas
            for idx, (filename, info) in enumerate(sorted(files.items()), 1):
                print(f"{idx}. {filename}")
                print(f"Chunks: {info['chunks']}")
                print(f"Ruta: {info['source']}")
                print()
            
            return files
        
        except Exception as e:
            print(f"Error obteniendo archivos: {str(e)}")
            return {}
    
    def export_to_json(self, output_file: str = "qdrant_export.json", limit: int = 1000):
        """
        Este método exporta toda la colección a JSON.
        Con esto puedes hacer backup o análisis externo de tus datos.
        """
        try:
            print("\n" + "="*70)
            print(f"EXPORTANDO A JSON: {output_file}")
            print("="*70)
            
            # Aquí recuperamos todos los puntos
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True,
                with_vectors=True  # Incluimos vectores en la exportación
            )
            
            # Aquí preparamos los datos para JSON
            export_data = {
                'collection_name': self.collection_name,
                'total_points': len(points),
                'points': []
            }
            
            for point in points:
                # Aquí convertimos cada punto a formato serializable
                point_data = {
                    'id': str(point.id),
                    'payload': point.payload,
                    'vector': point.vector if hasattr(point, 'vector') else None
                }
                export_data['points'].append(point_data)
            
            # Aquí guardamos el archivo JSON
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f"\nExportacion completada")
            print(f"Archivo: {output_file}")
            print(f"Documentos exportados: {len(points)}")
            
            return output_file
        
        except Exception as e:
            print(f"Error exportando: {str(e)}")
            return None
    
    def get_document_by_id(self, point_id: str):
        """
        Este método recupera un documento específico por su ID.
        Con esto puedes ver el contenido completo de un punto.
        """
        try:
            print("\n" + "="*70)
            print(f"DOCUMENTO ID: {point_id}")
            print("="*70)
            
            # Aquí recuperamos el punto específico
            point = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=True,
                with_vectors=True
            )
            
            if not point:
                print(f"\nNo se encontro documento con ID: {point_id}")
                return None
            
            # Aquí mostramos toda la información del punto
            point = point[0]
            
            print(f"\nInformacion completa:")
            print(f"ID: {point.id}")
            
            if point.payload:
                print(f"\nPayload:")
                for key, value in point.payload.items():
                    print(f"   {key}: {value}")
            
            if hasattr(point, 'vector') and point.vector:
                print(f"\nVector:")
                print(f"Dimensiones: {len(point.vector)}")
                print(f"Primeros 10 valores: {point.vector[:10]}")
            
            return point
        
        except Exception as e:
            print(f"Error recuperando documento: {str(e)}")
            return None


def interactive_viewer():
    """
    Esta función proporciona un visor interactivo de Qdrant.
    Con esto puedes explorar tu base de datos de forma fácil.
    """
    print("\n" + "="*70)
    print("VISOR INTERACTIVO DE QDRANT")
    print("="*70)
    
    # Aquí solicitamos la configuración
    print("\nDONDE estan los datos:")
    print("->Para almacenamiento persistente: qdrant_storage")
    print("->Para memoria temporal: :memory:")
    host = input("\nHost de Qdrant [qdrant_storage]: ").strip() or "qdrant_storage"
    
    print("\nNOMBRE de la coleccion (base de datos):")
    collection = input("Coleccion [documentos_rag]: ").strip() or "documentos_rag"
    
    # Aquí creamos el visor
    viewer = QdrantViewer(host=host, collection_name=collection)
    
    while True:
        print("\n" + "="*70)
        print("OPCIONES")
        print("="*70)
        print("1. Ver informacion de la coleccion")
        print("2. Listar todas las colecciones")
        print("3. Ver todos los documentos")
        print("4. Ver archivos unicos")
        print("5. Buscar por nombre de archivo")
        print("6. Buscar documento por ID")
        print("7. Exportar a JSON")
        print("0. Salir")
        print("="*70)
        
        choice = input("\nSelecciona una opcion: ").strip()
        
        if choice == "0":
            print("\nHasta luego!")
            break
        
        elif choice == "1":
            viewer.get_collection_info()
            input("\nPresiona Enter para continuar...")
        
        elif choice == "2":
            viewer.list_collections()
            input("\nPresiona Enter para continuar...")
        
        elif choice == "3":
            limit = input("Limite de documentos (Enter para 100): ").strip()
            limit = int(limit) if limit else 100
            viewer.scroll_all_points(limit=limit)
            input("\nPresiona Enter para continuar...")
        
        elif choice == "4":
            viewer.get_unique_files()
            input("\nPresiona Enter para continuar...")
        
        elif choice == "5":
            filename = input("Nombre del archivo: ").strip()
            if filename:
                viewer.search_by_filename(filename)
            else:
                print("Debes proporcionar un nombre de archivo")
            input("\nPresiona Enter para continuar...")
        
        elif choice == "6":
            point_id = input("ID del documento: ").strip()
            if point_id:
                viewer.get_document_by_id(point_id)
            else:
                print("Debes proporcionar un ID")
            input("\nPresiona Enter para continuar...")
        
        elif choice == "7":
            output = input("Archivo de salida (Enter para 'qdrant_export.json'): ").strip()
            output = output if output else "qdrant_export.json"
            limit = input("Limite de documentos (Enter para 1000): ").strip()
            limit = int(limit) if limit else 1000
            viewer.export_to_json(output_file=output, limit=limit)
            input("\nPresiona Enter para continuar...")
        
        else:
            print("Opcion no valida")
            input("\nPresiona Enter para continuar...")


if __name__ == "__main__":
    interactive_viewer()