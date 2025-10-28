"""
Este módulo contiene utilidades generales para el sistema RAG.
Con estas funciones facilitamos operaciones comunes del sistema.
"""

import os
import shutil
import psutil
from pathlib import Path
from typing import List, Dict, Tuple
import logging
from datetime import datetime

def format_bytes(bytes_size: int) -> str:
    """
    Este método formatea bytes a formato legible.
    Con esto mostramos tamaños de archivo de forma clara.
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"

def get_system_info() -> Dict:
    """
    Este método obtiene información del sistema.
    Con esto monitoreamos los recursos disponibles.
    """
    # Aquí obtenemos información de memoria
    memory = psutil.virtual_memory()
    
    # Aquí obtenemos información de disco
    disk = psutil.disk_usage('/')
    
    # Aquí obtenemos información de CPU
    cpu_percent = psutil.cpu_percent(interval=1)
    
    return {
        'memory_total': memory.total,
        'memory_available': memory.available,
        'memory_percent': memory.percent,
        'memory_used': memory.used,
        'disk_total': disk.total,
        'disk_free': disk.free,
        'disk_percent': disk.percent,
        'cpu_percent': cpu_percent,
        'cpu_count': psutil.cpu_count()
    }

def print_system_info():
    """
    Este método imprime información del sistema.
    Con esto verificamos los recursos antes de ejecutar.
    """
    info = get_system_info()
    
    print("\n" + "="*70)
    print("INFORMACIÓN DEL SISTEMA")
    print("="*70)
    print(f"Memoria RAM:")
    print(f"->Total: {format_bytes(info['memory_total'])}")
    print(f"->Disponible: {format_bytes(info['memory_available'])}")
    print(f"->En uso: {info['memory_percent']:.1f}%")
    print(f"\nDisco:")
    print(f"->Total: {format_bytes(info['disk_total'])}")
    print(f"->Libre: {format_bytes(info['disk_free'])}")
    print(f"->En uso: {info['disk_percent']:.1f}%")
    print(f"\nCPU:")
    print(f"->Núcleos: {info['cpu_count']}")
    print(f"->Uso: {info['cpu_percent']:.1f}%")
    print("="*70 + "\n")

def clean_cache(cache_folder: str = "modelos_cache"):
    """
    Este método limpia el cache de modelos.
    Con esto liberamos espacio en disco cuando sea necesario.
    """
    cache_path = Path(cache_folder)
    
    if not cache_path.exists():
        print(f"La carpeta {cache_folder} no existe")
        return
    
    # Aquí calculamos el tamaño actual
    total_size = sum(f.stat().st_size for f in cache_path.rglob('*') if f.is_file())
    
    print(f"\nLimpiando cache...")
    print(f"->Tamaño actual: {format_bytes(total_size)}")
    
    # Aquí eliminamos el contenido
    try:
        shutil.rmtree(cache_path)
        cache_path.mkdir(exist_ok=True)
        print(f"Cache limpiado exitosamente")
    except Exception as e:
        print(f"Error limpiando cache: {str(e)}")

def clean_logs(logs_folder: str = "logs", keep_last: int = 5):
    """
    Este método limpia logs antiguos.
    Con esto mantenemos solo los logs más recientes.
    """
    logs_path = Path(logs_folder)
    
    if not logs_path.exists():
        print(f"La carpeta {logs_folder} no existe")
        return
    
    # Aquí obtenemos todos los archivos de log
    log_files = sorted(logs_path.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
    
    if len(log_files) <= keep_last:
        print(f"Solo hay {len(log_files)} logs, no es necesario limpiar")
        return
    
    # Aquí eliminamos logs antiguos
    to_delete = log_files[keep_last:]
    
    print(f"\nLimpiando logs antiguos...")
    print(f"->Total de logs: {len(log_files)}")
    print(f"->Logs a eliminar: {len(to_delete)}")
    
    for log_file in to_delete:
        try:
            log_file.unlink()
            print(f"Eliminado: {log_file.name}")
        except Exception as e:
            print(f"Error eliminando {log_file.name}: {str(e)}")
    
    print(f"Limpieza completada. Se mantienen los últimos {keep_last} logs")

def list_documents(input_folder: str = "documentos_input") -> List[Dict]:
    """
    Este método lista todos los documentos disponibles.
    Con esto verificamos qué archivos se procesarán.
    """
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"La carpeta {input_folder} no existe")
        return []
    
    # Aquí obtenemos información de cada archivo
    documents = []
    
    for file_path in input_path.rglob('*'):
        if file_path.is_file():
            # Aquí recopilamos información del archivo
            stat = file_path.stat()
            documents.append({
                'name': file_path.name,
                'path': str(file_path),
                'size': stat.st_size,
                'extension': file_path.suffix,
                'modified': datetime.fromtimestamp(stat.st_mtime)
            })
    
    return documents

def print_documents_info(input_folder: str = "documentos_input"):
    """
    Este método imprime información de los documentos.
    Con esto mostramos qué archivos están listos para procesar.
    """
    documents = list_documents(input_folder)
    
    if not documents:
        print(f"\nNo se encontraron documentos en {input_folder}/")
        return
    
    # Aquí calculamos estadísticas
    total_size = sum(doc['size'] for doc in documents)
    extensions = {}
    
    for doc in documents:
        ext = doc['extension']
        extensions[ext] = extensions.get(ext, 0) + 1
    
    print("\n" + "="*70)
    print("DOCUMENTOS DISPONIBLES")
    print("="*70)
    print(f"Resumen:")
    print(f"->Total de archivos: {len(documents)}")
    print(f"->Tamaño total: {format_bytes(total_size)}")
    
    print(f"\nPor tipo:")
    for ext, count in sorted(extensions.items()):
        print(f"   {ext}: {count} archivo(s)")
    
    print(f"\nLista de archivos:")
    for doc in sorted(documents, key=lambda x: x['size'], reverse=True):
        print(f"-->{doc['name']}")
        print(f"-->Tamaño: {format_bytes(doc['size'])}")
        print(f"-->Modificado: {doc['modified'].strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("="*70 + "\n")

def check_requirements() -> Tuple[bool, List[str]]:
    """
    Este método verifica que todos los requisitos estén instalados.
    Con esto identificamos dependencias faltantes.
    """
    missing = []
    
    # Aquí verificamos las importaciones críticas
    try:
        import sentence_transformers
    except ImportError:
        missing.append("sentence-transformers")
    
    try:
        import qdrant_client
    except ImportError:
        missing.append("qdrant-client")
    
    try:
        import openai
    except ImportError:
        missing.append("openai")
    
    try:
        import PyPDF2
    except ImportError:
        missing.append("PyPDF2")
    
    try:
        import docx
    except ImportError:
        missing.append("python-docx")
    
    try:
        from PIL import Image
    except ImportError:
        missing.append("Pillow")
    
    try:
        import pytesseract
    except ImportError:
        missing.append("pytesseract")
    
    # Aquí verificamos Tesseract OCR
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception:
        missing.append("tesseract-ocr (sistema)")
    
    return len(missing) == 0, missing

def print_requirements_check():
    """
    Este método imprime el resultado de verificar requisitos.
    Con esto ayudamos al usuario a identificar problemas.
    """
    print("\n" + "="*70)
    print("VERIFICACIÓN DE REQUISITOS")
    print("="*70)
    
    all_ok, missing = check_requirements()
    
    if all_ok:
        print("Todos los requisitos están instalados correctamente\n")
    else:
        print("Faltan los siguientes requisitos:\n")
        for req in missing:
            print(f"-->{req}")
        
        print("\nPara instalar las dependencias de Python:")
        print("pip install -r requirements.txt")
        
        if "tesseract-ocr (sistema)" in missing:
            print("\nPara instalar Tesseract OCR:")
            print("Ubuntu/Debian: sudo apt-get install tesseract-ocr")
            print("macOS: brew install tesseract")
            print("Windows: https://github.com/UB-Mannheim/tesseract/wiki")
    
    print("="*70 + "\n")

def create_backup(folders: List[str] = None, backup_name: str = None):
    """
    Este método crea un respaldo de carpetas importantes.
    Con esto protegemos datos antes de operaciones críticas.
    """
    if folders is None:
        folders = ["documentos_input", "logs"]
    
    if backup_name is None:
        backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    backup_path = Path(backup_name)
    backup_path.mkdir(exist_ok=True)
    
    print(f"\nCreando respaldo en {backup_name}/...")
    
    for folder in folders:
        folder_path = Path(folder)
        if folder_path.exists():
            # Aquí copiamos la carpeta completa
            dest = backup_path / folder
            try:
                shutil.copytree(folder_path, dest)
                print(f"Respaldado: {folder}")
            except Exception as e:
                print(f"Error respaldando {folder}: {str(e)}")
        else:
            print(f"Carpeta no encontrada: {folder}")
    
    print(f"Respaldo completado en {backup_name}/\n")

def estimate_processing_time(input_folder: str = "documentos_input") -> Dict:
    """
    Este método estima el tiempo de procesamiento.
    Con esto damos una idea al usuario de cuánto tardará.
    """
    documents = list_documents(input_folder)
    
    if not documents:
        return {'estimated_minutes': 0, 'documents': 0}
    
    # Aquí estimamos tiempos aproximados por tipo
    time_estimates = {
        '.txt': 0.01,    # 0.01 min por archivo txt
        '.pdf': 0.5,     # 0.5 min por archivo pdf
        '.docx': 0.2,    # 0.2 min por archivo docx
        '.doc': 0.2,
        '.jpg': 1.0,     # 1 min por imagen (OCR)
        '.jpeg': 1.0,
        '.png': 1.0
    }
    
    total_time = 0
    
    for doc in documents:
        # Aquí sumamos el tiempo estimado por tipo
        ext = doc['extension'].lower()
        total_time += time_estimates.get(ext, 0.5)
    
    # Aquí agregamos tiempo para análisis de modelos (primera vez)
    total_time += 5  # 5 minutos para análisis de modelos
    
    return {
        'estimated_minutes': round(total_time, 1),
        'documents': len(documents),
        'total_size': sum(doc['size'] for doc in documents)
    }

def print_processing_estimate(input_folder: str = "documentos_input"):
    """
    Este método imprime la estimación de procesamiento.
    Con esto el usuario sabe qué esperar.
    """
    estimate = estimate_processing_time(input_folder)
    
    if estimate['documents'] == 0:
        print("\nNo hay documentos para procesar\n")
        return
    
    print("\n" + "="*70)
    print("ESTIMACIÓN DE PROCESAMIENTO")
    print("="*70)
    print(f"Documentos: {estimate['documents']}")
    print(f"Tamaño total: {format_bytes(estimate['total_size'])}")
    print(f"Tiempo estimado: ~{estimate['estimated_minutes']} minutos")
    print("\nNota: La primera ejecución tarda más por descarga de modelos")
    print("="*70 + "\n")