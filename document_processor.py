import os
import gc
import psutil
from typing import List, Generator, Tuple
from pathlib import Path
import logging
from PyPDF2 import PdfReader
from docx import Document
from PIL import Image
import pytesseract
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import Config

class DocumentProcessor:
    """
    Esta clase maneja todo el procesamiento de documentos.
    Con ella extraemos texto de múltiples formatos y lo dividimos en chunks.
    """
    
    def __init__(self, config: Config):
        """
        Este constructor inicializa el procesador con la configuración.
        Con esto preparamos el sistema para procesar documentos.
        """
        self.config = config
        # Este logger registra todas las operaciones para debugging
        self.logger = logging.getLogger(__name__)
        
        # Este splitter divide el texto en chunks manejables
        # Con estos parámetros mantenemos contexto y evitamos fragmentación excesiva
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def get_memory_usage(self) -> float:
        """
        Este método obtiene el uso actual de memoria RAM.
        Con esto monitoreamos que no excedamos el límite establecido.
        """
        process = psutil.Process()
        # Aquí obtenemos la memoria en bytes que está usando el proceso
        return process.memory_info().rss
    
    def check_memory_limit(self) -> bool:
        """
        Este método verifica si estamos dentro del límite de RAM.
        Con esto prevenimos que el sistema se quede sin memoria.
        """
        current_usage = self.get_memory_usage()
        # Aquí comparamos el uso actual con el límite configurado
        if current_usage > self.config.MAX_RAM_USAGE_BYTES:
            self.logger.warning(f"Límite de RAM alcanzado: {current_usage / 1024**3:.2f}GB")
            return False
        return True
    
    def free_memory(self):
        """
        Este método libera memoria forzando la recolección de basura.
        Con esto liberamos recursos después de procesar cada documento.
        """
        # Aquí forzamos la liberación de objetos no referenciados
        gc.collect()
        self.logger.info(f"Memoria liberada. Uso actual: {self.get_memory_usage() / 1024**3:.2f}GB")
    
    def get_valid_files(self) -> Tuple[List[Path], int]:
        """
        Este método obtiene todos los archivos válidos a procesar.
        Con esto validamos tamaños y extensiones antes de comenzar.
        """
        files = []
        total_size = 0
        
        # Aquí recorremos todos los archivos en la carpeta de input
        for file_path in Path(self.config.INPUT_FOLDER).rglob('*'):
            if file_path.is_file():
                # Aquí verificamos que la extensión sea soportada
                if file_path.suffix.lower() in self.config.SUPPORTED_EXTENSIONS:
                    file_size = file_path.stat().st_size
                    
                    # Aquí verificamos que no excedamos el límite total
                    if total_size + file_size <= self.config.MAX_FILE_SIZE_BYTES:
                        files.append(file_path)
                        total_size += file_size
                        self.logger.info(f"Archivo agregado: {file_path.name} ({file_size / 1024:.2f}KB)")
                    else:
                        self.logger.warning(f"Archivo {file_path.name} excede límite total. Omitido.")
        
        self.logger.info(f"Total de archivos válidos: {len(files)} ({total_size / 1024**2:.2f}MB)")
        return files, total_size
    
    def extract_text_from_txt(self, file_path: Path) -> str:
        """
        Este método extrae texto de archivos .txt.
        Con esto leemos archivos de texto plano con manejo de errores.
        """
        try:
            # Aquí leemos el archivo con encoding UTF-8
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Aquí manejamos archivos con encoding diferente
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def extract_text_from_pdf(self, file_path: Path) -> Generator[str, None, None]:
        """
        Este método extrae texto de archivos PDF página por página.
        Con esto procesamos PDFs grandes sin saturar la memoria.
        """
        try:
            # Aquí abrimos el PDF y procesamos cada página
            reader = PdfReader(str(file_path))
            total_pages = len(reader.pages)
            
            for page_num, page in enumerate(reader.pages, 1):
                # Aquí verificamos el límite de memoria antes de cada página
                if not self.check_memory_limit():
                    self.free_memory()
                
                # Aquí extraemos el texto de la página actual
                text = page.extract_text()
                self.logger.info(f"Procesando página {page_num}/{total_pages} de {file_path.name}")
                
                # Aquí retornamos el texto para procesamiento inmediato
                yield text
                
                # Aquí liberamos memoria después de cada página
                if page_num % 10 == 0:
                    self.free_memory()
        
        except Exception as e:
            self.logger.error(f"Error procesando PDF {file_path.name}: {str(e)}")
            yield ""
    
    def extract_text_from_docx(self, file_path: Path) -> str:
        """
        Este método extrae texto de archivos Word (.docx).
        Con esto leemos documentos de Word incluyendo todos los párrafos.
        """
        try:
            # Aquí abrimos el documento Word
            doc = Document(str(file_path))
            
            # Aquí extraemos todos los párrafos y los unimos
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text
        
        except Exception as e:
            self.logger.error(f"Error procesando DOCX {file_path.name}: {str(e)}")
            return ""
    
    def extract_text_from_image(self, file_path: Path) -> str:
        """
        Este método extrae texto de imágenes usando OCR.
        Con esto procesamos archivos JPG y PNG extrayendo texto visible.
        """
        try:
            # Aquí abrimos la imagen
            image = Image.open(file_path)
            
            # Aquí usamos Tesseract OCR para extraer el texto
            # Con esto convertimos imágenes a texto legible
            text = pytesseract.image_to_string(image, lang='spa+eng')
            
            return text
        
        except Exception as e:
            self.logger.error(f"Error procesando imagen {file_path.name}: {str(e)}")
            return ""
    
    def process_file(self, file_path: Path) -> Generator[Tuple[str, dict], None, None]:
        """
        Este método procesa un archivo y genera chunks con metadata.
        Con esto convertimos cualquier archivo en fragmentos procesables.
        """
        extension = file_path.suffix.lower()
        self.logger.info(f"Iniciando procesamiento de {file_path.name}")
        
        # Aquí determinamos el método de extracción según la extensión
        if extension == '.txt':
            # Para archivos de texto plano usamos lectura directa
            text = self.extract_text_from_txt(file_path)
            texts = [text]
        
        elif extension == '.pdf':
            # Para PDFs procesamos página por página
            texts = list(self.extract_text_from_pdf(file_path))
        
        elif extension in ['.docx', '.doc']:
            # Para Word usamos la librería python-docx
            text = self.extract_text_from_docx(file_path)
            texts = [text]
        
        elif extension in ['.jpg', '.jpeg', '.png']:
            # Para imágenes usamos OCR
            text = self.extract_text_from_image(file_path)
            texts = [text]
        
        else:
            self.logger.warning(f"Extensión no soportada: {extension}")
            return
        
        # Aquí procesamos cada sección de texto extraída
        for idx, text in enumerate(texts):
            if text.strip():
                # Aquí dividimos el texto en chunks manejables
                chunks = self.text_splitter.split_text(text)
                
                # Aquí generamos cada chunk con su metadata
                for chunk_idx, chunk in enumerate(chunks):
                    # Esta metadata ayuda a rastrear el origen de cada chunk
                    metadata = {
                        "source": str(file_path),
                        "filename": file_path.name,
                        "page": idx + 1 if extension == '.pdf' else None,
                        "chunk_id": chunk_idx,
                        "total_chunks": len(chunks)
                    }
                    
                    # Aquí retornamos el chunk con su metadata
                    yield chunk, metadata
                
                # Aquí liberamos memoria después de procesar cada sección
                self.free_memory()
    
    def process_all_documents(self) -> Generator[Tuple[str, dict], None, None]:
        """
        Este método procesa todos los documentos en la carpeta.
        Con esto orquestamos el procesamiento completo de todos los archivos.
        """
        # Aquí obtenemos todos los archivos válidos
        files, total_size = self.get_valid_files()
        
        if not files:
            self.logger.warning("No se encontraron archivos válidos para procesar")
            return
        
        self.logger.info(f"Iniciando procesamiento de {len(files)} archivos")
        
        # Aquí procesamos cada archivo secuencialmente
        for file_path in files:
            self.logger.info(f"Procesando: {file_path.name}")
            
            # Aquí generamos chunks para cada archivo
            for chunk, metadata in self.process_file(file_path):
                yield chunk, metadata
            
            # Aquí liberamos memoria después de cada archivo
            self.free_memory()
        
        self.logger.info("Procesamiento de documentos completado")