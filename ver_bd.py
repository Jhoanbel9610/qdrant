#!/usr/bin/env python
"""
Script simple para ver la base de datos Qdrant.
Este script se conecta automaticamente a la configuracion del proyecto.
"""

from view_qdrant import QdrantViewer
from config import Config

def main():
    """
    Esta funcion conecta automaticamente con la configuracion del proyecto.
    Con esto evitas tener que escribir los parametros cada vez.
    """
    # Aqui cargo la configuracion del proyecto
    config = Config()
    
    print("\n" + "="*70)
    print("VISOR DE BASE DE DATOS RAG")
    print("="*70)
    print(f"\nConectando a: {config.QDRANT_HOST}")
    print(f"Coleccion: {config.COLLECTION_NAME}\n")
    
    # Aqui creo el visor con la configuracion automatica
    viewer = QdrantViewer(
        host=config.QDRANT_HOST,
        collection_name=config.COLLECTION_NAME
    )
    
    # Aqui muestro el menu interactivo
    while True:
        print("\n" + "="*70)
        print("OPCIONES")
        print("="*70)
        print("1. Ver informacion de la coleccion")
        print("2. Listar todas las colecciones")
        print("3. Ver todos los documentos (primeros 10)")
        print("4. Ver archivos unicos")
        print("5. Buscar por nombre de archivo")
        print("6. Ver mas documentos (siguientes 20)")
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
            viewer.scroll_all_points(limit=10)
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
            viewer.scroll_all_points(limit=20)
            input("\nPresiona Enter para continuar...")
        
        elif choice == "7":
            output = input("Archivo de salida [qdrant_export.json]: ").strip()
            output = output if output else "qdrant_export.json"
            viewer.export_to_json(output_file=output)
            input("\nPresiona Enter para continuar...")
        
        else:
            print("Opcion no valida")
            input("\nPresiona Enter para continuar...")


if __name__ == "__main__":
    main()