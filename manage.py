#!/usr/bin/env python
"""
Este script facilita la gestión y mantenimiento del sistema RAG.
Con este script puedes realizar operaciones comunes de forma rápida.
"""

import sys
import argparse
from pathlib import Path

# Aquí importamos las utilidades
from utils import (
    print_system_info,
    clean_cache,
    clean_logs,
    print_documents_info,
    print_requirements_check,
    create_backup,
    print_processing_estimate
)

def show_menu():
    """
    Este método muestra el menú principal.
    Con esto el usuario puede elegir qué operación realizar.
    """
    print("\n" + "="*70)
    print("SISTEMA DE GESTIÓN RAG")
    print("="*70)
    print("\nOpciones disponibles:")
    print("1. Ver información del sistema")
    print("2. Ver documentos disponibles")
    print("3. Estimar tiempo de procesamiento")
    print("4. Verificar requisitos")
    print("5. Limpiar cache de modelos")
    print("6. Limpiar logs antiguos")
    print("7. Crear respaldo")
    print("8. Ver estadísticas completas")
    print("0. Salir")
    print("="*70)

def show_statistics():
    """
    Este método muestra estadísticas completas del sistema.
    Con esto damos una visión general del estado actual.
    """
    print("\n" + "="*70)
    print("ESTADÍSTICAS COMPLETAS DEL SISTEMA")
    print("="*70)
    
    # Aquí mostramos información del sistema
    print_system_info()
    
    # Aquí mostramos documentos disponibles
    print_documents_info()
    
    # Aquí mostramos estimación de procesamiento
    print_processing_estimate()
    
    # Aquí verificamos requisitos
    print_requirements_check()
    
    # Aquí mostramos información de cache
    cache_path = Path("modelos_cache")
    if cache_path.exists():
        cache_size = sum(f.stat().st_size for f in cache_path.rglob('*') if f.is_file())
        print("Cache de modelos:")
        from utils import format_bytes
        print(f"Tamaño: {format_bytes(cache_size)}")
    
    # Aquí mostramos información de logs
    logs_path = Path("logs")
    if logs_path.exists():
        log_files = list(logs_path.glob("*.log"))
        print("\nLogs:")
        print(f"Archivos: {len(log_files)}")
        if log_files:
            latest = max(log_files, key=lambda x: x.stat().st_mtime)
            print(f"Más reciente: {latest.name}")

def interactive_mode():
    """
    Este método ejecuta el modo interactivo.
    Con esto el usuario puede realizar múltiples operaciones.
    """
    while True:
        show_menu()
        
        try:
            # Aquí leemos la opción del usuario
            choice = input("\nSelecciona una opción: ").strip()
            
            if choice == "0":
                print("\n¡Chaoo!")
                break
            
            elif choice == "1":
                # Aquí mostramos información del sistema
                print_system_info()
                input("\nPresiona Enter para continuar...")
            
            elif choice == "2":
                # Aquí mostramos documentos disponibles
                print_documents_info()
                input("\nPresiona Enter para continuar...")
            
            elif choice == "3":
                # Aquí estimamos tiempo de procesamiento
                print_processing_estimate()
                input("\nPresiona Enter para continuar...")
            
            elif choice == "4":
                # Aquí verificamos requisitos
                print_requirements_check()
                input("\nPresiona Enter para continuar...")
            
            elif choice == "5":
                # Aquí limpiamos cache
                confirm = input("\n¿Estás seguro de limpiar el cache? (s/n): ")
                if confirm.lower() == 's':
                    clean_cache()
                else:
                    print("Operación cancelada")
                input("\nPresiona Enter para continuar...")
            
            elif choice == "6":
                # Aquí limpiamos logs
                keep = input("\n¿Cuántos logs recientes mantener? (default: 5): ")
                try:
                    keep_count = int(keep) if keep else 5
                    clean_logs(keep_last=keep_count)
                except ValueError:
                    print("Número inválido, usando 5 por defecto")
                    clean_logs(keep_last=5)
                input("\nPresiona Enter para continuar...")
            
            elif choice == "7":
                # Aquí creamos respaldo
                print("\nCreando respaldo...")
                create_backup()
                input("\nPresiona Enter para continuar...")
            
            elif choice == "8":
                # Aquí mostramos estadísticas completas
                show_statistics()
                input("\nPresiona Enter para continuar...")
            
            else:
                print("\nOpción inválida")
                input("\nPresiona Enter para continuar...")
        
        except KeyboardInterrupt:
            print("\n\n¡Chaoo!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")
            input("\nPresiona Enter para continuar...")

def main():
    """
    Esta función principal maneja argumentos de línea de comandos.
    Con esto permitimos tanto modo interactivo como comandos directos.
    """
    # Aquí configuramos el parser de argumentos
    parser = argparse.ArgumentParser(
        description="Sistema de gestión para RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python manage.py                  # Modo interactivo
  python manage.py --info           # Ver información del sistema
  python manage.py --docs           # Ver documentos disponibles
  python manage.py --check          # Verificar requisitos
  python manage.py --clean-cache    # Limpiar cache de modelos
  python manage.py --clean-logs     # Limpiar logs antiguos
  python manage.py --backup         # Crear respaldo
  python manage.py --stats          # Ver todas las estadísticas
        """
    )
    
    # Aquí agregamos los argumentos
    parser.add_argument(
        '--info',
        action='store_true',
        help='Muestra información del sistema'
    )
    
    parser.add_argument(
        '--docs',
        action='store_true',
        help='Muestra documentos disponibles'
    )
    
    parser.add_argument(
        '--estimate',
        action='store_true',
        help='Estima tiempo de procesamiento'
    )
    
    parser.add_argument(
        '--check',
        action='store_true',
        help='Verifica requisitos del sistema'
    )
    
    parser.add_argument(
        '--clean-cache',
        action='store_true',
        help='Limpia el cache de modelos'
    )
    
    parser.add_argument(
        '--clean-logs',
        action='store_true',
        help='Limpia logs antiguos'
    )
    
    parser.add_argument(
        '--keep-logs',
        type=int,
        default=5,
        help='Número de logs a mantener (default: 5)'
    )
    
    parser.add_argument(
        '--backup',
        action='store_true',
        help='Crea un respaldo de datos importantes'
    )
    
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Muestra todas las estadísticas'
    )
    
    # Aquí parseamos los argumentos
    args = parser.parse_args()
    
    # Aquí determinamos qué hacer según los argumentos
    if args.info:
        # Con esto mostramos información del sistema
        print_system_info()
    
    elif args.docs:
        # Con esto mostramos documentos disponibles
        print_documents_info()
    
    elif args.estimate:
        # Con esto estimamos tiempo de procesamiento
        print_processing_estimate()
    
    elif args.check:
        # Con esto verificamos requisitos
        print_requirements_check()
    
    elif args.clean_cache:
        # Con esto limpiamos el cache
        print("\nEsta operación eliminará todos los modelos descargados.")
        confirm = input("¿Continuar? (s/n): ")
        if confirm.lower() == 's':
            clean_cache()
        else:
            print("Operación cancelada")
    
    elif args.clean_logs:
        # Con esto limpiamos logs antiguos
        clean_logs(keep_last=args.keep_logs)
    
    elif args.backup:
        # Con esto creamos un respaldo
        create_backup()
    
    elif args.stats:
        # Con esto mostramos estadísticas completas
        show_statistics()
    
    else:
        # Si no hay argumentos, ejecutamos modo interactivo
        interactive_mode()

if __name__ == "__main__":
    main()