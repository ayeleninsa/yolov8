"""
Detector de objetos en tiempo real con YOLOv8 y cámara de notebook
Autor: Proyecto de Control de Laboratorio
Presiona 'q' para salir
"""

import cv2
from ultralytics import YOLO

def main():
    print("=" * 50)
    print("INICIANDO DETECTOR YOLOv8 CON CÁMARA")
    print("=" * 50)
    
    # 1. Cargar el modelo YOLOv8 pre-entrenado
    print("\n[1/4] Cargando modelo YOLOv8 nano...")
    try:
        modelo = YOLO('yolov8n.pt')  # Modelo más rápido
        print("✓ Modelo cargado exitosamente")
    except Exception as e:
        print(f"✗ Error al cargar modelo: {e}")
        return
    
    # 2. Inicializar la cámara
    print("\n[2/4] Inicializando cámara...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ Error: No se pudo acceder a la cámara")
        print("  Consejos:")
        print("  - Verifica que ninguna otra app use la cámara")
        print("  - Prueba con cap = cv2.VideoCapture(1) si tienes múltiples cámaras")
        return
    
    print("✓ Cámara inicializada correctamente")
    
    # Optimizar para mejor rendimiento
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("  - Resolución ajustada a 640x480 para mejor rendimiento")
    
    print("\n[3/4] ¡Detector listo!")
    print("-" * 50)
    print("OBJETOS QUE PUEDE DETECTAR (modelo pre-entrenado):")
    print("  • person (persona)  • laptop  • chair (silla)")
    print("  • book (libro)      • cell phone  • tv")
    print("  • keyboard          • mouse   • bottle")
    print("-" * 50)
    print("Presiona 'q' para salir")
    print("Presiona 's' para guardar una captura")
    print("=" * 50)
    
    # Variables para estadísticas
    frame_count = 0
    
    # 4. Bucle principal
    while True:
        # Leer fotograma
        success, frame = cap.read()
        
        if not success:
            print("✗ Error al capturar fotograma")
            break
        
        # Procesar cada 2 fotogramas para ahorrar CPU (opcional)
        # frame_count += 1
        # if frame_count % 2 != 0:
        #     continue
        
        # Ejecutar YOLOv8
        resultados = modelo(frame, stream=True)
        
        # Dibujar detecciones
        for resultado in resultados:
            frame_con_detecciones = resultado.plot()
            
            # Agregar contador de objetos en la esquina
            num_objetos = len(resultado.boxes)
            cv2.putText(frame_con_detecciones, 
                       f"Objetos detectados: {num_objetos}",
                       (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.8,
                       (0, 255, 0),
                       2)
        
        # Mostrar resultado
        cv2.imshow('DETECTOR YOLOv8 - Control de Laboratorio', frame_con_detecciones)
        
        # Capturar teclas
        tecla = cv2.waitKey(1) & 0xFF
        
        if tecla == ord('q'):
            print("\n[4/4] Saliendo del programa...")
            break
        elif tecla == ord('s'):
            # Guardar captura
            nombre_archivo = "captura_yolo.png"
            cv2.imwrite(nombre_archivo, frame_con_detecciones)
            print(f"✓ Captura guardada como '{nombre_archivo}'")
    
    # Limpiar recursos
    cap.release()
    cv2.destroyAllWindows()
    print("✓ Recursos liberados")
    print("=" * 50)
    print("PROGRAMA FINALIZADO")
    print("=" * 50)

if __name__ == "__main__":
    main()