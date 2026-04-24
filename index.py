"""
DETECTOR DE UNA SOLA PERSONA ESPECÍFICA
Usa DeepFace + YOLOv8 - Compatible con Python 3.11, 3.12, 3.13
"""

import cv2
import numpy as np
import os
from ultralytics import YOLO
from deepface import DeepFace

class DetectorUnaPersona:
    def __init__(self, carpeta_fotos_referencia, nombre_persona, umbral_similitud=0.6):
        """
        Inicializa el detector con fotos de la persona que quieres detectar
        
        Args:
            carpeta_fotos_referencia: Carpeta con 3-5 fotos de la persona
            nombre_persona: Nombre de la persona (ej: "Juan Perez", "Profesor", etc.)
            umbral_similitud: Entre 0.3 (muy estricto) y 0.8 (más permisivo)
        """
        print("\n" + "="*60)
        print("    DETECTOR DE UNA PERSONA ESPECÍFICA")
        print("    DeepFace + YOLOv8")
        print("="*60)
        
        # Guardar el nombre
        self.nombre_persona = nombre_persona
        
        # 1. Cargar YOLOv8 (detección de personas)
        print("\n[1/3] Cargando YOLOv8...")
        self.yolo = YOLO('yolov8n.pt')  # 'yolov8n.pt' es el más rápido
        print("      ✓ YOLOv8 listo")
        
        # 2. Cargar el embedding de la persona objetivo
        print(f"\n[2/3] Cargando fotos de {self.nombre_persona} desde:")
        print(f"      {carpeta_fotos_referencia}")
        self.embedding_referencia = self._cargar_embedding_promedio(carpeta_fotos_referencia)
        print("      ✓ Embedding facial generado")
        
        # 3. Configuración
        self.umbral = umbral_similitud
        print(f"\n[3/3] Configuración:")
        print(f"      Persona objetivo: {self.nombre_persona}")
        print(f"      Umbral de similitud: {self.umbral}")
        print(f"      (Más bajo = más estricto, más alto = más permisivo)")
        
        print("\n" + "-"*60)
        print("  LISTO - La cámara se abrirá automáticamente")
        print("  Presiona 'q' para salir")
        print("  Presiona 's' para guardar captura")
        print("-"*60)
        
        # Para estadísticas
        self.ultima_deteccion = False
        
    def _cargar_embedding_promedio(self, carpeta):
        """
        Carga todas las fotos de la carpeta y calcula el embedding promedio
        Esto hace que la detección sea más robusta
        """
        # Buscar todas las imágenes
        extensiones = ('.jpg', '.jpeg', '.png')
        fotos = [f for f in os.listdir(carpeta) if f.lower().endswith(extensiones)]
        
        if len(fotos) == 0:
            raise Exception(f"No se encontraron fotos en {carpeta}")
        
        print(f"      Encontradas {len(fotos)} foto(s):")
        embeddings = []
        
        for foto in fotos:
            ruta = os.path.join(carpeta, foto)
            print(f"        - {foto}")
            
            try:
                # Extraer embedding usando FaceNet
                resultado = DeepFace.represent(
                    img_path=ruta,
                    model_name='Facenet',
                    enforce_detection=False
                )
                embedding = resultado[0]["embedding"]
                embeddings.append(embedding)
                
            except Exception as e:
                print(f"          ⚠️ Advertencia: No se detectó rostro claro en esta foto")
                continue
        
        if len(embeddings) == 0:
            raise Exception("No se pudo detectar ningún rostro en las fotos")
        
        # Promedio de todos los embeddings para mayor robustez
        return np.mean(embeddings, axis=0)
    
    def _comparar_rostro(self, rostro_recortado):
        """
        Compara un rostro recortado con el embedding de referencia
        Retorna (es_target, similitud)
        """
        try:
            # Extraer embedding del rostro detectado
            resultado = DeepFace.represent(
                img_path=rostro_recortado,
                model_name='Facenet',
                enforce_detection=False
            )
            embedding_detectado = resultado[0]["embedding"]
            
            # Calcular similitud coseno
            similitud = np.dot(embedding_detectado, self.embedding_referencia) / (
                np.linalg.norm(embedding_detectado) * np.linalg.norm(self.embedding_referencia)
            )
            
            return similitud >= self.umbral, similitud
        
        except Exception:
            return False, 0.0
    
    def ejecutar(self, fuente_camara=0):
        """
        Ejecuta el detector en tiempo real
        
        Args:
            fuente_camara: 0 para cámara de notebook, o ruta de video
        """
        # Abrir cámara
        cap = cv2.VideoCapture(fuente_camara)
        
        if not cap.isOpened():
            print("\n❌ ERROR: No se pudo abrir la cámara")
            print("   Verifica que ninguna otra app esté usando la cámara")
            return
        
        # Mejorar rendimiento
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print(f"\n🎥 Cámara activada. Buscando a {self.nombre_persona}...\n")
        
        # Variables de control
        frame_skip = 1
        
        while True:
            # Leer frame
            ret, frame = cap.read()
            if not ret:
                break
            
            # Copia para dibujar
            frame_display = frame.copy()
            
            # Detectar personas con YOLOv8
            resultados = self.yolo(frame)
            
            persona_encontrada = False
            mejor_similitud = 0.0
            
            # Procesar cada persona detectada
            for resultado in resultados:
                if resultado.boxes is not None:
                    for box in resultado.boxes:
                        # Clase 0 = persona
                        if int(box.cls[0]) == 0:
                            # Coordenadas de la persona
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            confianza = float(box.conf[0])
                            
                            # Estimar zona del rostro (parte superior)
                            rostro_ancho = int((x2 - x1) * 0.5)
                            rostro_alto = int((y2 - y1) * 0.3)
                            rostro_x1 = x1 + int((x2 - x1) * 0.25)
                            rostro_x2 = rostro_x1 + rostro_ancho
                            rostro_y1 = y1 + 5
                            rostro_y2 = rostro_y1 + rostro_alto
                            
                            # Verificar que las coordenadas sean válidas
                            if (rostro_y2 > rostro_y1 and rostro_x2 > rostro_x1 and
                                rostro_y2 <= frame.shape[0] and rostro_x2 <= frame.shape[1]):
                                
                                # Recortar el rostro
                                rostro = frame[rostro_y1:rostro_y2, rostro_x1:rostro_x2]
                                
                                if rostro.size > 0 and rostro.shape[0] > 30:
                                    # Comparar con la persona objetivo
                                    es_target, similitud = self._comparar_rostro(rostro)
                                    
                                    if es_target:
                                        persona_encontrada = True
                                        mejor_similitud = max(mejor_similitud, similitud)
                                        
                                        # RECUADRO VERDE - ES LA PERSONA
                                        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                                        cv2.rectangle(frame_display, (rostro_x1, rostro_y1), (rostro_x2, rostro_y2), (0, 255, 0), 2)
                                        
                                        # TEXTO CON EL NOMBRE DE LA PERSONA
                                        texto = f"{self.nombre_persona} ({similitud:.2f})"
                                        cv2.putText(frame_display, texto, 
                                                  (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                                  0.7, (0, 255, 0), 2)
                                    else:
                                        # RECUADRO GRIS - Otra persona
                                        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (128, 128, 128), 2)
                            else:
                                # Si no podemos estimar el rostro, mostrar solo la persona
                                cv2.rectangle(frame_display, (x1, y1), (x2, y2), (128, 128, 128), 2)
            
            # Mostrar estado general
            if persona_encontrada:
                estado = f"✅ {self.nombre_persona} DETECTADO (confianza: {mejor_similitud:.2f})"
                color_estado = (0, 255, 0)
                self.ultima_deteccion = True
            else:
                estado = f"🔍 BUSCANDO A {self.nombre_persona}..."
                color_estado = (0, 165, 255)
                self.ultima_deteccion = False
            
            cv2.putText(frame_display, estado, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_estado, 2)
            
            # Instrucciones
            cv2.putText(frame_display, "Q = Salir | S = Captura", (10, frame.shape[0]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Mostrar
            cv2.imshow(f'Buscando a {self.nombre_persona} - YOLOv8 + DeepFace', frame_display)
            
            # Teclas
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('q'):
                print(f"\n👋 Saliendo... (búsqueda de {self.nombre_persona} finalizada)")
                break
            elif tecla == ord('s'):
                nombre = f"captura_{self.nombre_persona if persona_encontrada else 'sin_target'}.png"
                cv2.imwrite(nombre, frame_display)
                print(f"📸 Captura guardada: {nombre}")
        
        # Limpiar
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Programa finalizado\n")


def main():
    # ================================================================
    # CONFIGURACIÓN - ¡CAMBIAR SEGÚN TU PROYECTO!
    # ================================================================
    
    # Ruta a la carpeta con las fotos de la persona
    CARPETA_FOTOS = "dataset/persona_target"
    
    # ⭐ NOMBRE DE LA PERSONA (aparecerá en el recuadro verde)
    NOMBRE_PERSONA = "Preceptora Fiorela"  # <--- CAMBIA ESTO por el nombre real
    
    # Umbral de similitud (0.3 a 0.8)
    UMBRAL = 0.6
    
    # ================================================================
    
    # Verificar que la carpeta existe
    if not os.path.exists(CARPETA_FOTOS):
        print(f"\n❌ ERROR: No se encuentra la carpeta '{CARPETA_FOTOS}'")
        print("\n   SOLUCIÓN:")
        print("   1. Crea la carpeta manualmente")
        print("   2. Pon dentro 3-5 fotos de la persona a detectar")
        print("   3. Las fotos deben mostrar el rostro claramente")
        print("\n   Estructura esperada:")
        print(f"   {CARPETA_FOTOS}/")
        print("       foto1.jpg")
        print("       foto2.jpg")
        print("       foto3.jpg")
        return
    
    try:
        # Crear y ejecutar detector con el nombre de la persona
        detector = DetectorUnaPersona(
            carpeta_fotos_referencia=CARPETA_FOTOS,
            nombre_persona=NOMBRE_PERSONA,
            umbral_similitud=UMBRAL
        )
        detector.ejecutar()
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\n   Posibles causas:")
        print("   - Las fotos no tienen rostros claramente visibles")
        print("   - DeepFace necesita descargar modelos (solo la primera vez)")
        print("   - Verifica tu conexión a internet")

if __name__ == "__main__":
    main()