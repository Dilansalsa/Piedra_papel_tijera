import cv2
import mediapipe as mp
import random
import time
import os

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


OPCIONES_TEXTO = {0: "PIEDRA", 1: "PAPEL", 2: "TIJERA"}


imagenes_pc = {}

def cargar_y_redimensionar(nombre_archivo):
    if not os.path.exists(nombre_archivo):
        print(f"no encontre {nombre_archivo}. usar un cuadro negro.")
        return None
    
    img = cv2.imread(nombre_archivo, cv2.IMREAD_UNCHANGED)
    return cv2.resize(img, (180, 180))

print("cagando imagenes...")
img_piedra = cargar_y_redimensionar("piedra.png")
img_papel = cargar_y_redimensionar("papel.png")
img_tijera = cargar_y_redimensionar("tijera.png")

imagenes_pc = {0: img_piedra, 1: img_papel, 2: img_tijera}


def superponer_imagen(fondo, imagen_overlay, x, y):
    
    if imagen_overlay is None: return

    h, w = imagen_overlay.shape[:2] 
    
    if y + h > fondo.shape[0] or x + w > fondo.shape[1]:
        return 

    overlay_img = imagen_overlay[:, :, :3]
    overlay_mask = imagen_overlay[:, :, 3:] / 255.0 
    
    fondo_seccion = fondo[y:y+h, x:x+w]

    mezcla = (overlay_img * overlay_mask) + (fondo_seccion * (1.0 - overlay_mask))

    fondo[y:y+h, x:x+w] = mezcla

def detectar_gesto(landmarks):
    dedos_tips = [8, 12, 16, 20]
    dedos_pips = [6, 10, 14, 18]
    dedos_levantados = 0

    for i in range(4):
        if landmarks[dedos_tips[i]].y < landmarks[dedos_pips[i]].y:
            dedos_levantados += 1

    if dedos_levantados == 0: return 0 
    elif dedos_levantados == 4: return 1 
    elif dedos_levantados == 2:
        if (landmarks[8].y < landmarks[6].y) and (landmarks[12].y < landmarks[10].y):
            return 2 
    return -1


def determinar_ganador(jugador, computadora):
    if jugador == computadora: return "EMPATE"
    elif (jugador == 0 and computadora == 2) or \
         (jugador == 1 and computadora == 0) or \
         (jugador == 2 and computadora == 1):
        return "GANASTE"
    else: return "PERDISTE..."



cap = cv2.VideoCapture(0)

ESTADO_ESPERA = 0
ESTADO_CONTEO = 1
ESTADO_RESULTADO = 2

estado_actual = ESTADO_ESPERA
tiempo_inicio = 0
eleccion_pc = -1
resultado_texto = ""
eleccion_usuario = -1

with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        image = cv2.flip(image, 1)
        alto, ancho, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        gesto_actual_frame = -1 

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesto_actual_frame = detectar_gesto(hand_landmarks.landmark)

        if estado_actual == ESTADO_ESPERA:
            cv2.putText(image, "Presiona ESPACIO para jugar", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            if gesto_actual_frame != -1:
                cv2.putText(image, f"Detectado: {OPCIONES_TEXTO[gesto_actual_frame]}", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            if cv2.waitKey(1) & 0xFF == 32:
                estado_actual = ESTADO_CONTEO
                tiempo_inicio = time.time()

        elif estado_actual == ESTADO_CONTEO:
            tiempo_transcurrido = time.time() - tiempo_inicio
            if tiempo_transcurrido < 1: mensaje = "3"
            elif tiempo_transcurrido < 2: mensaje = "2"
            elif tiempo_transcurrido < 3: mensaje = "1"
            else:
                mensaje = "YA"
                eleccion_pc = random.randint(0, 2)
                eleccion_usuario = gesto_actual_frame
                
                if eleccion_usuario != -1:
                    resultado_texto = determinar_ganador(eleccion_usuario, eleccion_pc)
                else:
                    resultado_texto = "No vi tu mano :("
                
                estado_actual = ESTADO_RESULTADO
                tiempo_inicio = time.time() 

            cv2.putText(image, mensaje, (int(ancho/2)-50, int(alto/2)), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 165, 255), 10)

        elif estado_actual == ESTADO_RESULTADO:
            tiempo_transcurrido = time.time() - tiempo_inicio
            
            if eleccion_pc in imagenes_pc and imagenes_pc[eleccion_pc] is not None:
                superponer_imagen(image, imagenes_pc[eleccion_pc], 50, 50)
                cv2.putText(image, "PC eligio:", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                
                cv2.putText(image, f"PC: {OPCIONES_TEXTO[eleccion_pc]}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            
            color_res = (0, 255, 0) if "GANASTE" in resultado_texto else (0, 0, 255)
            if "EMPATE" in resultado_texto: color_res = (255, 255, 0)
            
            cv2.putText(image, resultado_texto, (150, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, color_res, 5)
            
            if tiempo_transcurrido > 4:
                estado_actual = ESTADO_ESPERA

        cv2.imshow('piedra, Papel o tijera IA', image)
        if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()