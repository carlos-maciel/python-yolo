from ultralytics import YOLO
import cv2

# Carrega o modelo
model = YOLO("yolov8n.pt")  # leve
# model = YOLO("yolov8s.pt")  # mais precisão

# Abre a webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro ao acessar a câmera.")
    exit()

print("Pressione 'S' para sair.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Faz a detecção
    results = model(frame, conf=0.4, verbose=False)
    annotated = results[0].plot()

    # Mostra o resultado
    cv2.imshow("Webcam", annotated)

    # Sai da webcam com a letra 's'
    if cv2.waitKey(1) & 0xFF == ord('s'):
        break

cap.release()
cv2.destroyAllWindows()
print("Captura finalizada.")
