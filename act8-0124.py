
import os
import cv2
import numpy as np
import math
import urllib.request
import matplotlib.pyplot as plt

print("Alan Romero NC = 0124")

# Crear carpeta de salida
carpeta_salida = "resultados_0124"
os.makedirs(carpeta_salida, exist_ok=True)
print(f"[0124] Carpeta de resultados lista: '{carpeta_salida}/'")

# Descargar modelo facial ONNX
onnx_file = "face_detection_yunet_2023mar.onnx"

if not os.path.exists(onnx_file):
    print("[0124] Descargando modelo facial ONNX...")
    onnx_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    urllib.request.urlretrieve(onnx_url, onnx_file)

# Crear detector YuNet
detector = cv2.FaceDetectorYN.create(
    onnx_file,
    "",
    (320, 320),
    0.5,
    0.3,
    5000
)

def detectar_rostro_y_ojos(img_bgr, img_gray):
    h_img, w_img = img_bgr.shape[:2]

    detector.setInputSize((w_img, h_img))
    _, detecciones = detector.detect(img_bgr)

    rostros = []
    ojos = []

    if detecciones is not None and len(detecciones) > 0:

        mejor_det = max(detecciones, key=lambda d: d[-1])

        x, y, w, h = map(int, mejor_det[:4])

        x = max(0, x)
        y = max(0, y)
        w = min(w_img - x, w)
        h = min(h_img - y, h)

        rostros.append((x, y, w, h))

        # Coordenadas de los ojos
        for i in [4, 6]:
            ojo_x = int(mejor_det[i])
            ojo_y = int(mejor_det[i + 1])

            ew = max(15, int(w * 0.22))
            eh = max(12, int(h * 0.15))

            ojos.append((
                max(0, ojo_x - ew // 2),
                max(0, ojo_y - eh // 2),
                ew,
                eh
            ))

    return rostros, ojos


# Imagen que se va a procesar
imagenes = ["alpacino.jpg"]

for nombre_archivo in imagenes:

    base = nombre_archivo.split(".")[0]

    print(f"\n{'='*60}")
    print(f"[0124] PROCESANDO IMAGEN: {nombre_archivo}")
    print(f"{'='*60}")

    # =========================================================================
    # 1. CARGA DE IMAGEN
    # =========================================================================

    img_bgr = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)

    if img_bgr is None:
        print(f"[0124] ERROR: No se encontró '{nombre_archivo}'.")
        continue

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    ruta_1 = f"{carpeta_salida}/0124_{base}_1_original.png"

    plt.figure(figsize=(5, 5))
    plt.imshow(img_rgb)
    plt.title(f"0124 - 1. Original: {nombre_archivo}")
    plt.axis("off")
    plt.savefig(ruta_1, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 1. Imagen original guardada: {ruta_1}")

    # =========================================================================
    # 2. SEPARACIÓN DE CANALES RGB
    # =========================================================================

    blue_img = np.zeros_like(img_rgb)
    blue_img[:, :, 2] = img_bgr[:, :, 0]

    green_img = np.zeros_like(img_rgb)
    green_img[:, :, 1] = img_bgr[:, :, 1]

    red_img = np.zeros_like(img_rgb)
    red_img[:, :, 0] = img_bgr[:, :, 2]

    ruta_2 = f"{carpeta_salida}/0124_{base}_2_canales_rgb.png"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(f"0124 - 2. Canales RGB ({nombre_archivo})")

    axes[0].imshow(blue_img)
    axes[0].set_title("blue channel")
    axes[0].axis("off")

    axes[1].imshow(green_img)
    axes[1].set_title("green channel")
    axes[1].axis("off")

    axes[2].imshow(red_img)
    axes[2].set_title("red channel")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_2, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 2. Canales RGB guardados: {ruta_2}")

    # =========================================================================
    # 3. ESCALA DE GRISES
    # =========================================================================

    img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)

    ruta_3 = f"{carpeta_salida}/0124_{base}_3_escala_grises.png"

    plt.figure(figsize=(5, 5))
    plt.imshow(img_gray, cmap="gray")
    plt.title(f"0124 - 3. Escala de grises ({nombre_archivo})")
    plt.axis("off")
    plt.savefig(ruta_3, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 3. Escala de grises guardada: {ruta_3}")

    # =========================================================================
    # 4. DETECCIÓN DE ROSTRO Y OJOS
    # =========================================================================

    img_face = img_rgb.copy()
    img_face_eyes = img_rgb.copy()

    faces_detected, eyes_detected = detectar_rostro_y_ojos(
        img_bgr, img_gray
    )

    print(f"[0124] 4. Rostros detectados: {len(faces_detected)}")

    angulo = 0.0

    if len(faces_detected) > 0:

        x, y, w, h = faces_detected[0]

        cv2.rectangle(
            img_face, (x, y), (x + w, y + h),
            (0, 255, 0), 3
        )

        cv2.rectangle(
            img_face_eyes, (x, y), (x + w, y + h),
            (0, 255, 0), 3
        )

        centros_ojos = []

        for ex, ey, ew, eh in eyes_detected:

            cv2.rectangle(
                img_face_eyes,
                (ex, ey),
                (ex + ew, ey + eh),
                (255, 255, 255),
                3
            )

            centros_ojos.append(
                (ex + ew // 2, ey + eh // 2)
            )

        if len(centros_ojos) >= 2:

            ojo1, ojo2 = centros_ojos[:2]

            if ojo1[0] > ojo2[0]:
                ojo1, ojo2 = ojo2, ojo1

            angulo = math.degrees(
                math.atan2(
                    ojo2[1] - ojo1[1],
                    ojo2[0] - ojo1[0]
                )
            )

    else:
        print("[0124] No se detectó ningún rostro. Se omitirá el recorte.")

    ruta_4 = f"{carpeta_salida}/0124_{base}_4_deteccion.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0124 - 4. Detección de rostro y ojos")

    axes[0].imshow(img_face)
    axes[0].set_title("Detección de rostro")
    axes[0].axis("off")

    axes[1].imshow(img_face_eyes)
    axes[1].set_title("Detección de rostro y ojos")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_4, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 4. Detección guardada: {ruta_4}")

    # Si no se detectó rostro, continuar con los demás procesos
    if len(faces_detected) == 0:
        print("[0124] No se pueden realizar los procesos de recorte.")
        continue

    # =========================================================================
    # 5. ENDEREZAR IMAGEN
    # =========================================================================

    angulo_aplicado = angulo if abs(angulo) > 0.5 else 0.0

    rows, cols = img_rgb.shape[:2]

    M = cv2.getRotationMatrix2D(
        (cols / 2, rows / 2),
        angulo_aplicado,
        1
    )

    img_rotated = cv2.warpAffine(
        img_rgb, M, (cols, rows)
    )

    ruta_5 = f"{carpeta_salida}/0124_{base}_5_enderezada.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0124 - 5. Enderezado ({nombre_archivo})")

    axes[0].imshow(img_rgb)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(img_rotated)
    axes[1].set_title("rotated")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_5, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 5. Imagen enderezada: {ruta_5}")

    # =========================================================================
    # 6. RECORTE DE LA CARA
    # =========================================================================

    img_recuadros_padding = img_rotated.copy()

    faces_rot, _ = detectar_rostro_y_ojos(
        cv2.cvtColor(img_rotated, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(img_rotated, cv2.COLOR_RGB2GRAY)
    )

    if len(faces_rot) > 0:
        x, y, w, h = faces_rot[0]
    else:
        x, y, w, h = faces_detected[0]

    p = 25

    cv2.rectangle(
        img_recuadros_padding,
        (x, y), (x + w, y + h),
        (0, 255, 0), 2
    )

    y1 = max(0, y - p)
    y2 = min(rows, y + h + p)

    x1 = max(0, x - p)
    x2 = min(cols, x + w + p)

    cv2.rectangle(
        img_recuadros_padding,
        (x1, y1), (x2, y2),
        (0, 255, 0), 2
    )

    img_crop = img_rotated[y1:y2, x1:x2]

    ruta_6 = f"{carpeta_salida}/0124_{base}_6_recorte.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0124 - 6. Recorte de cara ({nombre_archivo})")

    axes[0].imshow(img_recuadros_padding)
    axes[0].set_title("Área con padding")
    axes[0].axis("off")

    axes[1].imshow(img_crop)
    axes[1].set_title("Recorte final")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_6, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 6. Recorte guardado: {ruta_6}")

    # =========================================================================
    # 7. REDIMENSIONAMIENTO
    # =========================================================================

    tamano = (300, 300)

    res_cubic = cv2.resize(
        img_crop, tamano,
        interpolation=cv2.INTER_CUBIC
    )

    res_lanczos = cv2.resize(
        img_crop, tamano,
        interpolation=cv2.INTER_LANCZOS4
    )

    res_linear = cv2.resize(
        img_crop, tamano,
        interpolation=cv2.INTER_LINEAR
    )

    res_area = cv2.resize(
        img_crop, tamano,
        interpolation=cv2.INTER_AREA
    )

    ruta_7 = f"{carpeta_salida}/0124_{base}_7_redimensionamiento.png"

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    fig.suptitle(f"0124 - 7. Métodos de interpolación")

    axes[0, 0].imshow(res_cubic)
    axes[0, 0].set_title("cubic")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(res_lanczos)
    axes[0, 1].set_title("lanczos")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(res_linear)
    axes[1, 0].set_title("linear")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(res_area)
    axes[1, 1].set_title("area")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_7, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 7. Redimensionamiento guardado: {ruta_7}")

    # =========================================================================
    # 8. NORMALIZACIÓN
    # =========================================================================

    norm_img = np.zeros_like(res_linear)

    norm_img = cv2.normalize(
        res_linear,
        norm_img,
        0,
        255,
        cv2.NORM_MINMAX
    )

    ruta_8 = f"{carpeta_salida}/0124_{base}_8_normalizacion.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0124 - 8. Normalización ({nombre_archivo})")

    axes[0].imshow(res_linear)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(norm_img)
    axes[1].set_title("normalized")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_8, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[0124] 8. Normalización guardada: {ruta_8}")

print("\n[0124] ¡Listo! Los resultados de alpacino.jpg")
print(f"se guardaron en '{carpeta_salida}/'.")

print("Alan Romero NC = 0124")
