import numpy as np
import face_recognition


def get_descriptor(image_file):
    try:
        image = face_recognition.load_image_file(image_file)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) == 0:
            return None
        return encodings[0].tolist()
    except Exception:
        return None


def compare_descriptors(d1, d2, threshold=0.6):
    d1 = np.array(d1)
    d2 = np.array(d2)
    distance = np.linalg.norm(d1 - d2)
    match = distance <= threshold
    return {"match": match, "distance": float(distance)}
