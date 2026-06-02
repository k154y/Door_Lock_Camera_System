import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Load database
database = np.load(
    "face_database.npy",
    allow_pickle=True
).item()

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

# Webcam
cap = cv2.VideoCapture(0)

THRESHOLD = 0.55

while True:

    ret, frame = cap.read()

    if not ret:
        break

    faces = app.get(frame)

    for face in faces:

        embedding = face.embedding

        name = "UNKNOWN"
        best_score = 0

        for person_name, known_embedding in database.items():

            similarity = np.dot(
                embedding,
                known_embedding
            ) / (
                np.linalg.norm(embedding)
                * np.linalg.norm(known_embedding)
            )

            if similarity > best_score:
                best_score = similarity
                name = person_name

        if best_score < THRESHOLD:
            name = "UNKNOWN"

        bbox = face.bbox.astype(int)

        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"{name} ({best_score:.2f})"

        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Face Recognition",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()