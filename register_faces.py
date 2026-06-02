import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

database = {}

folder = "known_faces"

for filename in os.listdir(folder):

    path = os.path.join(folder, filename)

    img = cv2.imread(path)

    if img is None:
        print(f"Cannot read {filename}")
        continue

    faces = app.get(img)

    if len(faces) == 0:
        print(f"No face found in {filename}")
        continue

    embedding = faces[0].embedding

    name = os.path.splitext(filename)[0]

    database[name] = embedding

    print(f"Registered: {name}")

np.save("face_database.npy", database)

print("\nDatabase saved successfully!")