import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

FOLDER = "known_faces"


def build_database():

    database = {}

    for filename in os.listdir(FOLDER):

        path = os.path.join(FOLDER, filename)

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


def register_from_camera():

    name = input("Enter person's name: ").strip()

    if not name:
        print("Invalid name")
        return

    cap = cv2.VideoCapture(0)

    print("\nPress SPACE to capture")
    print("Press ESC to cancel")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        cv2.putText(
            frame,
            f"Register: {name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1)

        # SPACE
        if key == 32:

            faces = app.get(frame)

            if len(faces) == 0:
                print("No face detected")
                continue

            filename = f"{name}.jpg"

            path = os.path.join(FOLDER, filename)

            cv2.imwrite(path, frame)

            print(f"Saved: {filename}")

            break

        # ESC
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\nUpdating database...")
    build_database()


while True:

    print("\n===== FACE REGISTRATION =====")
    print("1. Build database from folder")
    print("2. Register person using webcam")
    print("3. Exit")

    choice = input("Choose: ")

    if choice == "1":
        build_database()

    elif choice == "2":
        register_from_camera()

    elif choice == "3":
        break

    else:
        print("Invalid choice")