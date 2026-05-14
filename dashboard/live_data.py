import time
import random
from datetime import datetime, timezone

import firebase_admin
from firebase_admin import credentials, db


FIREBASE_KEY_PATH = "../ml/firebase_key.json"
DATABASE_URL = "https://classroom-stress-project-default-rtdb.firebaseio.com"
SESSION_ID = "session_001"
UPDATE_SECONDS = 10


STUDENTS = {
    "student_1": {"device_id": "band_1", "base_hr": 76},
    "student_2": {"device_id": "band_2", "base_hr": 82},
    "student_3": {"device_id": "band_3", "base_hr": 79},
}


def init_firebase():
    if not firebase_admin._apps:
        cred = credentials.Certificate(FIREBASE_KEY_PATH)
        firebase_admin.initialize_app(cred, {"databaseURL": DATABASE_URL})


def push_student(student_id, heart_rate, device_id, mode):
    ref = db.reference(f"sessions/{SESSION_ID}/students/{student_id}/latest")
    ref.update({
        "heart_rate": int(heart_rate),
        "device_status": "Connected",
        "device_id": device_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "live_gateway_3_students",
        "demo_mode": mode,
    })


def generate_hr(base_hr, mode):
    if mode == "low":
        return random.randint(base_hr - 4, base_hr + 6)
    if mode == "moderate":
        return random.randint(base_hr + 8, base_hr + 20)
    if mode == "high":
        return random.randint(base_hr + 20, base_hr + 38)
    return random.randint(base_hr - 3, base_hr + 5)


def modes_for_cycle(cycle):
    # Each stage lasts 6 updates = about 1 minute when UPDATE_SECONDS is 10.
    stage = (cycle // 6) % 5
    if stage == 0:
        return {"student_1": "low", "student_2": "low", "student_3": "low"}
    if stage == 1:
        return {"student_1": "moderate", "student_2": "low", "student_3": "low"}
    if stage == 2:
        return {"student_1": "moderate", "student_2": "high", "student_3": "low"}
    if stage == 3:
        return {"student_1": "high", "student_2": "moderate", "student_3": "moderate"}
    return {"student_1": "low", "student_2": "moderate", "student_3": "high"}


def main():
    init_firebase()
    print("Live Firebase HR gateway started for 3 students.")
    print("Writing to sessions/session_001/students/student_1..student_3/latest")
    print("Press Ctrl + C to stop.\n")

    cycle = 0
    while True:
        modes = modes_for_cycle(cycle)
        printed = []

        for student_id, config in STUDENTS.items():
            mode = modes[student_id]
            hr = generate_hr(config["base_hr"], mode)
            push_student(student_id, hr, config["device_id"], mode)
            printed.append(f"{student_id}={hr} BPM ({mode})")

        print(f"{datetime.now().strftime('%H:%M:%S')} | " + " | ".join(printed))
        cycle += 1
        time.sleep(UPDATE_SECONDS)


if __name__ == "__main__":
    main()
