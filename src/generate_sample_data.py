"""Generate a synthetic appointments dataset for demo and testing."""
from pathlib import Path
import random
import pandas as pd
import numpy as np

SPECIALTIES = [
    "Physiotherapy", "Cardiology", "General Practice", "Dermatology",
    "Pediatrics", "Dental", "Ophthalmology", "Psychiatry"
]
PLACES = ["CityA", "CityB", "CityC", "CityD"]


def make_records(start_date="2024-01-01", days=180, daily_volume=20):
    start = pd.to_datetime(start_date)
    records = []
    appointment_id = 1000
    patient_id = 2000

    for day_offset in range(days):
        date = start + pd.Timedelta(days=day_offset)
        for _ in range(daily_volume + random.randint(-5, 5)):
            age = int(np.clip(np.random.normal(45, 18), 3, 90))
            hipertension = int(np.random.rand() < 0.22)
            diabetes = int(np.random.rand() < 0.13)
            alcoholism = int(np.random.rand() < 0.05)
            handcap = int(np.random.rand() < 0.06)
            scholarship = int(np.random.rand() < 0.18)
            sms_received = int(np.random.rand() < 0.75)
            specialty = random.choice(SPECIALTIES)
            place = random.choice(PLACES)
            no_show_prob = 0.12
            no_show_prob += 0.05 if age < 18 else 0.0
            no_show_prob += 0.07 if age >= 65 else 0.0
            no_show_prob += 0.06 if hipertension or diabetes else 0.0
            no_show_prob += 0.08 if sms_received == 0 else -0.02
            no_show_prob += 0.04 if scholarship == 1 else 0.0
            no_show_prob += 0.03 if place == "CityC" else 0.0
            no_show_prob = np.clip(no_show_prob, 0.03, 0.55)
            no_show = "yes" if random.random() < no_show_prob else "no"

            records.append({
                "appointment_id": appointment_id,
                "patient_id": patient_id,
                "appointment_date_continuous": date.strftime("%Y-%m-%d"),
                "age": age,
                "specialty": specialty,
                "place": place,
                "Hipertension": hipertension,
                "Diabetes": diabetes,
                "Alcoholism": alcoholism,
                "Handcap": handcap,
                "Scholarship": scholarship,
                "SMSreceived": sms_received,
                "no_show": no_show,
            })
            appointment_id += 1
            patient_id += 1

    return pd.DataFrame(records)


def generate_sample_csv(output_path: str = "data/appointments.csv", rows=3600):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = make_records(days=180, daily_volume=20)
    df.to_csv(output, index=False)
    print(f"Synthetic dataset saved to {output.resolve()}")


if __name__ == "__main__":
    generate_sample_csv()
