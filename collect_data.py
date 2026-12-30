import requests
from pathlib import Path

base_url = "https://storage.googleapis.com/openimages/v7/"

files = [
    "oidv7-class-descriptions.csv",
    "oidv7-val-annotations-human-imagelabels.csv",
    "oidv7-train-annotations-human-imagelabels.csv"
]

for filename in files:
    path = Path("annotations") / filename

    if not path.exists():
        print(f"Downloading {filename}...")

        with requests.get(base_url + filename,
                          stream=True, timeout=120) as response:

            response.raise_for_status()
            temp_path = path.with_suffix(".part")

            with open(temp_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file.write(chunk)

            temp_path.rename(path)

        print(f"Downloaded {filename}")

import csv

with open("annotations/oidv7-class-descriptions.csv") as file:
    reader = csv.reader(file)

    for row in reader:
        if row[1] == "Duck":
            duck_id = row[0]
            print(duck_id)
            break

duck_ids = []
no_duck_ids = []

with open("annotations/oidv7-train-annotations-human-imagelabels.csv") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["LabelName"] == duck_id:
            if float(row["Confidence"]) == 1.0:
                duck_ids.append(row["ImageID"])

            elif float(row["Confidence"]) == 0.0:
                no_duck_ids.append(row["ImageID"])

print("Ducks:", len(duck_ids))
print("No ducks:", len(no_duck_ids))