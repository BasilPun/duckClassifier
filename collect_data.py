#part 1, downloading csv files to find exactly which files we want to
#download through their labels.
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

#part 2, what is the label for duck?
import csv

with open("annotations/oidv7-class-descriptions.csv") as file:
    reader = csv.reader(file)

    for row in reader:
        if row[1] == "Duck":
            duck_id = row[0]
            print(duck_id)
            break

#part 3, find how many duck id and no duck id there are.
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

#part 4, take 1k examples of each duck and no_duck randomly. these will be 
#our data set for training. 
import random

random.seed(42)

train_duck_ids = random.sample(sorted(set(duck_ids)), 1000)
train_no_duck_ids = random.sample(sorted(set(no_duck_ids)), 1000)

#part 5, download these ids and place them into our dataset
def download_images(image_ids, split, label, limit=1000):
    folder = Path(f"dataset/{split}/{label}")
    folder.mkdir(parents=True, exist_ok=True)

    count = 0

    with requests.Session() as session:
        for image_id in image_ids:
            if count >= limit:
                break

            path = folder / f"{image_id}.jpg"

            if not path.exists():
                url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

                response = session.get(url, timeout=30)

                if response.status_code in (403, 404):
                    continue

                response.raise_for_status()
                path.write_bytes(response.content)

            count += 1

            if count % 100 == 0:
                print(f"{label}: {count}/{limit}")

    print(f"Finished {split}/{label}: {count} images")

duck_candidates = train_duck_ids + sorted(
    set(duck_ids) - set(train_duck_ids)
)

no_duck_candidates = train_no_duck_ids + sorted(
    set(no_duck_ids) - set(train_no_duck_ids)
)

download_images(duck_candidates, "train", "duck")
download_images(no_duck_candidates, "train", "no_duck")