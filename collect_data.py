import requests
import csv
import random
from pathlib import Path

# Part 1: Download annotation CSV files

base_url = "https://storage.googleapis.com/openimages/v7/"

files = [
    "oidv7-class-descriptions.csv",
    "oidv7-val-annotations-human-imagelabels.csv",
    "oidv7-train-annotations-human-imagelabels.csv",
    "oidv7-test-annotations-human-imagelabels.csv"
]

Path("annotations").mkdir(exist_ok=True)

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


# Part 2: What is the label for duck?

duck_id = None

with open("annotations/oidv7-class-descriptions.csv") as file:
    reader = csv.reader(file)

    for row in reader:
        if row[1] == "Duck":
            duck_id = row[0]
            print(duck_id)
            break

if duck_id is None:
    raise ValueError("Duck class not found")


# Part 3: Find duck and no-duck image IDs

def get_image_ids(split, class_id):
    duck_ids = []
    no_duck_ids = []

    path = f"annotations/oidv7-{split}-annotations-human-imagelabels.csv"

    with open(path) as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["LabelName"] == class_id:
                if float(row["Confidence"]) == 1.0:
                    duck_ids.append(row["ImageID"])

                elif float(row["Confidence"]) == 0.0:
                    no_duck_ids.append(row["ImageID"])

    return sorted(set(duck_ids)), sorted(set(no_duck_ids))


# Part 4: Randomly select 1000 examples of each class for training

duck_ids, no_duck_ids = get_image_ids("train", duck_id)

random.seed(42)

train_duck_ids = random.sample(duck_ids, 1000)
train_no_duck_ids = random.sample(no_duck_ids, 1000)

duck_candidates = train_duck_ids + sorted(
    set(duck_ids) - set(train_duck_ids)
)

no_duck_candidates = train_no_duck_ids + sorted(
    set(no_duck_ids) - set(train_no_duck_ids)
)


# Part 5: Image download function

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


# Part 6: Download training images

download_images(duck_candidates, "train", "duck")
download_images(no_duck_candidates, "train", "no_duck")


# Part 7: Download validation images

val_ducks, val_no_ducks = get_image_ids("val", duck_id)

download_images(val_ducks, "validation", "duck", len(val_ducks))
download_images(val_no_ducks, "validation", "no_duck", len(val_no_ducks))


# Part 8: Download test images

test_ducks, test_no_ducks = get_image_ids("test", duck_id)

download_images(test_ducks, "test", "duck", len(test_ducks))
download_images(test_no_ducks, "test", "no_duck", len(test_no_ducks))