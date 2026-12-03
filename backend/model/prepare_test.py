
import os
import random
import shutil
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--train_dir", default="PlantVillage/train")
parser.add_argument("--test_dir", default="PlantVillage/test")
parser.add_argument("--test_ratio", type=float, default=0.15)
args = parser.parse_args()

random.seed(42)

if os.path.exists(args.test_dir):
    raise FileExistsError(
        "Test folder already exists. Stopping to avoid duplicate splitting."
    )

if not os.path.isdir(args.train_dir):
    raise FileNotFoundError(args.train_dir)

os.makedirs(args.test_dir)

extensions = (".jpg", ".jpeg", ".png", ".bmp")

for class_name in sorted(os.listdir(args.train_dir)):
    class_path = os.path.join(args.train_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(extensions)
        and os.path.isfile(os.path.join(class_path, f))
    ]

    random.shuffle(images)

    test_count = int(len(images) * args.test_ratio)

    if len(images) >= 2:
        test_count = max(1, min(test_count, len(images) - 1))

    test_class_path = os.path.join(args.test_dir, class_name)
    os.makedirs(test_class_path)

    for image_name in images[:test_count]:
        source = os.path.join(class_path, image_name)
        destination = os.path.join(test_class_path, image_name)
        shutil.move(source, destination)

    print(
        f"{class_name}: {len(images) - test_count} train, "
        f"{test_count} test"
    )

print("\nTest dataset created successfully!")
