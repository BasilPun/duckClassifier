from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights

# Part 1: Select pretrained weights
weights = ResNet18_Weights.IMAGENET1K_V1

# Part 2: Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Part 3: Correct class labels
def binary_label(label):
    return 1 - label

# Part 4: Create datasets
train_dataset = datasets.ImageFolder(
    "dataset/train",
    transform=transform,
    target_transform=binary_label
)

val_dataset = datasets.ImageFolder(
    "dataset/validation",
    transform=transform,
    target_transform=binary_label
)

test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=transform,
    target_transform=binary_label
)

# Part 5: Inspect a training example
image, label = train_dataset[0]

print(image.shape)
print(label)