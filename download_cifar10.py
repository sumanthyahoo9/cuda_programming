"""
Download the CIFAR10 dataset
"""
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

print("Downloading CIFAR-10 train set...")
trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)

print("Downloading CIFAR-10 test set...")
testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)

print(f"Train samples: {len(trainset)}")
print(f"Test samples:  {len(testset)}")
print(f"Image shape:   {trainset[0][0].shape}")
print("Done — cached to ./data")