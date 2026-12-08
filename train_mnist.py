import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),              
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.net(x)

def train():
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

    model = DigitNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()          
            outputs = model(images)         
            loss = criterion(outputs, labels)
            loss.backward()                 
            optimizer.step()                
            total_loss += loss.item()

        print(f"Epoch {epoch}/5 | Avg Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()

    print(f"\nTest Accuracy: {correct / len(test_data):.2%}")

    torch.save(model.state_dict(), "mnist_model.pt")
    print("Saved trained model to mnist_model.pt!")

if __name__ == "__main__":
    train()