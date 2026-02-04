#!/usr/bin/env python3
"""
Create a simple example model for testing ml-deploy
"""
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    """Simple 3-layer neural network for testing"""
    
    def __init__(self, input_size=3, hidden_size=16, output_size=2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.softmax(self.fc3(x))
        return x


if __name__ == "__main__":
    # Create and save example model
    model = SimpleModel()
    torch.save(model, "example_model.pth")
    print("✅ Created example_model.pth (simple 3-layer NN)")
    print("\n📦 Model architecture:")
    print(model)
    print("\n🚀 Deploy it:")
    print("  python ml_deploy.py serve example_model.pth --framework pytorch")
    print("\n🧪 Test it:")
    print('  curl -X POST http://localhost:8000/predict \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"input": [1.0, 2.0, 3.0]}\'')
