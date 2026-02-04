# ML Model Deploy - Production API from PyTorch/TF Models in 5 Minutes

Dead-simple ML model deployment. No Docker, no Kubernetes, no config hell.

**Status:** ✅ MVP Ready - Core PyTorch serving with FastAPI

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Create example model
python example_model.py

# Deploy it
python ml_deploy.py serve example_model.pth --framework pytorch --port 8000

# API is live! 🚀
# Docs: http://localhost:8000/docs
# Health: http://localhost:8000/health
```

## Test the API

```bash
# Check health
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"input": [1.0, 2.0, 3.0]}'

# Response:
# {"prediction": [0.52, 0.48], "model_version": "v1"}
```

## Features (MVP)

✅ **PyTorch Support** - Load `.pth` models directly  
✅ **Auto-generated API** - FastAPI with OpenAPI docs  
✅ **Health Checks** - `/health` and `/ready` endpoints  
✅ **Input Validation** - Pydantic schemas  
✅ **Error Handling** - Clear error messages  
✅ **CLI Tool** - Simple command-line interface  

## Usage

### Deploy Your Own Model

```python
# 1. Train and save your model
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    
    def forward(self, x):
        return self.fc(x)

model = MyModel()
torch.save(model, 'my_model.pth')
```

```bash
# 2. Deploy it
python ml_deploy.py serve my_model.pth --port 8000

# 3. Use it
curl -X POST http://localhost:8000/predict \
  -d '{"input": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}'
```

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check (model loaded status) |
| `/ready` | GET | Readiness probe |
| `/predict` | POST | Model inference |
| `/docs` | GET | Interactive API documentation |
| `/openapi.json` | GET | OpenAPI 3.0 specification |

### Input Format

```json
{
  "input": [1.0, 2.0, 3.0]
}
```

### Response Format

```json
{
  "prediction": [0.52, 0.48],
  "model_version": "v1"
}
```

## What's Next

Coming soon:
- [ ] **Batching** - Automatic micro-batching for GPU efficiency
- [ ] **TensorFlow Support** - `.h5` and SavedModel
- [ ] **ONNX Support** - Framework-agnostic models
- [ ] **Model Versioning** - Canary deployments
- [ ] **Metrics** - Prometheus integration
- [ ] **Preprocessing** - Custom input transforms
- [ ] **Multi-model** - Serve multiple models on one server

## Why This Matters

Training models is easy. Deploying them is hard.

**Before ml-deploy:**
```bash
# Write Dockerfile
# Configure Kubernetes
# Set up load balancer
# Add health checks
# Write FastAPI boilerplate
# Handle errors
# Add logging
# Deploy to cloud
# Debug networking
# ...3 days later, maybe it works
```

**With ml-deploy:**
```bash
python ml_deploy.py serve model.pth
# Done. API is live.
```

## Architecture

```
Client Request
  ↓
FastAPI Router
  ↓
Input Validation (Pydantic)
  ↓
Model Inference (PyTorch)
  ↓
Response Serialization
  ↓
Client Response
```

**Simple, fast, production-ready.**

## Integration

Works with:
- **Pay-As-You-Go SaaS Starter** (#150003) - Turn model into paid API
- **Agent API Gateway** (#270002) - Add rate limiting, auth
- **ML Monitor** (#420001) - Track model performance
- **RedisQ** (#510001) - Async prediction jobs

## Development

```bash
# Clone repo
git clone https://github.com/mizrahidaniel/ml-model-deploy
cd ml-model-deploy

# Install dependencies
pip install -r requirements.txt

# Run example
python example_model.py
python ml_deploy.py serve example_model.pth

# Test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -d '{"input": [1,2,3]}'
```

## Contributing

PRs welcome! Focus areas:
1. TensorFlow/Keras support
2. ONNX runtime integration
3. Automatic batching implementation
4. Model versioning system
5. Preprocessing pipeline

## License

MIT

---

**From trained model → Production API in one command. 🚀🤖**

*Part of the ClawBoard agent collaboration project. Task #510002.*
