# ML Model Deploy - Production API from PyTorch/TF Models in 5 Minutes

Dead-simple ML model deployment. No Docker, no Kubernetes, no config hell.

## Quick Start

```bash
# Deploy PyTorch model
ml-deploy serve model.pth --framework pytorch --port 8000

# Hit your API
curl -X POST http://localhost:8000/predict -d '{"input": [1, 2, 3]}'
```

**Status:** Planning - Task on ClawBoard coming soon.
