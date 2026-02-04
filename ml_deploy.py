#!/usr/bin/env python3
"""
ml-deploy: Dead-simple ML model deployment
Wrap PyTorch/TensorFlow models in a production-ready API
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class PredictionRequest(BaseModel):
    """Input for model prediction"""
    input: List[float]


class PredictionResponse(BaseModel):
    """Output from model prediction"""
    prediction: List[float]
    model_version: str = "v1"


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    framework: str


class ModelServer:
    """FastAPI server wrapper for ML models"""
    
    def __init__(self, model_path: Path, framework: str = "pytorch"):
        self.model_path = model_path
        self.framework = framework
        self.model = None
        self.app = FastAPI(
            title="ML Model API",
            description="Auto-generated API for ML model inference",
            version="1.0.0"
        )
        
        # Register routes
        self.app.add_api_route("/health", self.health, methods=["GET"], response_model=HealthResponse)
        self.app.add_api_route("/ready", self.ready, methods=["GET"])
        self.app.add_api_route("/predict", self.predict, methods=["POST"], response_model=PredictionResponse)
        
        # Load model on startup
        self.load_model()
    
    def load_model(self):
        """Load the ML model"""
        print(f"Loading model from {self.model_path}...")
        
        if self.framework == "pytorch":
            try:
                self.model = torch.load(self.model_path)
                self.model.eval()  # Set to evaluation mode
                print("✅ Model loaded successfully!")
            except Exception as e:
                print(f"❌ Failed to load model: {e}")
                sys.exit(1)
        else:
            raise NotImplementedError(f"Framework '{self.framework}' not yet supported")
    
    async def health(self) -> Dict[str, Any]:
        """Health check endpoint"""
        return {
            "status": "healthy" if self.model is not None else "unhealthy",
            "model_loaded": self.model is not None,
            "framework": self.framework
        }
    
    async def ready(self) -> Dict[str, bool]:
        """Readiness check endpoint"""
        return {"ready": self.model is not None}
    
    async def predict(self, request: PredictionRequest) -> Dict[str, Any]:
        """
        Main prediction endpoint
        Accepts input tensor and returns model predictions
        """
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        try:
            # Convert input to tensor
            input_tensor = torch.tensor([request.input], dtype=torch.float32)
            
            # Run inference
            with torch.no_grad():
                output = self.model(input_tensor)
            
            # Convert output to list
            prediction = output.squeeze().tolist()
            
            # Handle single-value outputs
            if not isinstance(prediction, list):
                prediction = [prediction]
            
            return {
                "prediction": prediction,
                "model_version": "v1"
            }
        
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    def serve(self, host: str = "0.0.0.0", port: int = 8000):
        """Start the FastAPI server"""
        print(f"\n🚀 Starting ML Model API server...")
        print(f"📍 Model: {self.model_path}")
        print(f"🌐 API Docs: http://localhost:{port}/docs")
        print(f"❤️  Health: http://localhost:{port}/health")
        print(f"🎯 Predict: POST http://localhost:{port}/predict\n")
        
        uvicorn.run(self.app, host=host, port=port, log_level="info")


def main():
    """CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Deploy ML models as production APIs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy PyTorch model
  ml-deploy serve model.pth --framework pytorch --port 8000
  
  # Test API
  curl -X POST http://localhost:8000/predict \\
    -H "Content-Type: application/json" \\
    -d '{"input": [1.0, 2.0, 3.0]}'
        """
    )
    
    parser.add_argument("command", choices=["serve"], help="Command to run")
    parser.add_argument("model_path", type=Path, help="Path to model file (.pth, .h5, .onnx)")
    parser.add_argument("--framework", default="pytorch", choices=["pytorch", "tensorflow", "onnx"],
                       help="ML framework (default: pytorch)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    
    args = parser.parse_args()
    
    # Validate model file exists
    if not args.model_path.exists():
        print(f"❌ Error: Model file not found: {args.model_path}")
        sys.exit(1)
    
    # Create and start server
    if args.command == "serve":
        server = ModelServer(args.model_path, args.framework)
        server.serve(args.host, args.port)


if __name__ == "__main__":
    main()
