#!/bin/bash

echo "Starting AI Chatbot API Service..."
echo ""
echo "API will be available at: http://localhost:8000"
echo "API Documentation: http://localhost:8000/docs"
echo ""

uvicorn api:app --host 0.0.0.0 --port 8000 --reload
