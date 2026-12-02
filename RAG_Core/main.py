#!/usr/bin/env python3
"""
MB Bank Internal RAG Chatbot System
Main entry point for the FastAPI RAG service.
"""

import logging
import os
import sys
import uvicorn

# Add RAG_Core root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.main import app
from config.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("rag_chatbot.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger(__name__)


def main():
    """Start the FastAPI RAG server."""
    try:
        logger.info("Starting MB Bank Internal RAG Chatbot API...")
        logger.info("Available endpoints:")
        logger.info("  - POST /chat                  : Main chatbot endpoint (SSE / JSON)")
        logger.info("  - POST /hybrid-index/refresh  : Refresh BM25 hybrid index cache")
        logger.info("  - GET  /health                : Health check")
        logger.info("  - GET  /workflow              : List workflow nodes & features")
        logger.info("  - GET  /                      : Service metadata")

        uvicorn.run(
            app,
            host="0.0.0.0",
            port=settings.RAG_API_PORT,
            log_level="info",
            reload=False,
        )
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
