import os
import sys
from loguru import logger

def configure_logging(service_name: str):
    """
    Configures Loguru to write to stdout and a rolling file.
    Logs will be saved to /app/logs/{service_name}.log.
    """
    os.makedirs("/app/logs", exist_ok=True)
    log_file = f"/app/logs/{service_name}.log"
    
    # Remove any default handlers first to prevent duplication
    logger.remove()
    
    # Add stdout handler
    logger.add(sys.stdout, level="INFO")
    
    # Add file handler
    logger.add(log_file, rotation="10 MB", retention="5 days", level="DEBUG")
    
    logger.info(f"Initialized logging for {service_name}")
