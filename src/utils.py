"""
Utility functions for Clinical Insights Assistant.
"""
import logging
from pathlib import Path
from typing import Any, Dict
import json


def setup_logging(log_file: str = './logs/app.log', level: str = 'INFO') -> logging.Logger:
    """
    Set up application logging.
    
    Args:
        log_file: Path to log file
        level: Logging level
    
    Returns:
        Configured logger
    """
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_results(results: Dict[str, Any], output_path: str) -> None:
    """
    Save analysis results to JSON file.
    
    Args:
        results: Results dictionary
        output_path: Path to save results
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert non-serializable objects
    def json_serializer(obj):
        if hasattr(obj, 'isoformat'):
            return obj.isoformat()
        raise TypeError(f"Type {type(obj)} not serializable")
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=json_serializer)


def load_results(input_path: str) -> Dict[str, Any]:
    """
    Load analysis results from JSON file.
    
    Args:
        input_path: Path to load results from
    
    Returns:
        Results dictionary
    """
    with open(input_path, 'r') as f:
        return json.load(f)


def format_number(value: float, decimals: int = 2) -> str:
    """Format number for display."""
    return f"{value:.{decimals}f}"


def get_risk_level(value: float, thresholds: Dict[str, float]) -> str:
    """
    Determine risk level based on thresholds.
    
    Args:
        value: Value to assess
        thresholds: Dict with 'low', 'medium', 'high' thresholds
    
    Returns:
        Risk level string
    """
    if value <= thresholds.get('low', 0.33):
        return 'Low'
    elif value <= thresholds.get('medium', 0.66):
        return 'Medium'
    else:
        return 'High'
