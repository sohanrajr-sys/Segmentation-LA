"""
Configuration module for Left Atrium Segmentation Pipeline.

This module provides utilities for loading and managing configuration files.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from dataclasses import dataclass, field


def _convert_numeric_strings(obj: Any) -> Any:
    """
    Recursively convert string representations of numbers to actual numbers.
    
    Handles scientific notation like '1e-4' which YAML sometimes parses as strings.
    """
    if isinstance(obj, dict):
        return {k: _convert_numeric_strings(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numeric_strings(item) for item in obj]
    elif isinstance(obj, str):
        # Try to convert to float (handles scientific notation)
        try:
            # Check if it looks like a number
            if 'e' in obj.lower() or obj.replace('.', '', 1).replace('-', '', 1).isdigit():
                return float(obj)
        except (ValueError, AttributeError):
            pass
        return obj
    else:
        return obj


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Dictionary containing the configuration.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Convert any string numbers to actual numbers
    config = _convert_numeric_strings(config)
    
    return config


def save_config(config: Dict[str, Any], save_path: Union[str, Path]) -> None:
    """
    Save configuration to a YAML file.
    
    Args:
        config: Configuration dictionary to save.
        save_path: Path where to save the configuration.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two configuration dictionaries.
    
    The override_config values take precedence over base_config values.
    
    Args:
        base_config: Base configuration dictionary.
        override_config: Override configuration dictionary.
        
    Returns:
        Merged configuration dictionary.
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def get_default_config() -> Dict[str, Any]:
    """
    Load the default configuration.
    
    Returns:
        Default configuration dictionary.
    """
    default_path = Path(__file__).parent / "default.yaml"
    return load_config(default_path)


class ConfigDict(dict):
    """
    A dictionary that allows attribute-style access to its items.
    
    This makes it easier to access nested configuration values.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = ConfigDict(value)
    
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{name}'")
    
    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value
    
    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{name}'")


def load_config_as_dict(config_path: Union[str, Path]) -> ConfigDict:
    """
    Load configuration and return as ConfigDict for attribute-style access.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        ConfigDict containing the configuration.
    """
    config = load_config(config_path)
    return ConfigDict(config)
