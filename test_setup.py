#!/usr/bin/env python3
"""
Test script to verify the setup and basic functionality.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    try:
        import numpy
        import pandas
        import sklearn
        import matplotlib
        import yaml
        print("✓ All required packages are available")
        return True
    except ImportError as e:
        print(f"✗ Missing package: {e}")
        return False

def test_utils():
    """Test that utility modules can be imported."""
    try:
        sys.path.append('utils')
        from model_trainer import ModelTrainer
        from visualization import Visualizer
        from config_loader import load_config
        print("✓ All utility modules can be imported")
        return True
    except ImportError as e:
        print(f"✗ Error importing utilities: {e}")
        return False

def test_config():
    """Test configuration loading."""
    try:
        sys.path.append('utils')
        from config_loader import load_config
        config = load_config()
        assert 'data' in config
        assert 'models' in config
        print("✓ Configuration loads successfully")
        return True
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False

def test_directory_structure():
    """Test that all required directories exist."""
    required_dirs = [
        'utils',
        'config', 
        'results',
        'results/plots',
        'results/models'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ Directory exists: {dir_path}")
        else:
            print(f"✗ Directory missing: {dir_path}")
            all_exist = False
    
    return all_exist

def test_files():
    """Test that all required files exist."""
    required_files = [
        'main.py',
        'requirements.txt',
        'README.md',
        'config/config.yaml',
        'utils/__init__.py',
        'utils/model_trainer.py',
        'utils/visualization.py',
        'utils/config_loader.py'
    ]
    
    all_exist = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✓ File exists: {file_path}")
        else:
            print(f"✗ File missing: {file_path}")
            all_exist = False
    
    return all_exist

def main():
    """Run all tests."""
    print("Testing Breast Cancer Classification Setup")
    print("=" * 50)
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Required Files", test_files),
        ("Package Imports", test_imports),
        ("Utility Modules", test_utils),
        ("Configuration", test_config)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * len(test_name))
        result = test_func()
        results.append(result)
    
    print("\n" + "=" * 50)
    if all(results):
        print("🎉 ALL TESTS PASSED! Setup is complete.")
        print("\nYou can now run the analysis with:")
        print("   python main.py")
    else:
        print("❌ Some tests failed. Please check the setup.")
        failed_tests = [tests[i][0] for i, result in enumerate(results) if not result]
        print(f"Failed tests: {', '.join(failed_tests)}")

if __name__ == "__main__":
    main()
