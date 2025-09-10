#!/usr/bin/env python3
"""
Simple test script to verify the repository structure (no package imports).
"""

from pathlib import Path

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
    """Run structure tests only."""
    print("Testing Repository Structure")
    print("=" * 40)
    
    print("\nDirectory Structure:")
    print("-" * 20)
    dir_result = test_directory_structure()
    
    print("\nRequired Files:")
    print("-" * 15)
    file_result = test_files()
    
    print("\n" + "=" * 40)
    if dir_result and file_result:
        print("🎉 REPOSITORY STRUCTURE IS COMPLETE!")
        print("\nTo fix the numpy/sklearn import issue, try:")
        print("1. conda update numpy")
        print("2. conda update scikit-learn")
        print("3. Or: pip install --upgrade numpy scikit-learn")
        print("\nOnce packages are fixed, run: python main.py")
    else:
        print("❌ Repository structure has issues.")

if __name__ == "__main__":
    main()
