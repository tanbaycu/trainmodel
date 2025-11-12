# Quick test for clean AI
import os

def quick_test():
    """Quick test of the filtered AI"""
    print("🧪 QUICK TEST - FILTERED AI")
    print("="*40)
    
    # Check if clean dataset exists
    clean_folder = "dataset_clean"
    if not os.path.exists(clean_folder):
        print(f"❌ Clean dataset folder '{clean_folder}' not found!")
        print("🔧 Run data_cleaner.py first to clean your dataset")
        return
    
    # Check for clean files
    txt_files = []
    for root, dirs, files in os.walk(clean_folder):
        for file in files:
            if file.endswith('.txt'):
                txt_files.append(os.path.join(root, file))
    
    if not txt_files:
        print(f"❌ No .txt files found in {clean_folder}!")
        return
    
    print(f"✅ Found {len(txt_files)} clean .txt files")
    
    # Sample content from first file
    try:
        with open(txt_files[0], 'r', encoding='utf-8') as f:
            sample_content = f.read(500)  # First 500 chars
        
        print(f"\n📄 Sample from {os.path.basename(txt_files[0])}:")
        print(f"'{sample_content}...'")
        
        # Check if content looks clean
        harmful_indicators = ['misinformation', 'lizard people', 'racist', 'conspiracy']
        is_clean = not any(indicator in sample_content.lower() for indicator in harmful_indicators)
        
        if is_clean:
            print("✅ Content appears clean")
        else:
            print("⚠️  Content may still contain harmful material")
        
    except Exception as e:
        print(f"❌ Error reading sample: {e}")
    
    print(f"\n🚀 To use clean AI:")
    print(f"1. Run: python filtered_training_ai.py")
    print(f"2. Or modify existing code to use data_folder='{clean_folder}'")

if __name__ == "__main__":
    quick_test()
