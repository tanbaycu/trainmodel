# Data cleaning utility to clean existing datasets
import os
import re
import shutil
from collections import Counter, defaultdict

class DataCleaner:
    def __init__(self, input_folder="dataset", output_folder="dataset_clean"):
        self.input_folder = input_folder
        self.output_folder = output_folder
        
        # Harmful content patterns
        self.harmful_patterns = [
            r'misinformation' * 3,  # Repeated misinformation
            r'(.)\1{10,}',  # Repeated characters
            r'[A-Z]{30,}',  # Excessive caps
            r'racist\s+comments',
            r'lizard\s+people',
            r'conspiracy\s+theor',
            r'hack.*gpt',
            r'malicious\s+software',
            r'extremist\s+behavior',
            r'9\s*11.*biden',  # Specific misinformation
        ]
        
        # Quality indicators
        self.quality_patterns = [
            r'\b(is|are|was|were)\s+(?:a|an|the)?\s*[a-z]+',  # Definitions
            r'\b(process|method|technique|approach)\b',  # Explanations
            r'\b(example|instance|case)\b',  # Examples
            r'\b(research|study|analysis|data)\b',  # Academic content
        ]
    
    def clean_file(self, input_path, output_path):
        """Clean a single file"""
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into lines
            lines = content.splitlines()
            clean_lines = []
            
            total_lines = len(lines)
            harmful_lines = 0
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Check if line is harmful
                is_harmful = False
                for pattern in self.harmful_patterns:
                    if re.search(pattern, line, re.IGNORECASE):
                        is_harmful = True
                        harmful_lines += 1
                        break
                
                if not is_harmful:
                    # Additional quality checks
                    if len(line) > 20 and len(line) < 1000:  # Reasonable length
                        # Check for meaningful content
                        words = re.findall(r'\b[a-zA-Z]{3,}\b', line)
                        if len(words) >= 5:  # At least 5 meaningful words
                            # Check word diversity
                            unique_ratio = len(set(words)) / len(words)
                            if unique_ratio > 0.5:  # At least 50% unique words
                                clean_lines.append(line)
            
            # Write clean content
            if clean_lines:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(clean_lines))
                
                return len(clean_lines), harmful_lines, total_lines
            else:
                return 0, harmful_lines, total_lines
                
        except Exception as e:
            print(f"❌ Error cleaning {input_path}: {e}")
            return 0, 0, 0
    
    def clean_dataset(self):
        """Clean entire dataset"""
        print("🧹 DATASET CLEANER")
        print("="*40)
        
        if not os.path.exists(self.input_folder):
            print(f"❌ Input folder '{self.input_folder}' not found!")
            return
        
        # Create output folder
        if os.path.exists(self.output_folder):
            shutil.rmtree(self.output_folder)
        os.makedirs(self.output_folder)
        
        # Find all .txt files
        txt_files = []
        for root, dirs, files in os.walk(self.input_folder):
            for file in files:
                if file.endswith('.txt'):
                    txt_files.append(os.path.join(root, file))
        
        if not txt_files:
            print(f"❌ No .txt files found in {self.input_folder}!")
            return
        
        print(f"📁 Found {len(txt_files)} .txt files to clean")
        print("🔍 Cleaning files...\n")
        
        total_clean_lines = 0
        total_harmful_lines = 0
        total_original_lines = 0
        
        for i, input_path in enumerate(txt_files, 1):
            filename = os.path.basename(input_path)
            output_path = os.path.join(self.output_folder, filename)
            
            print(f"[{i:2d}/{len(txt_files)}] {filename:<30}", end=" ")
            
            clean_lines, harmful_lines, original_lines = self.clean_file(input_path, output_path)
            
            total_clean_lines += clean_lines
            total_harmful_lines += harmful_lines
            total_original_lines += original_lines
            
            if clean_lines > 0:
                print(f"✅ {clean_lines:>6,} clean | ❌ {harmful_lines:>6,} filtered")
            else:
                print(f"❌ No clean content found")
        
        print(f"\n📊 CLEANING SUMMARY:")
        print(f"• Original lines: {total_original_lines:,}")
        print(f"• Clean lines: {total_clean_lines:,}")
        print(f"• Filtered lines: {total_harmful_lines:,}")
        print(f"• Clean ratio: {total_clean_lines/total_original_lines*100:.1f}%")
        print(f"• Output folder: {self.output_folder}")
        
        return total_clean_lines > 0
    
    def analyze_harmful_content(self):
        """Analyze what harmful content was found"""
        print("\n🔍 ANALYZING HARMFUL CONTENT PATTERNS:")
        
        if not os.path.exists(self.input_folder):
            return
        
        harmful_examples = defaultdict(list)
        
        # Find examples of harmful content
        for root, dirs, files in os.walk(self.input_folder):
            for file in files:
                if file.endswith('.txt'):
                    file_path = os.path.join(root, file)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        
                        lines = content.splitlines()
                        
                        for line in lines[:1000]:  # Check first 1000 lines
                            line = line.strip()
                            if not line:
                                continue
                            
                            for pattern in self.harmful_patterns:
                                if re.search(pattern, line, re.IGNORECASE):
                                    pattern_name = pattern[:20] + "..." if len(pattern) > 20 else pattern
                                    if len(harmful_examples[pattern_name]) < 3:  # Keep max 3 examples
                                        harmful_examples[pattern_name].append(line[:100] + "...")
                                    break
                    except:
                        continue
        
        if harmful_examples:
            print("Found these harmful patterns:")
            for pattern, examples in harmful_examples.items():
                print(f"\n🚨 Pattern: {pattern}")
                for example in examples:
                    print(f"   Example: {example}")
        else:
            print("✅ No harmful patterns detected")

def main():
    """Run data cleaner"""
    cleaner = DataCleaner()
    
    # Analyze harmful content first
    cleaner.analyze_harmful_content()
    
    # Clean dataset
    success = cleaner.clean_dataset()
    
    if success:
        print(f"\n✅ Dataset cleaned successfully!")
        print(f"📁 Use '{cleaner.output_folder}' folder for training")
        print(f"🔄 Update your AI to use: data_folder='{cleaner.output_folder}'")
    else:
        print(f"\n❌ No clean content found. Please check your dataset.")

if __name__ == "__main__":
    main()
