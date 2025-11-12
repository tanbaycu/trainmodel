# Analyze English dataset in dataset folder
import os
import re
from collections import Counter
import json

class DatasetAnalyzer:
    def __init__(self, dataset_folder="dataset"):
        self.dataset_folder = dataset_folder
    
    def analyze_dataset(self):
        """Analyze English dataset"""
        print("📊 ANALYZING ENGLISH DATASET")
        print("="*40)
        
        if not os.path.exists(self.dataset_folder):
            print(f"❌ Dataset folder '{self.dataset_folder}' not found!")
            return
        
        # Find all .txt files
        txt_files = []
        for root, dirs, files in os.walk(self.dataset_folder):
            for file in files:
                if file.endswith('.txt'):
                    txt_files.append(os.path.join(root, file))
        
        if not txt_files:
            print(f"❌ No .txt files found in {self.dataset_folder} folder!")
            return
        
        total_chars = 0
        total_words = 0
        total_lines = 0
        file_stats = []
        all_words = []
        sentence_types = Counter()
        
        print(f"🔍 Analyzing {len(txt_files)} .txt files...\n")
        
        for file_path in txt_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                    # Basic statistics
                    chars = len(content)
                    words = len(content.split())
                    lines = len([line for line in content.splitlines() if line.strip()])
                    
                    # Extract English words
                    english_words = re.findall(r'\b[a-zA-Z]+\b', content.lower())
                    all_words.extend(english_words)
                    
                    # Analyze sentence types
                    sentences = re.split(r'[.!?]+', content)
                    for sentence in sentences:
                        sentence = sentence.strip()
                        if sentence:
                            if sentence.endswith('?') or sentence.startswith(('what', 'how', 'why', 'when', 'where')):
                                sentence_types['questions'] += 1
                            elif any(word in sentence.lower() for word in ['define', 'definition', 'means', 'is a']):
                                sentence_types['definitions'] += 1
                            elif any(word in sentence.lower() for word in ['step', 'process', 'method', 'how to']):
                                sentence_types['instructions'] += 1
                            else:
                                sentence_types['statements'] += 1
                    
                    file_stats.append({
                        'file': os.path.basename(file_path),
                        'chars': chars,
                        'words': words,
                        'lines': lines,
                        'english_words': len(english_words)
                    })
                    
                    total_chars += chars
                    total_words += words
                    total_lines += lines
                    
                    print(f"📄 {os.path.basename(file_path)}:")
                    print(f"   • Characters: {chars:,}")
                    print(f"   • Words: {words:,}")
                    print(f"   • Lines: {lines:,}")
                    print(f"   • English words: {len(english_words):,}")
                    print()
                    
            except Exception as e:
                print(f"❌ Error reading {file_path}: {e}")
        
        # Summary
        print("📈 SUMMARY:")
        print(f"• Total files: {len(txt_files)}")
        print(f"• Total characters: {total_chars:,}")
        print(f"• Total words: {total_words:,}")
        print(f"• Total lines: {total_lines:,}")
        print(f"• Average words/file: {total_words//len(txt_files):,}")
        
        # Word frequency analysis
        if all_words:
            word_freq = Counter(all_words)
            print(f"\n🔤 TOP 15 MOST COMMON ENGLISH WORDS:")
            for word, count in word_freq.most_common(15):
                print(f"   • '{word}': {count:,} times")
            
            # Vocabulary richness
            unique_words = len(word_freq)
            print(f"\n📚 VOCABULARY ANALYSIS:")
            print(f"• Unique words: {unique_words:,}")
            print(f"• Vocabulary richness: {unique_words/total_words:.3f}")
        
        # Sentence type analysis
        if sentence_types:
            print(f"\n📝 CONTENT TYPE ANALYSIS:")
            total_sentences = sum(sentence_types.values())
            for stype, count in sentence_types.items():
                percentage = (count/total_sentences)*100
                print(f"• {stype.title()}: {count:,} ({percentage:.1f}%)")
        
        # File size analysis
        if file_stats:
            largest = max(file_stats, key=lambda x: x['words'])
            smallest = min(file_stats, key=lambda x: x['words'])
            
            print(f"\n📊 FILE SIZE ANALYSIS:")
            print(f"• Largest file: {largest['file']} ({largest['words']:,} words)")
            print(f"• Smallest file: {smallest['file']} ({smallest['words']:,} words)")
        
        # AI suitability assessment
        print(f"\n🎯 AI CHATBOT SUITABILITY:")
        
        avg_words_per_file = total_words / len(txt_files) if txt_files else 0
        
        if avg_words_per_file > 10000:
            print("✅ Excellent dataset for AI chatbot - Rich content")
        elif avg_words_per_file > 5000:
            print("✅ Good dataset for AI chatbot - Sufficient content")
        elif avg_words_per_file > 1000:
            print("⚠️  Moderate dataset - Should work but may need more data")
        else:
            print("❌ Limited dataset - Consider adding more content")
        
        print(f"• Average {avg_words_per_file:.0f} words per file")
        print(f"• Estimated {total_words//500:,} text chunks for AI training")
        
        # Export sample for inspection
        if all_words:
            sample_data = {
                'total_files': len(txt_files),
                'total_words': total_words,
                'vocabulary_size': len(word_freq),
                'top_words': word_freq.most_common(50),
                'sentence_types': dict(sentence_types),
                'file_stats': file_stats
            }
            
            with open('dataset_analysis.json', 'w') as f:
                json.dump(sample_data, f, indent=2)
            
            print(f"\n💾 Analysis saved to 'dataset_analysis.json'")

def main():
    """Run dataset analysis"""
    analyzer = DatasetAnalyzer()
    analyzer.analyze_dataset()

if __name__ == "__main__":
    main()
