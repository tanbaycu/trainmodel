# Enhanced dataset analyzer with detailed token counting
import os
import re
from collections import Counter
import json
import time

class EnhancedDatasetAnalyzer:
    def __init__(self, dataset_folder="dataset"):
        self.dataset_folder = dataset_folder
        self.tokenizer_patterns = {
            'words': r'\b[a-zA-Z]+\b',
            'all_tokens': r'\S+',  # Any non-whitespace sequence
            'sentences': r'[.!?]+',
            'alphanumeric': r'\b\w+\b'
        }
    
    def count_tokens_multiple_methods(self, text):
        """Count tokens using multiple methods"""
        token_counts = {}
        
        # Method 1: Word tokens (alphabetic only)
        word_tokens = re.findall(self.tokenizer_patterns['words'], text)
        token_counts['word_tokens'] = len(word_tokens)
        
        # Method 2: All tokens (any non-whitespace)
        all_tokens = re.findall(self.tokenizer_patterns['all_tokens'], text)
        token_counts['all_tokens'] = len(all_tokens)
        
        # Method 3: Alphanumeric tokens
        alphanumeric_tokens = re.findall(self.tokenizer_patterns['alphanumeric'], text)
        token_counts['alphanumeric_tokens'] = len(alphanumeric_tokens)
        
        # Method 4: Simple split by whitespace
        simple_tokens = text.split()
        token_counts['whitespace_tokens'] = len(simple_tokens)
        
        # Method 5: Character count
        token_counts['characters'] = len(text)
        token_counts['characters_no_spaces'] = len(text.replace(' ', ''))
        
        # Method 6: Sentence count
        sentences = re.split(self.tokenizer_patterns['sentences'], text)
        sentences = [s.strip() for s in sentences if s.strip()]
        token_counts['sentences'] = len(sentences)
        
        # Method 7: Line count
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        token_counts['lines'] = len(lines)
        
        return token_counts, word_tokens
    
    def analyze_single_file(self, file_path):
        """Analyze a single file in detail"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Get file size
            file_size = os.path.getsize(file_path)
            
            # Count tokens using multiple methods
            token_counts, word_tokens = self.count_tokens_multiple_methods(content)
            
            # Additional analysis
            unique_words = len(set(word_tokens))
            word_freq = Counter(word_tokens)
            
            file_stats = {
                'filename': os.path.basename(file_path),
                'filepath': file_path,
                'file_size_bytes': file_size,
                'file_size_mb': file_size / (1024 * 1024),
                **token_counts,
                'unique_words': unique_words,
                'vocabulary_richness': unique_words / token_counts['word_tokens'] if token_counts['word_tokens'] > 0 else 0,
                'avg_word_length': sum(len(word) for word in word_tokens) / len(word_tokens) if word_tokens else 0,
                'top_10_words': word_freq.most_common(10),
                'avg_tokens_per_line': token_counts['word_tokens'] / token_counts['lines'] if token_counts['lines'] > 0 else 0,
                'avg_chars_per_line': token_counts['characters'] / token_counts['lines'] if token_counts['lines'] > 0 else 0
            }
            
            return file_stats, word_tokens
            
        except Exception as e:
            print(f"❌ Error analyzing {file_path}: {e}")
            return None, []
    
    def analyze_dataset_detailed(self):
        """Comprehensive dataset analysis with token counting"""
        print("📊 ENHANCED DATASET ANALYSIS WITH TOKEN COUNTING")
        print("="*60)
        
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
        
        print(f"🔍 Found {len(txt_files)} .txt files")
        print(f"📈 Analyzing token counts for each file...\n")
        
        # Analyze each file
        all_file_stats = []
        all_words = []
        total_stats = {
            'word_tokens': 0,
            'all_tokens': 0,
            'alphanumeric_tokens': 0,
            'whitespace_tokens': 0,
            'characters': 0,
            'characters_no_spaces': 0,
            'sentences': 0,
            'lines': 0,
            'file_size_bytes': 0
        }
        
        start_time = time.time()
        
        for i, file_path in enumerate(txt_files, 1):
            print(f"📄 [{i}/{len(txt_files)}] Analyzing: {os.path.basename(file_path)}")
            
            file_stats, words = self.analyze_single_file(file_path)
            
            if file_stats:
                all_file_stats.append(file_stats)
                all_words.extend(words)
                
                # Add to totals
                for key in total_stats:
                    if key in file_stats:
                        total_stats[key] += file_stats[key]
                
                # Print file summary
                print(f"   📊 Tokens: {file_stats['word_tokens']:,} words | "
                      f"{file_stats['all_tokens']:,} all | "
                      f"{file_stats['lines']:,} lines | "
                      f"{file_stats['file_size_mb']:.2f} MB")
        
        processing_time = time.time() - start_time
        print(f"\n⏱️  Processing completed in {processing_time:.2f} seconds")
        
        # Overall statistics
        print(f"\n📈 OVERALL DATASET STATISTICS:")
        print("="*50)
        print(f"📁 Total files: {len(all_file_stats)}")
        print(f"💾 Total size: {total_stats['file_size_bytes'] / (1024*1024*1024):.2f} GB")
        print(f"📝 Total lines: {total_stats['lines']:,}")
        print(f"🔤 Total characters: {total_stats['characters']:,}")
        print(f"📊 TOKEN COUNTS:")
        print(f"   • Word tokens (alphabetic): {total_stats['word_tokens']:,}")
        print(f"   • All tokens (non-whitespace): {total_stats['all_tokens']:,}")
        print(f"   • Alphanumeric tokens: {total_stats['alphanumeric_tokens']:,}")
        print(f"   • Whitespace-split tokens: {total_stats['whitespace_tokens']:,}")
        print(f"   • Sentences: {total_stats['sentences']:,}")
        
        # Vocabulary analysis
        if all_words:
            unique_words = len(set(all_words))
            word_freq = Counter(all_words)
            
            print(f"\n📚 VOCABULARY ANALYSIS:")
            print(f"   • Unique words: {unique_words:,}")
            print(f"   • Total word occurrences: {len(all_words):,}")
            print(f"   • Vocabulary richness: {unique_words/len(all_words):.4f}")
            print(f"   • Average word length: {sum(len(word) for word in all_words)/len(all_words):.2f} chars")
        
        # File size distribution
        if all_file_stats:
            file_sizes = [f['word_tokens'] for f in all_file_stats]
            file_sizes.sort()
            
            print(f"\n📊 FILE SIZE DISTRIBUTION (by word tokens):")
            print(f"   • Smallest file: {min(file_sizes):,} tokens")
            print(f"   • Largest file: {max(file_sizes):,} tokens")
            print(f"   • Average file size: {sum(file_sizes)/len(file_sizes):,.0f} tokens")
            print(f"   • Median file size: {file_sizes[len(file_sizes)//2]:,} tokens")
            
            # Percentiles
            p25 = file_sizes[len(file_sizes)//4]
            p75 = file_sizes[3*len(file_sizes)//4]
            print(f"   • 25th percentile: {p25:,} tokens")
            print(f"   • 75th percentile: {p75:,} tokens")
        
        # Top words across all files
        if all_words:
            print(f"\n🔤 TOP 20 MOST FREQUENT WORDS:")
            for i, (word, count) in enumerate(word_freq.most_common(20), 1):
                percentage = (count / len(all_words)) * 100
                print(f"   {i:2d}. '{word}': {count:,} times ({percentage:.2f}%)")
        
        # AI Training suitability
        print(f"\n🤖 AI TRAINING SUITABILITY ASSESSMENT:")
        avg_tokens_per_file = total_stats['word_tokens'] / len(all_file_stats) if all_file_stats else 0
        
        if total_stats['word_tokens'] > 10_000_000:  # 10M+ tokens
            suitability = "🟢 EXCELLENT"
        elif total_stats['word_tokens'] > 1_000_000:  # 1M+ tokens
            suitability = "🟢 VERY GOOD"
        elif total_stats['word_tokens'] > 100_000:  # 100K+ tokens
            suitability = "🟡 GOOD"
        elif total_stats['word_tokens'] > 10_000:  # 10K+ tokens
            suitability = "🟡 MODERATE"
        else:
            suitability = "🔴 LIMITED"
        
        print(f"   • Overall rating: {suitability}")
        print(f"   • Total tokens: {total_stats['word_tokens']:,}")
        print(f"   • Estimated training chunks (500 tokens each): {total_stats['word_tokens']//500:,}")
        print(f"   • Estimated Q&A pairs: {total_stats['lines']//2:,}")
        
        # Save detailed results
        self.save_detailed_results(all_file_stats, total_stats, word_freq)
        
        return all_file_stats, total_stats
    
    def save_detailed_results(self, file_stats, total_stats, word_freq):
        """Save detailed analysis results to files"""
        print(f"\n💾 SAVING ANALYSIS RESULTS:")
        
        # 1. Detailed file-by-file report
        detailed_report = {
            'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'dataset_folder': self.dataset_folder,
            'total_files': len(file_stats),
            'overall_stats': total_stats,
            'file_details': file_stats
        }
        
        with open('detailed_token_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(detailed_report, f, indent=2, ensure_ascii=False)
        print("   ✅ Detailed analysis saved to 'detailed_token_analysis.json'")
        
        # 2. Summary CSV for easy viewing
        try:
            import csv
            with open('file_token_summary.csv', 'w', newline='', encoding='utf-8') as f:
                if file_stats:
                    writer = csv.DictWriter(f, fieldnames=file_stats[0].keys())
                    writer.writeheader()
                    writer.writerows(file_stats)
            print("   ✅ File summary saved to 'file_token_summary.csv'")
        except ImportError:
            print("   ⚠️  CSV module not available, skipping CSV export")
        
        # 3. Word frequency report
        word_freq_data = {
            'total_unique_words': len(word_freq),
            'total_word_occurrences': sum(word_freq.values()),
            'top_1000_words': word_freq.most_common(1000)
        }
        
        with open('word_frequency_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(word_freq_data, f, indent=2, ensure_ascii=False)
        print("   ✅ Word frequency saved to 'word_frequency_analysis.json'")
        
        # 4. Quick summary text file
        with open('dataset_summary.txt', 'w', encoding='utf-8') as f:
            f.write("DATASET TOKEN ANALYSIS SUMMARY\n")
            f.write("="*40 + "\n\n")
            f.write(f"Dataset folder: {self.dataset_folder}\n")
            f.write(f"Total files: {len(file_stats)}\n")
            f.write(f"Total word tokens: {total_stats['word_tokens']:,}\n")
            f.write(f"Total characters: {total_stats['characters']:,}\n")
            f.write(f"Total lines: {total_stats['lines']:,}\n")
            f.write(f"Total size: {total_stats['file_size_bytes']/(1024*1024):.2f} MB\n")
            f.write(f"Average tokens per file: {total_stats['word_tokens']/len(file_stats):,.0f}\n")
            f.write(f"Unique vocabulary: {len(word_freq):,} words\n")
        print("   ✅ Quick summary saved to 'dataset_summary.txt'")
    
    def compare_tokenization_methods(self, sample_text=None):
        """Compare different tokenization methods on sample text"""
        if sample_text is None:
            # Use sample from first file
            txt_files = []
            for root, dirs, files in os.walk(self.dataset_folder):
                for file in files:
                    if file.endswith('.txt'):
                        txt_files.append(os.path.join(root, file))
            
            if not txt_files:
                print("No files to sample from")
                return
            
            try:
                with open(txt_files[0], 'r', encoding='utf-8') as f:
                    sample_text = f.read(1000)  # First 1000 characters
            except:
                print("Could not read sample text")
                return
        
        print(f"\n🔬 TOKENIZATION METHOD COMPARISON:")
        print("="*50)
        print(f"Sample text (first 200 chars): {sample_text[:200]}...")
        print()
        
        token_counts, _ = self.count_tokens_multiple_methods(sample_text)
        
        for method, count in token_counts.items():
            print(f"   • {method.replace('_', ' ').title()}: {count:,}")
        
        return token_counts

def main():
    """Run enhanced dataset analysis"""
    analyzer = EnhancedDatasetAnalyzer()
    
    # Run comprehensive analysis
    file_stats, total_stats = analyzer.analyze_dataset_detailed()
    
    # Compare tokenization methods
    analyzer.compare_tokenization_methods()
    
    print(f"\n🎉 Analysis complete! Check the generated files for detailed results.")

if __name__ == "__main__":
    main()
