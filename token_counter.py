# Specialized token counter for different tokenization methods
import os
import re
import json
from collections import Counter
import time

class TokenCounter:
    def __init__(self, dataset_folder="dataset"):
        self.dataset_folder = dataset_folder
        
    def count_tokens_advanced(self, text):
        """Advanced token counting with multiple methods"""
        results = {}
        
        # Method 1: GPT-style tokens (approximate)
        # This approximates GPT tokenization: ~4 chars per token on average
        gpt_approx_tokens = len(text) / 4
        results['gpt_approximate'] = int(gpt_approx_tokens)
        
        # Method 2: Word-based tokens
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        results['word_tokens'] = len(words)
        
        # Method 3: Subword-like tokens (split on punctuation and spaces)
        subword_tokens = re.findall(r'\w+|[^\w\s]', text)
        results['subword_tokens'] = len(subword_tokens)
        
        # Method 4: Character-level tokens
        results['character_tokens'] = len(text)
        
        # Method 5: Whitespace tokens
        whitespace_tokens = text.split()
        results['whitespace_tokens'] = len(whitespace_tokens)
        
        # Method 6: Sentence tokens
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        results['sentence_tokens'] = len(sentences)
        
        # Method 7: N-gram tokens (bigrams)
        if len(words) > 1:
            bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
            results['bigram_tokens'] = len(bigrams)
        else:
            results['bigram_tokens'] = 0
        
        # Method 8: Unique tokens
        results['unique_word_tokens'] = len(set(words))
        
        return results
    
    def analyze_file_tokens(self, file_path):
        """Analyze tokens in a single file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Get basic file info
            file_size = os.path.getsize(file_path)
            line_count = len([line for line in content.splitlines() if line.strip()])
            
            # Count tokens using different methods
            token_results = self.count_tokens_advanced(content)
            
            # Additional metrics
            char_count = len(content)
            char_no_spaces = len(content.replace(' ', ''))
            
            file_analysis = {
                'filename': os.path.basename(file_path),
                'file_path': file_path,
                'file_size_bytes': file_size,
                'file_size_kb': file_size / 1024,
                'file_size_mb': file_size / (1024 * 1024),
                'line_count': line_count,
                'character_count': char_count,
                'character_count_no_spaces': char_no_spaces,
                **token_results,
                'tokens_per_line': token_results['word_tokens'] / line_count if line_count > 0 else 0,
                'chars_per_token': char_count / token_results['word_tokens'] if token_results['word_tokens'] > 0 else 0,
                'compression_ratio': token_results['unique_word_tokens'] / token_results['word_tokens'] if token_results['word_tokens'] > 0 else 0
            }
            
            return file_analysis
            
        except Exception as e:
            print(f"❌ Error analyzing {file_path}: {e}")
            return None
    
    def count_all_files(self):
        """Count tokens in all .txt files"""
        print("🔢 COMPREHENSIVE TOKEN COUNTING")
        print("="*50)
        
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
            print(f"❌ No .txt files found in {self.dataset_folder}!")
            return
        
        print(f"📁 Found {len(txt_files)} .txt files")
        print("📊 Counting tokens for each file...\n")
        
        all_results = []
        totals = {}
        start_time = time.time()
        
        for i, file_path in enumerate(txt_files, 1):
            print(f"[{i:3d}/{len(txt_files)}] {os.path.basename(file_path):<30}", end=" ")
            
            result = self.analyze_file_tokens(file_path)
            
            if result:
                all_results.append(result)
                
                # Print key metrics
                print(f"Words: {result['word_tokens']:>8,} | "
                      f"GPT~: {result['gpt_approximate']:>8,} | "
                      f"Lines: {result['line_count']:>6,} | "
                      f"Size: {result['file_size_mb']:>6.2f}MB")
                
                # Accumulate totals
                for key, value in result.items():
                    if isinstance(value, (int, float)) and key not in ['filename', 'file_path']:
                        totals[key] = totals.get(key, 0) + value
            else:
                print("❌ FAILED")
        
        processing_time = time.time() - start_time
        
        # Summary
        print(f"\n⏱️  Processing completed in {processing_time:.2f} seconds")
        print(f"\n📈 TOTAL TOKEN COUNTS ACROSS ALL FILES:")
        print("="*60)
        
        if totals:
            print(f"📁 Files processed: {len(all_results)}")
            print(f"💾 Total size: {totals.get('file_size_mb', 0):.2f} MB")
            print(f"📄 Total lines: {totals.get('line_count', 0):,}")
            print(f"🔤 Total characters: {totals.get('character_count', 0):,}")
            print()
            print("🎯 TOKEN COUNTS BY METHOD:")
            print(f"   • Word tokens:           {totals.get('word_tokens', 0):>12,}")
            print(f"   • GPT approximate:       {totals.get('gpt_approximate', 0):>12,}")
            print(f"   • Subword tokens:        {totals.get('subword_tokens', 0):>12,}")
            print(f"   • Whitespace tokens:     {totals.get('whitespace_tokens', 0):>12,}")
            print(f"   • Character tokens:      {totals.get('character_tokens', 0):>12,}")
            print(f"   • Sentence tokens:       {totals.get('sentence_tokens', 0):>12,}")
            print(f"   • Bigram tokens:         {totals.get('bigram_tokens', 0):>12,}")
            print(f"   • Unique word tokens:    {totals.get('unique_word_tokens', 0):>12,}")
            
            # Averages
            num_files = len(all_results)
            print(f"\n📊 AVERAGES PER FILE:")
            print(f"   • Avg word tokens/file:  {totals.get('word_tokens', 0)/num_files:>12,.0f}")
            print(f"   • Avg GPT tokens/file:   {totals.get('gpt_approximate', 0)/num_files:>12,.0f}")
            print(f"   • Avg lines/file:        {totals.get('line_count', 0)/num_files:>12,.0f}")
            print(f"   • Avg size/file:         {totals.get('file_size_mb', 0)/num_files:>12.2f} MB")
        
        # Save results
        self.save_token_results(all_results, totals)
        
        return all_results, totals
    
    def save_token_results(self, all_results, totals):
        """Save token counting results"""
        print(f"\n💾 SAVING TOKEN ANALYSIS:")
        
        # 1. Detailed JSON report
        report = {
            'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'dataset_folder': self.dataset_folder,
            'total_files_analyzed': len(all_results),
            'overall_totals': totals,
            'file_details': all_results
        }
        
        with open('token_count_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("   ✅ Detailed token analysis: 'token_count_analysis.json'")
        
        # 2. Simple summary
        with open('token_summary.txt', 'w', encoding='utf-8') as f:
            f.write("TOKEN COUNT SUMMARY\n")
            f.write("="*30 + "\n\n")
            f.write(f"Dataset: {self.dataset_folder}\n")
            f.write(f"Files: {len(all_results)}\n")
            f.write(f"Total word tokens: {totals.get('word_tokens', 0):,}\n")
            f.write(f"Total GPT approx tokens: {totals.get('gpt_approximate', 0):,}\n")
            f.write(f"Total size: {totals.get('file_size_mb', 0):.2f} MB\n")
            f.write(f"Total lines: {totals.get('line_count', 0):,}\n")
        print("   ✅ Quick summary: 'token_summary.txt'")
        
        # 3. CSV for spreadsheet analysis
        try:
            import csv
            with open('token_counts_per_file.csv', 'w', newline='', encoding='utf-8') as f:
                if all_results:
                    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
                    writer.writeheader()
                    writer.writerows(all_results)
            print("   ✅ CSV export: 'token_counts_per_file.csv'")
        except ImportError:
            print("   ⚠️  CSV module not available")
    
    def get_largest_files(self, all_results, top_n=10):
        """Get largest files by token count"""
        if not all_results:
            return []
        
        sorted_files = sorted(all_results, key=lambda x: x['word_tokens'], reverse=True)
        
        print(f"\n🏆 TOP {top_n} LARGEST FILES BY TOKEN COUNT:")
        print("-" * 70)
        
        for i, file_info in enumerate(sorted_files[:top_n], 1):
            print(f"{i:2d}. {file_info['filename']:<30} "
                  f"{file_info['word_tokens']:>8,} tokens "
                  f"({file_info['file_size_mb']:>6.2f} MB)")
        
        return sorted_files[:top_n]

def main():
    """Run token counting analysis"""
    counter = TokenCounter()
    
    # Count tokens in all files
    all_results, totals = counter.count_all_files()
    
    if all_results:
        # Show largest files
        counter.get_largest_files(all_results)
        
        print(f"\n🎉 Token counting complete!")
        print(f"📊 Check generated files for detailed results")

if __name__ == "__main__":
    main()
