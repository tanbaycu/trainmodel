# Semantic text generator for more natural responses
import os
import re
import json
import pickle
import random
import numpy as np
from collections import defaultdict, Counter
import time

class SemanticTextGenerator:
    def __init__(self, model_path="advanced_ai_model.pkl"):
        """
        Initialize semantic text generator
        """
        self.model_path = model_path
        self.documents = []
        self.word_vectors = {}
        self.word_clusters = {}
        self.sentence_patterns = []
        self.transition_matrix = {}
        self.vocabulary = set()
        self.ngram_model = {}
        
        # Load model if available
        self.load_model()
        
        # Build language model
        self.build_language_model()
    
    def load_model(self):
        """
        Load trained model
        """
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    model_data = pickle.load(f)
                    
                    self.documents = model_data.get('documents', [])
                    self.word_vectors = model_data.get('word_vectors', {})
                    self.word_clusters = model_data.get('word_clusters', {})
                
                print(f"✅ Loaded model from {self.model_path}")
                print(f"   • Documents: {len(self.documents)}")
                print(f"   • Word clusters: {len(self.word_clusters)}")
                
                return True
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                return False
        else:
            print(f"⚠️  Model file {self.model_path} not found")
            return False
    
    def build_language_model(self):
        """
        Build language model from documents
        """
        print("🔧 Building language model...")
        
        if not self.documents:
            print("❌ No documents available to build language model")
            return
        
        # Extract sentences
        sentences = []
        for doc in self.documents:
            content = doc['content']
            doc_sentences = re.split(r'(?<=[.!?])\s+', content)
            sentences.extend([s.strip() for s in doc_sentences if len(s.strip()) > 10])
        
        # Extract sentence patterns
        self.extract_sentence_patterns(sentences)
        
        # Build n-gram model
        self.build_ngram_model(sentences)
        
        # Build vocabulary
        self.build_vocabulary(sentences)
        
        print(f"✅ Language model built:")
        print(f"   • Sentences analyzed: {len(sentences)}")
        print(f"   • Sentence patterns: {len(self.sentence_patterns)}")
        print(f"   • Vocabulary size: {len(self.vocabulary)}")
        print(f"   • N-gram transitions: {sum(len(transitions) for transitions in self.ngram_model.values())}")
    
    def extract_sentence_patterns(self, sentences, max_patterns=100):
        """
        Extract common sentence patterns
        """
        patterns = []
        
        for sentence in sentences:
            # Create pattern by replacing specific words with placeholders
            pattern = sentence
            
            # Replace named entities with placeholders
            pattern = re.sub(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', '{ENTITY}', pattern)
            
            # Replace numbers with placeholders
            pattern = re.sub(r'\b\d+(?:\.\d+)?\b', '{NUMBER}', pattern)
            
            # Simplify pattern by keeping structure words
            words = pattern.split()
            simplified = []
            for word in words:
                if word.lower() in {'the', 'a', 'an', 'in', 'on', 'at', 'by', 'with', 'from', 'to', 'of', 'for', 'and', 'or', 'but', 'if', 'when', 'where', 'how', 'what', 'which', 'who', 'whom', 'whose', 'that', 'this', 'these', 'those'}:
                    simplified.append(word.lower())
                elif '{ENTITY}' in word or '{NUMBER}' in word:
                    simplified.append(word)
                else:
                    simplified.append('{WORD}')
            
            pattern = ' '.join(simplified)
            patterns.append(pattern)
        
        # Count pattern frequencies
        pattern_counts = Counter(patterns)
        
        # Keep most common patterns
        self.sentence_patterns = [pattern for pattern, count in pattern_counts.most_common(max_patterns)]
    
    def build_ngram_model(self, sentences, n=3):
        """
        Build n-gram model for text generation
        """
        ngram_model = defaultdict(Counter)
        
        for sentence in sentences:
            # Tokenize
            words = ['<START>'] + re.findall(r'\b[a-zA-Z]+\b', sentence.lower()) + ['<END>']
            
            # Build n-grams
            for i in range(len(words) - n + 1):
                prefix = tuple(words[i:i+n-1])
                next_word = words[i+n-1]
                ngram_model[prefix][next_word] += 1
        
        # Convert to probability distribution
        for prefix, next_words in ngram_model.items():
            total = sum(next_words.values())
            for word in next_words:
                next_words[word] /= total
        
        self.ngram_model = dict(ngram_model)
    
    def build_vocabulary(self, sentences):
        """
        Build vocabulary from sentences
        """
        vocabulary = set()
        
        for sentence in sentences:
            words = re.findall(r'\b[a-zA-Z]+\b', sentence.lower())
            vocabulary.update(words)
        
        self.vocabulary = vocabulary
    
    def generate_text(self, seed_words, length=100):
        """
        Generate text using n-gram model and seed words
        """
        if not self.ngram_model:
            return "Language model not built yet."
        
        # Start with seed words or random start
        if seed_words:
            seed_words = [word.lower() for word in seed_words if word.lower() in self.vocabulary]
            if len(seed_words) >= 2:
                current = tuple(seed_words[-2:])
            elif len(seed_words) == 1:
                current = ('<START>', seed_words[0])
            else:
                current = ('<START>', random.choice(list(self.vocabulary)))
        else:
            current = ('<START>', random.choice(list(self.vocabulary)))
        
        # Generate text
        result = list(current)
        result.remove('<START>')
        
        for _ in range(length):
            if current in self.ngram_model:
                # Get next word based on probability distribution
                next_words = self.ngram_model[current]
                next_word = random.choices(
                    list(next_words.keys()),
                    weights=list(next_words.values()),
                    k=1
                )[0]
            else:
                # Fallback to random word from vocabulary
                next_word = random.choice(list(self.vocabulary))
            
            # Stop if end token
            if next_word == '<END>':
                break
            
            result.append(next_word)
            current = (current[1], next_word)
        
        # Format result
        text = ' '.join(result)
        
        # Capitalize first letter and fix basic punctuation
        text = text[0].upper() + text[1:]
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        
        return text
    
    def generate_structured_answer(self, question_type, focus_words, length=150):
        """
        Generate structured answer based on question type
        """
        if not self.documents:
            return "No data available to generate answer."
        
        # Find relevant documents containing focus words
        relevant_docs = []
        for doc in self.documents:
            content = doc['content'].lower()
            if any(word.lower() in content for word in focus_words):
                relevant_docs.append(doc['content'])
        
        if not relevant_docs:
            # Fallback to random documents
            relevant_docs = [doc['content'] for doc in random.sample(self.documents, min(5, len(self.documents)))]
        
        # Extract relevant sentences
        relevant_sentences = []
        for content in relevant_docs:
            sentences = re.split(r'(?<=[.!?])\s+', content)
            for sentence in sentences:
                if any(word.lower() in sentence.lower() for word in focus_words):
                    relevant_sentences.append(sentence)
        
        if not relevant_sentences:
            # Generate text using n-gram model
            return self.generate_text(focus_words, length)
        
        # Different structures based on question type
        if question_type == 'definition':
            return self.generate_definition(focus_words, relevant_sentences)
        elif question_type == 'explanation':
            return self.generate_explanation(focus_words, relevant_sentences)
        elif question_type == 'comparison':
            return self.generate_comparison(focus_words, relevant_sentences)
        elif question_type == 'list':
            return self.generate_list(focus_words, relevant_sentences)
        else:
            return self.generate_general_answer(focus_words, relevant_sentences)
    
    def generate_definition(self, focus_words, relevant_sentences):
        """
        Generate definition-style answer
        """
        # Try to find definition sentences
        definition_sentences = []
        for sentence in relevant_sentences:
            if re.search(r'\b(is|are|refers to|defined as)\b', sentence.lower()):
                definition_sentences.append(sentence)
        
        if definition_sentences:
            # Start with a definition
            answer = random.choice(definition_sentences)
            
            # Add supporting information
            supporting = [s for s in relevant_sentences if s not in definition_sentences]
            if supporting:
                answer += " " + random.choice(supporting)
            
            return answer
        
        # Fallback to template
        subject = ' '.join(focus_words).title()
        return f"{subject} refers to {self.generate_text(focus_words, 80)}."
    
    def generate_explanation(self, focus_words, relevant_sentences):
        """
        Generate explanation-style answer
        """
        # Try to find process/method sentences
        process_sentences = []
        for sentence in relevant_sentences:
            if re.search(r'\b(process|method|technique|approach|steps|stages|phases)\b', sentence.lower()):
                process_sentences.append(sentence)
        
        if process_sentences:
            # Start with process description
            answer = random.choice(process_sentences)
            
            # Add steps if available
            steps = []
            for sentence in relevant_sentences:
                if re.search(r'\b(first|second|third|next|then|finally|lastly)\b', sentence.lower()):
                    steps.append(sentence)
            
            if steps:
                answer += " The process involves these steps: " + " ".join(steps[:3])
            
            return answer
        
        # Fallback to template
        subject = ' '.join(focus_words).title()
        return f"The process of {subject} works by {self.generate_text(focus_words, 100)}."
    
    def generate_comparison(self, focus_words, relevant_sentences):
        """
        Generate comparison-style answer
        """
        # Try to find comparison sentences
        comparison_sentences = []
        for sentence in relevant_sentences:
            if re.search(r'\b(compared|comparison|differs|different|distinction|versus|vs)\b', sentence.lower()):
                comparison_sentences.append(sentence)
        
        if comparison_sentences:
            # Combine comparison sentences
            answer = " ".join(comparison_sentences[:3])
            return answer
        
        # Fallback to template
        subject = ' '.join(focus_words).title()
        return f"When comparing {subject}, {self.generate_text(focus_words, 120)}."
    
    def generate_list(self, focus_words, relevant_sentences):
        """
        Generate list-style answer
        """
        # Extract potential list items
        list_items = []
        
        for sentence in relevant_sentences:
            # Look for comma-separated lists
            list_match = re.search(r'(?:include|includes|including|such as|are)(?:\s+the\s+following)?[:\s]+([^.]+)', sentence)
            if list_match:
                items = list_match.group(1).split(',')
                list_items.extend([item.strip() for item in items if item.strip()])
        
        if list_items:
            # Format as a list
            subject = ' '.join(focus_words).title()
            answer = f"The key aspects of {subject} include:"
            
            for i, item in enumerate(list_items[:5]):
                answer += f"\n{i+1}. {item}"
            
            return answer
        
        # Fallback to extracting sentences
        subject = ' '.join(focus_words).title()
        answer = f"Key points about {subject}:"
        
        for i, sentence in enumerate(relevant_sentences[:5]):
            answer += f"\n{i+1}. {sentence}"
        
        return answer
    
    def generate_general_answer(self, focus_words, relevant_sentences):
        """
        Generate general answer
        """
        # Combine relevant sentences (up to 3)
        if len(relevant_sentences) > 3:
            selected_sentences = random.sample(relevant_sentences, 3)
        else:
            selected_sentences = relevant_sentences
        
        answer = " ".join(selected_sentences)
        
        # If answer is too short, add generated text
        if len(answer) < 100:
            answer += " " + self.generate_text(focus_words, 80)
        
        return answer

def main():
    """
    Test the semantic text generator
    """
    print("🔤 SEMANTIC TEXT GENERATOR")
    print("="*50)
    
    generator = SemanticTextGenerator()
    
    print("\n📝 TEXT GENERATION TEST")
    print("-"*50)
    
    test_seeds = [
        ["data", "analysis"],
        ["machine", "learning"],
        ["neural", "networks"],
        ["algorithm", "complexity"],
        ["software", "development"]
    ]
    
    for seed in test_seeds:
        print(f"\n🌱 Seed words: {', '.join(seed)}")
        generated_text = generator.generate_text(seed, length=80)
        print(f"📄 Generated: {generated_text}")
    
    print("\n🧠 STRUCTURED ANSWER TEST")
    print("-"*50)
    
    test_questions = [
        ("What is machine learning?", "definition", ["machine", "learning"]),
        ("How does neural network work?", "explanation", ["neural", "network"]),
        ("What are the differences between supervised and unsupervised learning?", "comparison", ["supervised", "unsupervised", "learning"]),
        ("What are the main components of a computer system?", "list", ["computer", "system", "components"])
    ]
    
    for question, q_type, focus in test_questions:
        print(f"\n❓ Question: {question}")
        print(f"📋 Type: {q_type}, Focus: {', '.join(focus)}")
        
        start_time = time.time()
        answer = generator.generate_structured_answer(q_type, focus)
        generation_time = time.time() - start_time
        
        print(f"🧠 Answer ({generation_time:.2f}s):")
        print(f"{answer}")

if __name__ == "__main__":
    main()
