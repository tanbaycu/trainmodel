import tiktoken

def count_tokens_in_file(file_path, model_name="gpt-3.5-turbo"):
    # Chọn tokenizer phù hợp với model
    encoding = tiktoken.encoding_for_model(model_name)
    
    total_tokens = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = encoding.encode(line.strip())
            total_tokens += len(tokens)
    
    print(f"Total tokens in '{file_path}': {total_tokens:,}")

if __name__ == "__main__":
    count_tokens_in_file("data.txt")
