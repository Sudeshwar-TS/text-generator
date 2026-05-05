from transformers import pipeline

# Force PyTorch (IMPORTANT)
generator = pipeline("text-generation", model="gpt2", framework="pt")

prompt = input("Enter your text prompt: ")

output = generator(
    prompt,
    max_new_tokens=50,
    temperature=0.7,
    repetition_penalty=1.2,
    num_return_sequences=1
)

print("\nGenerated Text:\n", output[0]["generated_text"])