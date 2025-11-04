import os
import torch
import torch.nn.functional as F
import sentencepiece as spm
import config
from src.model_architecture import get_model

def generate_text(prompt, model, tokenizer, max_tokens_to_generate, device, temperature, top_k):
    """
    Generates text from a prompt using the trained model.
    """
    model.eval()

    # Encode the prompt
    input_ids = tokenizer.encode_as_ids(prompt)
    input_tensor = torch.tensor(input_ids).unsqueeze(0).to(device)

    generated_ids = []

    with torch.no_grad():
        for _ in range(max_tokens_to_generate):
            outputs = model(input_tensor)

            # Get the logits for the last token
            next_token_logits = outputs[0, -1, :]

            # Apply temperature
            next_token_logits = next_token_logits / temperature

            # Apply top-k sampling
            top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
            top_k_probs = F.softmax(top_k_logits, dim=-1)

            # Sample from the top-k distribution
            next_token_id = top_k_indices[torch.multinomial(top_k_probs, num_samples=1)]

            # Append the generated token
            generated_ids.append(next_token_id.item())

            # Update the input tensor
            input_tensor = torch.cat([input_tensor, next_token_id.unsqueeze(0).unsqueeze(0)], dim=1)

            # Stop if EOS token is generated
            if next_token_id.item() == tokenizer.eos_id():
                break

    return tokenizer.decode_ids(generated_ids)

def main():
    """Main function to run inference."""
    # --- 1. Load components ---
    print("Loading model and tokenizer for inference...")
    device = config.DEVICE
    model = get_model().to(device)

    # Find the latest checkpoint
    latest_checkpoint = max([os.path.join(config.CHECKPOINT_PATH, f) for f in os.listdir(config.CHECKPOINT_PATH)], key=os.path.getctime)
    model.load_state_dict(torch.load(latest_checkpoint, map_location=device))
    print(f"Loaded model from {latest_checkpoint}")

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(config.TOKENIZER_FILE)

    # --- 2. Generate text ---
    prompt = "તમારું નામ શું છે?" # "What is your name?"
    print(f"Prompt: {prompt}")

    generated_text = generate_text(
        prompt=prompt,
        model=model,
        tokenizer=tokenizer,
        max_tokens_to_generate=config.MAX_TOKENS_TO_GENERATE,
        device=device,
        temperature=config.TEMPERATURE,
        top_k=config.TOP_K
    )

    print(f"Generated text: {generated_text}")

if __name__ == "__main__":
    if os.path.exists(config.CHECKPOINT_PATH) and len(os.listdir(config.CHECKPOINT_PATH)) > 0:
        main()
    else:
        print("No trained model found. Please run the training script first.")
