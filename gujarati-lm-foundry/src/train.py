import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import config
from src.model_architecture import get_model
from src.dataset import get_dataloader

def train_model():
    """Main function to train the language model."""
    print(f"Starting training on device: {config.DEVICE}")

    # Create directories if they don't exist
    if not os.path.exists(config.CHECKPOINT_PATH):
        os.makedirs(config.CHECKPOINT_PATH)

    # --- 1. Load components ---
    print("Loading model, dataloader, and optimizer...")
    model = get_model().to(config.DEVICE)
    dataloader = get_dataloader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    # --- 2. Training Loop ---
    model.train()
    total_steps = 0
    start_time = time.time()

    for epoch in range(config.NUM_EPOCHS):
        print(f"--- Epoch {epoch + 1}/{config.NUM_EPOCHS} ---")

        for i, batch in enumerate(dataloader):
            inputs = batch[:, :-1].to(config.DEVICE)
            targets = batch[:, 1:].to(config.DEVICE)

            # --- Mixed-precision training ---
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs.view(-1, config.VOCAB_SIZE), targets.reshape(-1))

            # --- Gradient Accumulation ---
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS
            scaler.scale(loss).backward()

            if (i + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                total_steps += 1

                # --- Logging ---
                if total_steps % config.LOG_INTERVAL == 0:
                    elapsed_time = time.time() - start_time
                    steps_per_sec = total_steps / elapsed_time
                    print(f"Step: {total_steps}, Loss: {loss.item() * config.GRADIENT_ACCUMULATION_STEPS:.4f}, "
                          f"LR: {optimizer.param_groups[0]['lr']:.6f}, Steps/sec: {steps_per_sec:.2f}")

                # --- Checkpointing ---
                if total_steps % config.SAVE_INTERVAL == 0:
                    checkpoint_path = os.path.join(config.CHECKPOINT_PATH, f"model_step_{total_steps}.pt")
                    torch.save(model.state_dict(), checkpoint_path)
                    print(f"Saved checkpoint to {checkpoint_path}")

    print("Training finished.")
    final_model_path = os.path.join(config.CHECKPOINT_PATH, "final_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"Saved final model to {final_model_path}")

def main():
    """Main function to run model training."""
    train_model()

if __name__ == "__main__":
    main()
