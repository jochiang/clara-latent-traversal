"""
Utility functions for working with CLaRa models.
Handles device placement issues in the original code.
"""

import torch
from transformers import AutoModel
from typing import List, Tuple
import warnings

warnings.filterwarnings('ignore')


def load_clara_model(
    model_path: str = "clara_model/compression-16",
    device: str = "cuda",
) -> "AutoModel":
    """Load CLaRa model with proper device handling."""
    print(f"Loading CLaRa from {model_path}...", flush=True)

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    print("Model loaded from checkpoint", flush=True)

    if device == "cuda":
        print("Moving to CUDA...", flush=True)
        model = model.cuda()
        # Move tokenizer's memory token tensor to GPU
        model.decoder_tokenizer.mem_token_ids_pt = model.decoder_tokenizer.mem_token_ids_pt.cuda()
        print("Moved to CUDA", flush=True)

    model.eval()
    print(f"Model loaded. VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB" if device == "cuda" else "Model loaded on CPU", flush=True)
    return model


def compress_documents_safe(model, documents: List[str], device: str = "cuda") -> torch.Tensor:
    """
    Compress documents with proper device handling.

    Returns: Tensor [n_docs, n_mem_tokens, hidden_size]
    """
    # Prepare encoder inputs manually with device handling
    tokenizer = model.decoder_tokenizer

    # Build input texts with special tokens
    texts_to_encode = [
        tokenizer.enc_token + tokenizer.bos_token + text + tokenizer.eos_token
        for text in documents
    ]

    # Tokenize
    encoded = tokenizer(
        texts_to_encode,
        return_tensors='pt',
        padding='max_length',
        max_length=model.doc_max_length + 3,
        truncation=True,
        add_special_tokens=False
    )

    input_ids = encoded['input_ids']
    attention_mask = encoded['attention_mask']

    # Add memory tokens
    n_mem = model.n_mem_tokens
    mem_tokens = torch.stack([tokenizer.mem_token_ids_pt.cpu()] * input_ids.size(0), 0)

    input_ids = torch.cat([input_ids, mem_tokens], dim=1)
    attention_mask = torch.cat([attention_mask, torch.ones(input_ids.size(0), n_mem)], dim=1)

    # Move to device
    if device == "cuda":
        input_ids = input_ids.cuda()
        attention_mask = attention_mask.cuda()

    # Compress using encoder adapter
    with torch.no_grad():
        if 'encoder_adapter' in model.adapter_keys:
            model.decoder.set_adapter('encoder_adapter')

        emb = model.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask.long(),
            output_hidden_states=True
        ).hidden_states[-1]

        # Extract memory token positions
        mem_token_ids = tokenizer.mem_token_ids_pt.to(input_ids.device)
        mask = torch.isin(input_ids, mem_token_ids)

        compressed = emb[mask].reshape(emb.size(0), -1, emb.size(-1))

    return compressed


def decode_from_compressed(
    model,
    compressed: torch.Tensor,
    question: str = "",
    max_new_tokens: int = 64,
    device: str = "cuda"
) -> str:
    """
    Generate text from compressed vectors with proper device handling.

    Args:
        compressed: [n_docs, n_mem_tokens, hidden_size] or [n_mem_tokens, hidden_size]
    """
    if compressed.dim() == 2:
        compressed = compressed.unsqueeze(0)

    n_docs = compressed.size(0)
    model.generation_top_k = n_docs

    tokenizer = model.decoder_tokenizer

    # Build prompt with memory token placeholders
    mem_tokens_str = ''.join(tokenizer.mem_tokens) + tokenizer.sep_token
    docs_placeholder = mem_tokens_str * n_docs

    prompt_system = 'You are a helpful assistant. Your task is to extract relevant information from provided documents and to answer to questions as briefly as possible.'
    prompt_user = f"Background:\n{docs_placeholder}\n\nQuestion:{question}"

    messages = [
        {"role": "system", "content": prompt_system},
        {"role": "user", "content": prompt_user}
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except:
        # Fallback for models without system role
        prompt = f"{prompt_system}\n{prompt_user}"

    # Tokenize prompt
    dec_inputs = tokenizer(
        [prompt],
        return_tensors='pt',
        padding=True,
        add_special_tokens=False,
        truncation=True,
        max_length=1024,
    )

    dec_input_ids = dec_inputs['input_ids']
    dec_attention_mask = dec_inputs['attention_mask']

    if device == "cuda":
        dec_input_ids = dec_input_ids.cuda()
        dec_attention_mask = dec_attention_mask.cuda()
        compressed = compressed.cuda()

    # Get base embeddings
    inputs_embeds = model.decoder.get_input_embeddings()(dec_input_ids)

    # Find memory token positions and replace with compressed vectors
    num_embs = compressed.size(1)  # n_mem_tokens
    slot_len = num_embs + (1 if model.sep else 0)

    # Find first memory token position
    first_mem_idx = (dec_input_ids[0] == tokenizer.mem_token_ids[0]).nonzero(as_tuple=True)[0]
    if len(first_mem_idx) > 0:
        start = first_mem_idx[0].item()

        for j in range(n_docs):
            slot_start = start + j * slot_len
            inputs_embeds[0, slot_start:slot_start + num_embs, :] = compressed[j]

    # Generate
    with torch.no_grad():
        if 'decoder_adapter' in model.adapter_keys:
            model.decoder.set_adapter('decoder_adapter')

        output_ids = model.decoder.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=dec_attention_mask,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def interpolate_compressed(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    alpha: float = 0.5
) -> torch.Tensor:
    """
    Linear interpolation between two compressed document vectors.

    Args:
        vec_a: [n_mem_tokens, hidden_size]
        vec_b: [n_mem_tokens, hidden_size]
        alpha: 0.0 = all vec_a, 1.0 = all vec_b

    Returns:
        Interpolated vector [n_mem_tokens, hidden_size]
    """
    return (1 - alpha) * vec_a + alpha * vec_b


def compute_vector_similarity(vec_a: torch.Tensor, vec_b: torch.Tensor) -> dict:
    """Compute similarity metrics between two compressed vectors."""
    a_flat = vec_a.flatten().float()
    b_flat = vec_b.flatten().float()

    cosine = torch.nn.functional.cosine_similarity(
        a_flat.unsqueeze(0), b_flat.unsqueeze(0)
    ).item()

    l2_dist = torch.norm(a_flat - b_flat).item()

    return {
        "cosine_similarity": cosine,
        "l2_distance": l2_dist,
        "vec_a_norm": torch.norm(a_flat).item(),
        "vec_b_norm": torch.norm(b_flat).item(),
    }


if __name__ == "__main__":
    # Quick test
    model = load_clara_model()

    doc = "Apple announced a new M4 chip with 40% better power efficiency than M3."

    print("\nCompressing document...")
    compressed = compress_documents_safe(model, [doc])
    print(f"Compressed shape: {compressed.shape}")

    print("\nDecoding from compressed...")
    output = decode_from_compressed(model, compressed, "What was announced?")
    print(f"Output: {output}")
