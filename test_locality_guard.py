"""from PIL import Image
import torch
from dam import DescribeAnythingModel  # same as demo_simple.py


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    # Match demo_simple defaults
    model_path = "nvidia/DAM-3B-Self-Contained"  # you can also use DAM-3B
    conv_mode = "v1"
    prompt_mode = "full+focal_crop"  # demo_simple maps "focal_prompt" -> this

    dam = DescribeAnythingModel(
    model_path=model_path,
    conv_mode=conv_mode,
    prompt_mode=prompt_mode,
    use_locality_guard=True,      # our new flag
    lambda_penalty=1.5,
    ).to(device).eval()

    dam = dam.to(device)

    # Load image + simple full mask
    image_pil = Image.open("images/1.jpg").convert("RGB")
    mask_pil = Image.open("images/1_example_mask.png").convert("L")

    query = "<image>\nDescribe the masked region in detail."

    # Exactly like demo_simple, but streaming=False so we just get a string
    with torch.no_grad():
        result = dam.get_description(
        image_pil,
        mask_pil,
        query,
        streaming=False,
        temperature=0.2,
        top_p=0.5,
        num_beams=1,
        max_new_tokens=128,
        )

    print("\n=== MODEL OUTPUT ===")
    print(result)

if __name__ == "__main__":
    main()"""

from PIL import Image
import argparse
import torch

from dam import DescribeAnythingModel

def run_with_lambda(lambda_val: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===== lambda = {lambda_val} on device {device} =====")

    model_path = "nvidia/DAM-3B-Self-Contained"
    conv_mode = "v1"
    prompt_mode = "full+focal_crop"

    dam = DescribeAnythingModel(
        model_path=model_path,
        conv_mode=conv_mode,
        prompt_mode=prompt_mode,
        use_locality_guard=True,
        lambda_penalty=lambda_val,
    ).to(device).eval()

    image_pil = Image.open("images/1.jpg").convert("RGB")
    mask_pil  = Image.open("images/1_example_mask.png").convert("L")

    query = "<image>\nDescribe the masked region in detail."

    with torch.no_grad():
        result = dam.get_description(
            image_pil,
            mask_pil,
            query,
            streaming=False,
            temperature=0.2,
            top_p=0.5,
            num_beams=1,
            max_new_tokens=128,
        )

    print("CAPTION:", result)

    lg = dam.locality_guard_processor
    if lg is not None and lg.metrics["leakage"]:
        mean_leak = sum(lg.metrics["leakage"]) / len(lg.metrics["leakage"])
        print(f"mean leakage over steps: {mean_leak:.4f}")
    else:
        print("no leakage metrics recorded")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda_val", type=float, default=1.5)
    args = parser.parse_args()

    run_with_lambda(args.lambda_val)

if __name__ == "__main__":
    main()

