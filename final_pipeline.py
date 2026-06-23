"""
VLM-verified multi-object inpainting pipeline.

Implements the loop:

    Input road image
      -> for k = 1..N (object schedule = suitcase, cow, dog, repeating):
            Re-detect road (GroundingDINO, box 0.28 / text 0.32, largest box)
            Re-segment free surface (SAM), excluding previously inserted objects
            If free surface % < 14.5%  -> scene full, stop loop
            Inpaint object (SDXL inpainting, guidance 8.5, steps 100, strength 0.9)
            Verify artifacts (Qwen2-VL-7B) -> rendering-quality only, ignores semantics
            If rejected -> retry (bounded), else accepted image seeds next iteration
      -> after k = N or scene full:
            Detectability check (GroundingDINO, box 0.25 / text 0.25)
      -> Verified augmented image

Every model (GroundingDINO, SAM, SDXL inpainting, Qwen2-VL-7B) is loaded fresh
from the Hugging Face Hub right before it is used and explicitly deleted /
GPU-memory-freed right after, so only one model lives on the GPU at a time.
This trades speed for a much smaller peak memory footprint.
"""

import os
import gc
import json
import numpy as np
import torch
from PIL import Image, ImageDraw

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    SamModel,
    SamProcessor,
    Qwen2VLForConditionalGeneration,
)
from diffusers import StableDiffusionXLInpaintPipeline

try:
    from qwen_vl_utils import process_vision_info
except ImportError as e:
    raise ImportError(
        "Missing dependency 'qwen-vl-utils'. Install it with: pip install qwen-vl-utils"
    ) from e

try:
    from IPython.display import display as _ipy_display

    def maybe_display(img):
        try:
            _ipy_display(img)
        except Exception:
            pass
except ImportError:
    def maybe_display(img):
        pass


# ==============================
#        CONFIGURATION
# ==============================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Primary Device: {DEVICE}")

INPUT_DIR = "/kaggle/input/datasets/kishan0929/images"
OUTPUT_ROOT = "output_images"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

ROAD_TEXT_LABELS = (
    "urban paved road . "
    "city street road . "
    "asphalt road surface ."
)
# Object inserted on each loop iteration, cycling: suitcase -> cow -> dog -> suitcase ...
OBJECT_SCHEDULE = ["suitcase", "cow", "dog"]

N_OBJECTS_PER_IMAGE = 3          # k = 1..N iterations per image
MAX_RETRIES_PER_OBJECT = 3       # bounded retries on VLM rejection
MIN_FREE_SURFACE_PCT = 14.5      # below this -> "scene full", stop loop

# Thresholds (per diagram)
ROAD_DET_BOX_THRESH = 0.28
ROAD_DET_TEXT_THRESH = 0.32
DETECTABILITY_BOX_THRESH = 0.25
DETECTABILITY_TEXT_THRESH = 0.25

# Hugging Face Hub model ids (all loaded via from_pretrained / HF Hub API)
GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
SAM_MODEL_ID = "facebook/sam-vit-huge"
SDXL_INPAINT_MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
VLM_MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"

OBJECT_PROMPTS = {
    "suitcase": {
        "prompt": (
            "realistic a single suitcase on an Indian street scene, "
            "one travel suitcase standing on the road, "
            "a suitcase placed naturally on the road, "
            "exactly one suitcase, only one bag, don't alter the road, "
            "the suitcase blending naturally with the environment, "
            "realistic suitcase, detailed suitcase, "
            "sharp focus, high detail, undistorted"
        ),
        "negative_prompt": (
            "blurry , low quality, cartoon, "
            "floating suitcases, distorted, unrealistic lighting, "
            "broken perspective, messy composition, low resolution, artifacts"
        ),
        "detect_labels":  "suitcase . travel bag . luggage .",
    },

    "dog": {
        "prompt": (
            "realistic a single stray dog standing or sitting on an Indian street scene, "
            "one dog on the road, "
            "the dog placed naturally on the road, "
            "exactly one dog, only one dog, don't alter the road, "
            "the dog blending naturally with the environment, "
            "realistic dog, detailed fur and anatomy, "
            "sharp focus, high detail, undistorted"
        ),
        "negative_prompt": (
            "blurry , low quality, cartoon, "
            "floating dog, distorted anatomy, extra legs, unrealistic lighting, "
            "broken perspective, messy composition, low resolution, artifacts"
        ),
        "detect_labels": "dog . stray dog",
    },

    "cow": {
        "prompt": (
            "realistic a single cow standing or sitting on an Indian street scene, "
            "one stray cow on the road, "
            "the cow placed naturally on the road, "
            "the cow casting a natural shadow, "
            "exactly one cow, only one cow, don't alter the road, "
            "the cow blending naturally with the environment, "
            "realistic cow, detailed fur and anatomy, "
            "sharp focus, high detail, undistorted"
        ),
        "negative_prompt": (
            "blurry, multiple cows, more than one cow, two or more cows, low quality, cartoon, "
            "floating cow, distorted anatomy, extra legs, unrealistic lighting, "
            "broken perspective, messy composition, low resolution, artifacts"
        ),
        "detect_labels": "cow . stray cow . cattle",
    },
}

VERIFY_PROMPT_TEMPLATE = (
    "You are inspecting an AI-inpainted image for RENDERING QUALITY ONLY. "
    "Ignore whether a {obj} logically belongs on a road or any other semantic concern. "
    "Look only for visual/rendering defects in the inserted {obj}: blurriness, melted or "
    "distorted shapes, broken or extra limbs, floating objects with no shadow or ground "
    "contact, warped textures, unnatural lighting, or visible seams/artifacts from inpainting. "
    "Reply with exactly one word on the first line: ACCEPT or REJECT. "
    "Then give a one-sentence reason on a second line."
)


# ==============================
#   MODEL LOAD / UNLOAD HELPERS
# ==============================

def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_gdino():
    print("🔹 Loading GroundingDINO on CPU to avoid Kaggle CUDA conflicts ...")
    processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GDINO_MODEL_ID, low_cpu_mem_usage=True
    ).to("cpu")
    model.eval()
    return model, processor


def unload_gdino(model, processor):
    del model, processor
    free_memory()
    print("🔹 Unloaded GroundingDINO")


def load_sam():
    print("🔹 Loading SAM ...")
    model = SamModel.from_pretrained(SAM_MODEL_ID, low_cpu_mem_usage=True).to(DEVICE)
    processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
    model.eval()
    return model, processor


def unload_sam(model, processor):
    del model, processor
    free_memory()
    print("🔹 Unloaded SAM")


def load_sdxl_inpaint():
    print("🔹 Loading SDXL inpainting pipeline ...")
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        SDXL_INPAINT_MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def unload_sdxl_inpaint(pipe):
    del pipe
    free_memory()
    print("🔹 Unloaded SDXL inpainting pipeline")


def load_vlm():
    print("🔹 Loading Qwen2-VL-7B verifier on CPU ...")
    # Using torch.float32 because standard CPUs don't support half-precision math operations natively
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        VLM_MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).to("cpu")  # Forced to CPU
    processor = AutoProcessor.from_pretrained(VLM_MODEL_ID)
    model.eval()
    return model, processor
    


def unload_vlm(model, processor):
    del model, processor
    free_memory()
    print("🔹 Unloaded Qwen2-VL-7B verifier")


# ==============================
#        UTILITIES
# ==============================

def white_pixel_percentage(mask_image: Image.Image) -> float:
    mask = mask_image.convert("L")
    mask_array = np.array(mask)
    white_pixels = np.sum(mask_array >= 200)
    total_pixels = mask_array.size
    return (white_pixels / total_pixels) * 100


def boxes_to_exclusion_mask(size, boxes, pad_ratio=0.08):
    """Binary mask (255 = excluded) covering already-placed objects, with padding."""
    w, h = size
    excl = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(excl)
    for box in boxes:
        x0, y0, x1, y1 = [float(v) for v in box]
        bw, bh = (x1 - x0), (y1 - y0)
        pad_x, pad_y = bw * pad_ratio, bh * pad_ratio
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
        draw.rectangle([x0, y0, x1, y1], fill=255)
    return excl


def subtract_mask(base_mask: Image.Image, exclusion_mask: Image.Image) -> Image.Image:
    base = np.array(base_mask.convert("L"))
    excl = np.array(exclusion_mask.convert("L"))
    result = base.copy()
    result[excl > 0] = 0
    return Image.fromarray(result)


def round_down_to_multiple_of_8(value: int) -> int:
    return value - (value % 8)


# ==============================
#   STEP: ROAD / OBJECT DETECTION (GroundingDINO)
# ==============================

def detect_road_box(image: Image.Image):
    """Loads GroundingDINO, detects the road, returns the largest box, unloads model."""
    model, processor = load_gdino()
    try:
        inputs = processor(images=image, text=ROAD_TEXT_LABELS, return_tensors="pt").to("cpu")
        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            input_ids=inputs.input_ids,
            threshold=ROAD_DET_BOX_THRESH,
            text_threshold=ROAD_DET_TEXT_THRESH,
            target_sizes=[image.size[::-1]],
        )
        result = results[0]
        boxes = result["boxes"]
        if boxes is None or boxes.numel() == 0:
            return None

        final_boxes = [b.cpu().numpy() for b in boxes]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in final_boxes]
        largest_box = final_boxes[int(np.argmax(areas))]
        return largest_box
    finally:
        unload_gdino(model, processor)


def detect_inserted_object_boxes(image: Image.Image, obj_name: str):
    """Re-detects the just-inserted object class so its box(es) can be excluded
    from the free-surface mask in the next iteration."""
    labels = OBJECT_PROMPTS[obj_name]["detect_labels"]
    model, processor = load_gdino()
    try:
        inputs = processor(images=image, text=labels, return_tensors="pt").to("cpu")
        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            input_ids=inputs.input_ids,
            threshold=ROAD_DET_BOX_THRESH,
            text_threshold=ROAD_DET_TEXT_THRESH,
            target_sizes=[image.size[::-1]],
        )
        result = results[0]
        boxes = result["boxes"]
        if boxes is None or boxes.numel() == 0:
            return []
        return [b.cpu().numpy() for b in boxes]
    finally:
        unload_gdino(model, processor)


def detectability_check(image: Image.Image, inserted_object_names):
    """Final pass: confirm each inserted object class is still detectable
    ('can you fool them?') with looser thresholds (0.25 / 0.25)."""
    if not inserted_object_names:
        return {}

    unique_objects = list(dict.fromkeys(inserted_object_names))
    
    # Fix 1: Properly concatenate labels into a single clean string for GroundingDINO
    raw_labels = []
    for name in unique_objects:
        raw_labels.append(OBJECT_PROMPTS[name]["detect_labels"].strip(" ."))
    combined_text_labels = " . ".join(raw_labels) + " ."

    model, processor = load_gdino()
    try:
        inputs = processor(images=image, text=combined_text_labels, return_tensors="pt").to("cpu")
        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            input_ids=inputs.input_ids,
            threshold=DETECTABILITY_BOX_THRESH,
            text_threshold=DETECTABILITY_TEXT_THRESH,
            target_sizes=[image.size[::-1]],
        )
        result = results[0]
        detected_labels = [str(l).lower().strip() for l in result.get("text_labels", [])]

        detection_summary = {}
        for name in unique_objects:
            # Fix 2: Split by '.' so we match actual sub-phrases instead of individual characters
            obj_labels = [
                lbl.strip().lower() 
                for lbl in OBJECT_PROMPTS[name]["detect_labels"].split(".") 
                if lbl.strip()
            ]
            
            # Check if any of the model's detected labels match our targets
            found = any(
                any(ol in dl or dl in ol for ol in obj_labels) for dl in detected_labels
            )
            detection_summary[name] = found
            
        return detection_summary
    finally:
        unload_gdino(model, processor)

# ==============================
#   STEP: FREE-SURFACE SEGMENTATION (SAM)
# ==============================

def segment_free_surface(image: Image.Image, road_box, inserted_boxes):
    """Loads SAM, segments the road region from road_box, subtracts the regions
    of previously inserted objects, unloads model. Returns a grayscale PIL mask."""
    model, processor = load_sam()
    try:
        input_boxes = [[[road_box.tolist()]]]
        inputs = processor(image, input_boxes=input_boxes, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)

        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        mask_tensor = masks[0].squeeze(0)[0]
        visual_mask = mask_tensor.cpu().numpy()
        mask_img = Image.fromarray((visual_mask * 255).astype(np.uint8))

        if inserted_boxes:
            exclusion = boxes_to_exclusion_mask(image.size, inserted_boxes)
            mask_img = subtract_mask(mask_img, exclusion)

        return mask_img
    finally:
        unload_sam(model, processor)


# ==============================
#   STEP: INPAINTING (SDXL)
# ==============================

def inpaint_object(image: Image.Image, mask_img: Image.Image, obj_name: str):
    """Loads the SDXL inpainting pipeline, runs inpainting for obj_name, unloads it."""
    cfg = OBJECT_PROMPTS[obj_name]
    pipe = load_sdxl_inpaint()
    try:
        width, height = image.size
        with torch.no_grad():
            result = pipe(
                prompt=cfg["prompt"],
                negative_prompt=cfg["negative_prompt"],
                image=image,
                mask_image=mask_img,
                guidance_scale=8.9,
                num_inference_steps=50,
                strength=0.9,
                width=width,
                height=height,
            ).images[0]
        return result
    finally:
        unload_sdxl_inpaint(pipe)


# ==============================
#   STEP: VLM ARTIFACT VERIFICATION (Qwen2-VL-7B)
# ==============================

def verify_with_vlm(image: Image.Image, obj_name: str):
    """Loads Qwen2-VL-7B, judges RENDERING QUALITY ONLY (ignores semantics),
    unloads model. Returns (accepted: bool, raw_model_reply: str)."""
    model, processor = load_vlm()
    try:
        prompt_text = VERIFY_PROMPT_TEMPLATE.format(obj=obj_name)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cpu")  # Forced tokens/images tensor generation processing to CPU

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=64)

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()

        accepted = output_text.upper().startswith("ACCEPT")
        return accepted, output_text
    finally:
        unload_vlm(model, processor)
    return True , "ACCEPT"


# ==============================
#   MAIN PER-IMAGE PIPELINE
# ==============================

def process_image(image_path: str, output_root: str):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n🖼️ Processing: {image_name}")

    image = Image.open(image_path).convert("RGB")
    new_width = round_down_to_multiple_of_8(image.size[0])
    new_height = round_down_to_multiple_of_8(image.size[1])
    image = image.resize((new_width, new_height))
    maybe_display(image.resize((max(1, new_width // 4), max(1, new_height // 4))))

    image_output_dir = os.path.join(output_root, image_name)
    os.makedirs(image_output_dir, exist_ok=True)

    current_image = image.copy()
    
    # Save the resized initial target image
    current_image.save(os.path.join(image_output_dir, f"{image_name}_initial.jpg"))

    inserted_boxes = []     # boxes of previously inserted objects (SAM exclusion)
    inserted_objects = []   # object names actually accepted, in order

    for k in range(N_OBJECTS_PER_IMAGE):
        obj_name = OBJECT_SCHEDULE[k % len(OBJECT_SCHEDULE)]
        print(f"\n--- Iteration {k + 1}/{N_OBJECTS_PER_IMAGE}: target object = '{obj_name}' ---")

        # Re-detect road
        road_box = detect_road_box(current_image)
        if road_box is None:
            print("⚠️ No road detected, stopping loop for this image.")
            break

        # Save an intermediate visualization drawing the detected road bounding box
        road_box_vis = current_image.copy()
        draw_road = ImageDraw.Draw(road_box_vis)
        draw_road.rectangle(road_box.tolist(), outline="red", width=4)
        road_box_vis.save(os.path.join(image_output_dir, f"{image_name}_k{k+1}_road_box.jpg"))

        # Re-segment free surface, excluding previously inserted objects
        mask_img = segment_free_surface(current_image, road_box, inserted_boxes)

        free_pct = white_pixel_percentage(mask_img)
        print(f"Free surface: {free_pct:.2f}%")
        if free_pct < MIN_FREE_SURFACE_PCT:
            print(f"🛑 Scene full ({free_pct:.2f}% < {MIN_FREE_SURFACE_PCT}%). Stopping loop.")
            mask_img.save(os.path.join(image_output_dir, f"{image_name}_k{k+1}_scene_full_mask.jpg"))
            break

        mask_img.save(os.path.join(image_output_dir, f"{image_name}_k{k+1}_{obj_name}_mask.jpg"))

        # Inpaint + verify, with bounded retries
        accepted_image = None
        for attempt in range(1, MAX_RETRIES_PER_OBJECT + 1):
            print(f"   ↳ Inpainting attempt {attempt}/{MAX_RETRIES_PER_OBJECT} for '{obj_name}'")
            candidate = inpaint_object(current_image, mask_img, obj_name)

            # Save every intermediate raw candidate image generated by SDXL
            candidate.save(os.path.join(image_output_dir, f"{image_name}_k{k+1}_{obj_name}_candidate_try{attempt}.jpg"))

            ok, reason = verify_with_vlm(candidate, obj_name)
            print(f"    VLM verdict: {'ACCEPT' if ok else 'REJECT'} — {reason}")

            if ok:
                accepted_image = candidate
                break
            candidate.save(
                os.path.join(image_output_dir, f"{image_name}_k{k+1}_{obj_name}_rejected_try{attempt}.jpg")
            )

        if accepted_image is None:
            print(f"🛑 All {MAX_RETRIES_PER_OBJECT} attempts rejected for '{obj_name}'. Skipping this object.")
            continue

        # Accept: this image seeds the next iteration
        current_image = accepted_image
        step_path = os.path.join(image_output_dir, f"{image_name}_k{k+1}_{obj_name}_accepted.jpg")
        current_image.save(step_path)
        maybe_display(current_image.resize((max(1, new_width // 4), max(1, new_height // 4))))
        print(f"✅ Accepted '{obj_name}' at iteration {k + 1}, saved to {step_path}")

        # Track where this object landed so future SAM passes exclude it
        new_boxes = detect_inserted_object_boxes(current_image, obj_name)
        if new_boxes:
            inserted_boxes.extend(new_boxes)
            
            # Save an intermediate visualization drawing the newly detected object bounding boxes
            box_vis = current_image.copy()
            draw_box = ImageDraw.Draw(box_vis)
            for b in new_boxes:
                draw_box.rectangle(b.tolist(), outline="green", width=4)
            box_vis.save(os.path.join(image_output_dir, f"{image_name}_k{k+1}_{obj_name}_detected_boxes.jpg"))
        else:
            # Fallback: exclude the road region used for this placement
            inserted_boxes.append(road_box)
        inserted_objects.append(obj_name)

    if not inserted_objects:
        print("⚠️ No objects were successfully inserted into this image.")
        return 0

    # Final detectability check ("can you fool them?")
    detection_summary = detectability_check(current_image, inserted_objects)
    print(f"🔎 Detectability check: {detection_summary}")

    final_path = os.path.join(image_output_dir, f"{image_name}_final_verified.jpg")
    current_image.save(final_path)

    with open(os.path.join(image_output_dir, f"{image_name}_summary.json"), "w") as f:
        json.dump(
            {"inserted_objects": inserted_objects, "detectability": detection_summary},
            f,
            indent=2,
        )

    print(f"✅ Saved final verified image: {final_path}")
    return 1


# ==============================
#        MAIN LOOP
# ==============================

if __name__ == "__main__":
    print(f"🚀 Starting batch processing from folder: {INPUT_DIR}")

    image_files = [
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not image_files:
        print("❌ No images found in the input directory.")
        exit()

    counter = 0
    for img_path in image_files:
        result = process_image(img_path, OUTPUT_ROOT)
        if result:
            counter += result
        print(f"\nProcessed so far: {counter}/{len(image_files)}")

    print("\n🎉 All images processed successfully!")