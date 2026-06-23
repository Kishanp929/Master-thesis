import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    SamModel,
    SamProcessor,
)
from diffusers import StableDiffusionXLInpaintPipeline


# ==============================
#        CONFIGURATION
# ==============================

DEVICE = "cuda:4" if torch.cuda.is_available() else "cpu"
print(DEVICE)
# Input/Output directories
INPUT_DIR = "../yolo_dataset/filtered_data/images"          # folder containing input images
OUTPUT_ROOT = "output_images"      # main output folder
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Text labels for detection
TEXT_LABELS = [
    "urban paved road",
    "city street road",
    "asphalt road surface",
]

PROMPT = (
    "realistic several suitcase and Bag on the Indian street scene,"
    "travel suitcases lying and standing on the road,"
    "suitcase and Bags placed naturally on the road, "
    "suitcases casting natural shadows,"
    "Not more than five suitcases , don't alter the road"
    "suitcases blending naturally with the environment, "
    "realistic suitcases, detailed suitcases,"
    "sharp focus, high detail, undistorted"
)

NEGATIVE_PROMPT = (
    "blurry, more than five, too big , too small ,  low quality, cartoon, floating suitcases, distorted, unrealistic lighting, "
    "broken perspective, messy composition, low resolution, artifacts"
)


# PROMPT = (
#     "realistic traffic barriers and barricade staanding on the Indian street scene, "
#     "traffic barriers standing on the road, "
#     "traffic barriers and barricade casting soft natural shadows, "
#     "Not more than five traffic barriers/barricade, don't alter the road, "
#     "traffic barriers blending naturally with the environment, "
#     "realistic textures, detailed barriers , photorealistic traffic barriers, "
#     "sharp focus, realistic lighting, high detail"
# )

# NEGATIVE_PROMPT = (
#     "blurry, more than five, too big, too small, low quality, cartoon, floating objects, distorted, unrealistic lighting, "
#     "broken perspective, messy composition, low resolution, artifacts"
# )




# ==============================
#        MODEL LOADING
# ==============================

print("🔹 Loading GroundingDINO model...")
gdino_model_id = "IDEA-Research/grounding-dino-tiny"
gdino_processor = AutoProcessor.from_pretrained(gdino_model_id)
gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model_id).to(DEVICE)

print("🔹 Loading SAM model...")
sam_model_id = "facebook/sam-vit-huge"
sam_model = SamModel.from_pretrained(sam_model_id).to(DEVICE)
sam_processor = SamProcessor.from_pretrained(sam_model_id)

print("🔹 Loading Stable Diffusion XL Inpainting pipeline...")
pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
).to(DEVICE )



from PIL import Image
import numpy as np

def white_pixel_percentage(mask_image):
    """
    Calculates the percentage of white pixels in a mask image.
    
    Args:
        mask_image (PIL.Image.Image): Input mask image (any mode).
    
    Returns:
        float: Percentage of white pixels.
    """
    # Ensure grayscale
    mask = mask_image.convert('L')
    
    # Convert to NumPy array
    mask_array = np.array(mask)
    
    # Count white pixels (255)
    white_pixels = np.sum(mask_array == 255)
    total_pixels = mask_array.size
    
    # Calculate percentage
    percentage = (white_pixels / total_pixels) * 100
    return percentage






# ==============================
#        PROCESS ONE IMAGE
# ==============================
import os
import numpy as np
import torch
from PIL import Image, ImageDraw
from IPython.display import display

# ==============================
#        PROCESS ONE IMAGE
# ==============================

def process_image(image_path: str, output_root: str):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n🖼️ Processing: {image_name}")



    # Load image
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    display(image.resize((max(1, width // 4), max(1, height // 4 )) ))
    # ---- GroundingDINO Detection ----
    inputs = gdino_processor(images=image, text=TEXT_LABELS, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = gdino_model(**inputs)

    results = gdino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=0.28,
        text_threshold=0.32,
        target_sizes=[image.size[::-1]],
    )
    print( results )
    result = results[0]
    boxes = result["boxes"]
    

    # 🟩 Fix ambiguous tensor check
    if boxes is None or boxes.numel() == 0:
        print("⚠️ No relevant road space detected, skipping...")
        return

    # 🟩 Draw boxes on the image and save
    annotated_img = image.copy()
    draw = ImageDraw.Draw(annotated_img)
    final_boxes = [b.cpu().numpy() for b in boxes]

    for box in final_boxes:
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline="red", width=4)


    # ---- Pick largest box ----
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in final_boxes]
    largest_box = final_boxes[np.argmax(areas)]

    # ---- SAM Segmentation ----
    raw_image = Image.open(image_path).convert("RGB")
    input_boxes = [[[largest_box.tolist()]]]

    sam_inputs = sam_processor(raw_image, input_boxes=input_boxes, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        sam_outputs = sam_model(**sam_inputs)

    masks = sam_processor.image_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"].cpu(),
        sam_inputs["reshaped_input_sizes"].cpu(),
    )

    mask_tensor = masks[0].squeeze(0)[0]
    visual_mask = mask_tensor.cpu().numpy()
    mask_img = Image.fromarray((visual_mask * 255).astype(np.uint8))

    
    
    # ---- Resize to multiples of 8 ----
    new_width = raw_image.size[0] - (raw_image.size[0] % 8)
    new_height = raw_image.size[1] - (raw_image.size[1] % 8)
    raw_image = raw_image.resize((new_width, new_height))
    mask_img = mask_img.resize((new_width, new_height))

    width, height = mask_img.size
    display(mask_img.resize((max(1, width // 5), max(1, height // 5 )) ))
    pr = white_pixel_percentage(mask_img)
    
    if(  pr < 14.5 ):
        print(f"Not enough space to generate objects : {pr}%" )
        return 
    # ---- Inpainting ----
    with torch.no_grad():
        output = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=raw_image,
            mask_image=mask_img,
            guidance_scale=8.5,
            num_inference_steps=100,
            strength=0.9,
            width=new_width,
            height=new_height,
        ).images[0]
        
    # ---- Save Results ----
      # Create per-image folder
    image_output_dir = os.path.join(output_root, image_name)
    os.makedirs(image_output_dir, exist_ok=True)
    
    mask_path = os.path.join(image_output_dir, f"{image_name}_mask.jpg")
    inpaint_path = os.path.join(image_output_dir, f"{image_name}_inpainted.jpg")

    
    gdino_vis_path = os.path.join(image_output_dir, "grounding_dino_boxes.jpg")
    
    # print(f"🟩 Saved GroundingDINO box visualization: {gdino_vis_path}")
    annotated_img.save(gdino_vis_path)
    mask_img.save(mask_path)
    output.save(inpaint_path)

    width, height = output.size

    display(output.resize((max(1, width // 4), max(1, height // 4 )) ))

    print(f"✅ Saved results in: {image_output_dir}")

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
        if result is not None:
            counter += result
            print('\n')
            print( f"Counter : {counter}" )
    
    
    print("\n🎉 All images processed successfully!")
