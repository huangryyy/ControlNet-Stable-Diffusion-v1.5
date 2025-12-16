import torch
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from controlnet_aux import MLSDdetector

def generate_design(input_image_path, mid_image_path, output_image_path, prompt, negative_prompt, epochs=20, controlnet_conditioning_scale=1.0):
    input_image = Image.open(input_image_path)

    # 加载 MLSD 探测器（提取直线）,将草图变成“只有白线的黑底图”
    mlsd = MLSDdetector.from_pretrained("lllyasviel/ControlNet")
    control_image = mlsd(input_image)
    control_image.save(mid_image_path)
    
    # 加载 ControlNet 模型和 Stable Diffusion 管线
    controlnet = ControlNetModel.from_pretrained(
        "./models/controlnet_mlsd", torch_dtype=torch.float16
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "./models/stable_diffusion_v1_5", 
        controlnet=controlnet, 
        torch_dtype=torch.float16
    ).to("cuda")
    
    # 优化调度器（让生成速度更快、质量更高）
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    image = pipe(
        prompt,
        num_inference_steps=epochs,       # 迭代次数
        image=control_image,          # 传入提取出来的线条图
        negative_prompt=negative_prompt,
        controlnet_conditioning_scale=controlnet_conditioning_scale, # 控制强度：1.0表示严格遵循草图
    ).images[0]

    image.save(output_image_path)
    print(f"successfully save {output_image_path}")

if __name__ == '__main__':
    # # 例一：厨房风格
    input_image_path = "./image_input/image_kitchen.jpg"
    mid_image_path = "./image_mid/image_kitchen_line.png"
    output_image_path = "./image_output/image_kitchen_result2.png"
    # 提示词：描述想要的厨房风格
    prompt1 = "Modern minimalist kitchen, marble floor, professional photography, highly detailed, 8k"
    prompt2 = "Vintage aesthetic kitchen, dark hardwood floor, professional photography, highly detailed, 8k"

    # 例二：卧室风格
    # input_image_path = "./image_input/image_bedroom.jpg"
    # mid_image_path = "./image_mid/image_bedroom_line.png"
    # output_image_path = "./image_output/image_bedroom_result2.png"
    # # 提示词：描述想要的卧室风格
    # prompt1 = "Modern minimalist bedroom, marble floor, professional photography, highly detailed, 8k"
    # prompt2 = "Vintage aesthetic bedroom, dark hardwood floor, professional photography, highly detailed, 8k"


    # 负提示词：避免生成低质量或不想要的内容
    negative_prompt = "lowres, cropped, worst quality, low quality, blurry, messy, distorted"
    epochs = 20
    controlnet_conditioning_scale = 1.0

    generate_design(input_image_path, mid_image_path, output_image_path, prompt2, negative_prompt, epochs, controlnet_conditioning_scale)