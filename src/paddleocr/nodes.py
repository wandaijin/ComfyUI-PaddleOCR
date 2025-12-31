from inspect import cleandoc
from paddleocr import PaddleOCR
import cv2
import numpy as np
import torch

def polys_to_mask(polys, height, width, device="cpu"):
    """
    polys: List[np.ndarray], shape=(4,2)
    return: torch.Tensor [1, H, W], float32
    """
    mask_np = np.zeros((height, width), dtype=np.uint8)

    for poly in polys:
        poly = poly.astype(np.int32)
        cv2.fillPoly(mask_np, [poly], 1)

    mask = torch.from_numpy(mask_np).float().unsqueeze(0).to(device)
    return mask

class OcrBox:
    """
    Detect text boxes in image using PaddleOCR
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("preview_image", "mask")
    DESCRIPTION = cleandoc(__doc__)
    FUNCTION = "execute"

    CATEGORY = "image"

    def execute(self, image):
        # -----------------------------
        # 1. OCR 初始化
        # -----------------------------
        ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        # -----------------------------
        # 2. ComfyUI IMAGE → numpy
        # image: torch.Tensor [B, H, W, C], float32, 0~1
        # -----------------------------
        image_np = image.detach().cpu().numpy()[0]   # [H, W, C]
        image_np = (image_np * 255).astype("uint8")

        # 保证 3 通道
        if image_np.ndim == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        elif image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)

        # -----------------------------
        # 3. OCR 预测
        # -----------------------------
        result = ocr.predict(image_np)
        result = result[0]

        output_img = result["doc_preprocessor_res"]["output_img"]
        dt_polys = result["dt_polys"]

        H, W = output_img.shape[:2]

        # -----------------------------
        # 4. 生成 MASK
        # -----------------------------
        mask = polys_to_mask(dt_polys, H, W, device=image.device)

        # -----------------------------
        # 5. 生成可视化 IMAGE
        # -----------------------------
        vis = output_img.copy()

        # paint OCR box (red)
        for poly in dt_polys:
            cv2.polylines(
                vis,
                [poly.astype(np.int32)],
                isClosed=True,
                color=(0, 0, 255),
                thickness=1,
            )

        # mask 区域半透明红色覆盖
        alpha = 0.5
        mask_np = mask[0].cpu().numpy()  # [H, W]
        red_layer = np.zeros_like(vis, dtype=np.float32)
        red_layer[..., 0] = 1.0  # R通道

        vis_float = vis.astype(np.float32) / 255.0
        vis_float[mask_np == 1] = (1 - alpha) * vis_float[mask_np == 1] + alpha * red_layer[mask_np == 1]
        vis = (vis_float * 255).astype(np.uint8)

        # -----------------------------
        # 6. numpy → ComfyUI IMAGE
        # -----------------------------
        vis = torch.from_numpy(vis).unsqueeze(0).float() / 255.0  # [1, H, W, 3]

        # -----------------------------
        # 7. 返回
        # -----------------------------
        return (vis, mask)


# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "OcrBox": OcrBox
}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "OcrBox": "PaddleOCR Box Detection"
}
