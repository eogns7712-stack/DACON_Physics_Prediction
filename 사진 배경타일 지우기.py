import cv2
import numpy as np
import matplotlib.pyplot as plt

def extract_block_mask_color_based(image_path, tolerance=40):
    """
    흰색과 파란색 타일 배경을 제거하고 블록의 마스크를 추출합니다.
    """
    # 1. 이미지 로드 (BGR 포맷)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    
    # 조명에 의한 노이즈를 줄이기 위해 약간의 블러 처리
    blurred_img = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. 배경 타일 색상 범위 지정 (BGR 기준)
    # 2-1. 흰색 타일 범위
    lower_white = np.array([255 - tolerance, 255 - tolerance, 255 - tolerance])
    upper_white = np.array([255, 255, 255])
    mask_white = cv2.inRange(blurred_img, lower_white, upper_white)
    
    # 2-2. 파란색 타일 범위 (RGB: 172, 198, 238 -> BGR: 238, 198, 172)
    b_center, g_center, r_center = 238, 198, 172
    lower_blue = np.array([max(0, b_center - tolerance), 
                           max(0, g_center - tolerance), 
                           max(0, r_center - tolerance)])
    upper_blue = np.array([min(255, b_center + tolerance), 
                           min(255, g_center + tolerance), 
                           min(255, r_center + tolerance)])
    mask_blue = cv2.inRange(blurred_img, lower_blue, upper_blue)

    # 3. 전체 배경 마스크 생성 (흰색 타일 + 파란색 타일)
    bg_mask = cv2.bitwise_or(mask_white, mask_blue)
    
    # 4. 전경(블록) 마스크 생성 (배경 마스크 반전)
    fg_mask = cv2.bitwise_not(bg_mask)
    
    # 5. 그림자 및 타일 경계선 노이즈 제거 (모폴로지 연산)
    # Opening(침식 후 팽창)으로 자잘한 점 노이즈 제거
    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    # Closing(팽창 후 침식)으로 블록 내부의 구멍 메우기
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    
    return fg_mask

# --- 시각화 테스트 용도 ---
def show_mask_result(image_path):
    original = cv2.imread(image_path)
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    
    mask = extract_block_mask_color_based(image_path, tolerance=40)
    
    # 마스크를 씌워 블록만 남긴 이미지 생성
    result = cv2.bitwise_and(original_rgb, original_rgb, mask=mask)
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(original_rgb)
    
    plt.subplot(1, 3, 2)
    plt.title("Extracted Mask")
    plt.imshow(mask, cmap='gray')
    
    plt.subplot(1, 3, 3)
    plt.title("Foreground Only")
    plt.imshow(result)
    plt.show()

# 실제 Kaggle 환경에서 테스트 해보세요!
show_mask_result("/kaggle/input/datasets/adsfqtwyr/project/project/open/train/TRAIN_0001/front.png")