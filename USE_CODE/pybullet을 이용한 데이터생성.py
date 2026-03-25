import pybullet as pb
import pybullet_data
import numpy as np
import cv2
import os
import pandas as pd
import time

# ==========================================
# --- 1. 딥러닝 모델 연동 설정 (CFG 반영) ---
# ==========================================
IMG_SIZE = 224       # ResNet 모델 입력 사이즈에 맞춰 렌더링 해상도 고정
SEED = 3            # 랜덤 시드 고정 (생성되는 블록 형태와 노이즈 재현성 확보)

# 시드 고정 적용 (numpy의 랜덤성을 고정하여 항상 일정한 패턴이 나오게 함)
np.random.seed(SEED) 

# ==========================================
# --- 2. 데이터 양산 설정 ---
# ==========================================
# BATCH_SIZE가 32이므로, 모델이 제대로 학습하려면 최소 1,000개 이상의 데이터가 필요합니다.
# (처음에는 10~20개로 정상 생성되는지 확인 후, 1000~5000개로 늘려서 밤새 돌려두세요!)
NUM_SAMPLES = 5000
OUTPUT_DIR = "C:/Users/PC/Desktop/Generate/"

# ==========================================
# --- 3. 물리 시뮬레이션 규칙 (대회 기준 고정) ---
# ==========================================
BLOCK_SIZE = 0.1       # 블록 한 변의 길이 (단위: 미터, 5cm)
BLOCK_MASS = 0.1        # 블록 무게 (kg)
THRESHOLD_DIST = 0.015  # 불안정 판정 기준 (1.5cm 누적 이동)

def setup_directories():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for i in range(NUM_SAMPLES):
        os.makedirs(os.path.join(OUTPUT_DIR, f"GEN_{i:04d}"), exist_ok=True)

def create_block(pos, color):
    half_extents = [BLOCK_SIZE/2, BLOCK_SIZE/2, BLOCK_SIZE/2]
    col_shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=half_extents)
    vis_shape = pb.createVisualShape(pb.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    
    block_id = pb.createMultiBody(baseMass=BLOCK_MASS, 
                                  baseCollisionShapeIndex=col_shape, 
                                  baseVisualShapeIndex=vis_shape, 
                                  basePosition=pos)
    pb.changeDynamics(block_id, -1, lateralFriction=0.8, restitution=0.2)
    return block_id

def render_camera_with_ranges(cam_x_range, cam_y_range, cam_z_range,
                              tgt_x_range, tgt_y_range, tgt_z_range,
                              fov_range, width=224, height=224):
    """지정된 [최소값, 최대값] 범위 내에서 무작위로 카메라 파라미터를 하나 뽑아 렌더링합니다."""
    
    # 1. 카메라 위치 (X, Y, Z 범위)
    cam_x = np.random.uniform(cam_x_range[0], cam_x_range[1])
    cam_y = np.random.uniform(cam_y_range[0], cam_y_range[1])
    cam_z = np.random.uniform(cam_z_range[0], cam_z_range[1])
    
    # 2. 타겟 위치 (카메라가 바라보는 중심점)
    tgt_x = np.random.uniform(tgt_x_range[0], tgt_x_range[1])
    tgt_y = np.random.uniform(tgt_y_range[0], tgt_y_range[1])
    tgt_z = np.random.uniform(tgt_z_range[0], tgt_z_range[1])
    
    # 3. 화각 (FOV 범위)
    fov = np.random.uniform(fov_range[0], fov_range[1])
    
    view_matrix = pb.computeViewMatrix(
        cameraEyePosition=[cam_x, cam_y, cam_z],
        cameraTargetPosition=[tgt_x, tgt_y, tgt_z],
        cameraUpVector=[0, 0, 1]
    )
    
    proj_matrix = pb.computeProjectionMatrixFOV(
        fov=fov, aspect=width/height, nearVal=0.1, farVal=100.0
    )
    
   # 광원
    light_dir = [np.random.uniform(-1, 1), np.random.uniform(-1, 1), np.random.uniform(0.5, 2)]
    
    _, _, rgb, _, _ = pb.getCameraImage(
        width, height, view_matrix, proj_matrix, 
        renderer=pb.ER_BULLET_HARDWARE_OPENGL,
        lightDirection=light_dir,           
        lightColor=[1.0, 1.0, 1.0],         
        lightDistance=np.random.uniform(1, 3), 
        lightAmbientCoeff=np.random.uniform(0.4, 0.6), 
        lightDiffuseCoeff=np.random.uniform(0.6, 0.9), 
        shadow=1 
    )
    
    # 1. 리스트 형태인 rgb를 numpy 배열로 변환
    rgb_array = np.array(rgb, dtype=np.uint8) 
    
    # 2. (height, width, 4) 모양으로 재배열
    rgb_array = np.reshape(rgb_array, (height, width, 4))
    
    # 3. RGBA에서 RGB만 추출 (마지막 채널 제외)
    rgb_only = rgb_array[:, :, :3]
    
    # 4. RGB를 BGR로 변환 (OpenCV 저장용)
    bgr_array = cv2.cvtColor(rgb_only, cv2.COLOR_RGB2BGR)
    
    return bgr_array

def generate_structure_coords(structure_type, block_size):
    coords = []
    
    # 1. 각 구조별 기본 좌표 계산 (기존 로직 및 수치 100% 유지)
    if structure_type == 'pyramid': # 튼튼한 구조 (Stable 유도)
        levels = np.random.randint(3, 7)
        for z_level in range(levels):
            width = levels - z_level
            offset = (levels - width) * block_size / 2
            for x in range(width):
                for y in range(width):
                    cx = (x * block_size) + offset - (levels * block_size / 2)
                    cy = (y * block_size) + offset - (levels * block_size / 2)
                    cz = z_level * block_size + (block_size / 2)
                    coords.append((cx, cy, cz))

    elif structure_type == 'spire':
        # 1. 전체 높이 및 단계 설정 (BLOCK_Z 기준)
        H_total = np.random.randint(8, 14)
        num_stages = np.random.randint(2, 4)
        # 단계별 너비 (5x5 -> 3x3 -> 1x1 또는 3x3 -> 1x1)
        widths = [5, 3, 1] if num_stages == 3 else [3, 1]

        # 2. 단계별 층수 분배
        if num_stages == 3:
            h1 = np.random.randint(2, 4)
            h2 = np.random.randint(2, 4)
            h3 = max(1, H_total - h1 - h2) # 최소 1층 보장
            stage_heights = [h1, h2, h3]
        else:
            h1 = np.random.randint(3, 6)
            h3 = max(1, H_total - h1)
            stage_heights = [h1, h3]

        current_layer = 0
        for stage, w in enumerate(widths):
            num_layers = stage_heights[stage]
            # 상단 1x1 스파이어인지 확인 (흔들림 노이즈용)
            is_top_spire = (w == 1)

            for l in range(num_layers):
                # 너비 차이에 따른 오프셋 계산 (전체 중심을 0,0으로 맞춤)
                # widths[0]는 가장 밑단(가장 넓은 층)의 너비
                for x in range(w):
                    for y in range(w):
                        # (x - (w-1)/2)를 통해 해당 층의 로컬 중심을 0으로 만든 뒤 배치
                        cx = (x - (w - 1) / 2.0) * unit_w
                        cy = (y - (w - 1) / 2.0) * unit_w
                        cz = current_layer * unit_h + (BLOCK_Z / 2.0)
                        
                        # 상단 1x1 부분에만 추가적인 미세 흔들림 부여 (물리적 현실감)
                        if is_top_spire and H_total > 10:
                            cx += np.random.uniform(-0.015, 0.015)
                            cy += np.random.uniform(-0.015, 0.015)

                        coords.append((cx, cy, cz))
                current_layer += 1
                    
    elif structure_type == 'tower': # 일자형 탑
        height = np.random.randint(5, 15)
        for z in range(height):
            # 타워 높이에 따른 누적 노이즈
            noise_x = np.random.uniform(-0.002, 0.002) * z 
            noise_y = np.random.uniform(-0.002, 0.002) * z
            coords.append((noise_x, noise_y, z * block_size + (block_size / 2)))
            
    elif structure_type == 'overhang': # 기울어진 구조
        height = np.random.randint(4, 14)
        for z in range(height):
            shift_x = z * (block_size * 0.35) 
            coords.append((shift_x, 0, z * block_size + (block_size / 2)))
            
    elif structure_type == 'wall': # 얇은 벽 구조 
        width = np.random.randint(3, 8)
        height = np.random.randint(3, 13)
        for x in range(width):
            for z in range(height):
                cx = x * block_size - (width * block_size / 2)
                cz = z * block_size + (block_size / 2)
                coords.append((cx, 0, cz))

    elif structure_type == 'grid_tower':
        # 1x1, 2x2, 3x3 중 무작위 선택
        grid_size = np.random.choice([3, 4])
        # 높이는 5층에서 10층 사이
        height = np.random.randint(5, 11)
        
        for z in range(height):
            for x in range(grid_size):
                for y in range(grid_size):
                    # 중앙 정렬을 위한 오프셋 계산
                    cx = (x * block_size) - (grid_size * block_size / 2) + (block_size / 2)
                    cy = (y * block_size) - (grid_size * block_size / 2) + (block_size / 2)
                    cz = z * block_size + (block_size / 2)
                    
                    # 층이 올라갈수록 미세하게 흔들리는 누적 노이즈 추가
                    cx += np.random.uniform(-0.004, 0.004) * z
                    cy += np.random.uniform(-0.004, 0.004) * z
                    coords.append((cx, cy, cz))
                    
    # 2. ✨ [핵심 공통 처리] 모든 블록에 미세한 개별 노이즈 추가
    # 블록의 원래 위치에서 x, y 방향으로 최대 ±2.5mm 이내의 무작위 오차를 줍니다.
    noisy_coords = []
    for cx, cy, cz in coords:
        # 공통 미세 노이즈 수치: ±0.01 (2mm)
        common_noise_x = np.random.uniform(-0.002, 0.002)
        common_noise_y = np.random.uniform(-0.002, 0.002)
        
        noisy_coords.append((cx + common_noise_x, cy + common_noise_y, cz))
        
    return noisy_coords

def generate_sample(sample_idx):
    # 1. 시뮬레이션 환경 연결 (GUI 없이 빠르게 연산하는 DIRECT 모드)
    pb.connect(pb.DIRECT)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())
    pb.setGravity(0, 0, -9.81)
    
    plane_id = pb.loadURDF("plane.urdf")
    pb.changeDynamics(plane_id, -1, lateralFriction=1.0) 

    folder_path = os.path.join(OUTPUT_DIR, f"GEN_{sample_idx:04d}")
    
    # 2. 구조 생성 및 블록 배치
    structure_types = ['pyramid', 'tower', 'overhang', 'wall', 'spire', 'grid_tower']
    chosen_type = np.random.choice(structure_types)
    block_positions = generate_structure_coords(chosen_type, BLOCK_SIZE)
    
    block_ids = []
    for pos in block_positions:
        color = [np.random.rand(), np.random.rand(), np.random.rand(), 1.0]
        block_ids.append(create_block(pos, color))
        
    # 블록 배치 직후 미세 진동을 잡기 위한 짧은 스텝
    for _ in range(10): 
        pb.stepSimulation()

    # 3. 이미지 렌더링 및 저장 (영상 녹화 로직 제외)
    # Top View (위에서 수직)
    top_img = render_camera_with_ranges(
        cam_x_range=[-0.1, 0.1], cam_y_range=[-0.1, 0.1], cam_z_range=[2.0, 2.5],
        tgt_x_range=[-0.05, 0.05], tgt_y_range=[-0.05, 0.05], tgt_z_range=[0.0, 0.0],
        fov_range=[70, 75]
    )
    
    # Front View (화각 60~130도 및 높이 범위 반영)
    front_img = render_camera_with_ranges(
        cam_x_range=[0.6, 0.9], cam_y_range=[-0.9, -0.6], 
        cam_z_range=[0.6, 1.3],
        tgt_x_range=[-0.05, 0.05], tgt_y_range=[-0.05, 0.05], 
        tgt_z_range=[0.0, 0.3],
        fov_range=[60, 130] # 👈 요청하신 광각 화각 유지
    )

    cv2.imwrite(os.path.join(folder_path, "top.png"), top_img)
    cv2.imwrite(os.path.join(folder_path, "front.png"), front_img)

    # 4. 초기 위치 기록 (결과 판정용)
    initial_positions = {bid: np.array(pb.getBasePositionAndOrientation(bid)[0]) for bid in block_ids}

    # 5. 순수 물리 시뮬레이션 수행
    # 영상 렌더링을 하지 않으므로 매우 빠르게 진행됩니다.
    for _ in range(240 * 10):
        pb.stepSimulation()

    # 6. 안정성 검사 (1.5cm 이상 이동 시 unstable)
    is_unstable = 0
    for bid in block_ids:
        final_pos, _ = pb.getBasePositionAndOrientation(bid)
        dist = np.linalg.norm(np.array(final_pos) - initial_positions[bid])
        
        if dist >= THRESHOLD_DIST: 
            is_unstable = 1
            break 

    label_str = "unstable" if is_unstable == 1 else "stable"
    
    pb.disconnect()
    return f"GEN_{sample_idx:04d}", label_str, chosen_type

if __name__ == "__main__":
    setup_directories()
    results = []
    print(f"🚀 {NUM_SAMPLES}개의 데이터 생성을 시작합니다...")
    
    for i in range(NUM_SAMPLES):
        sample_id, label, s_type = generate_sample(i)
        results.append({"id": sample_id, "label": label})
        print(f"[{i+1:02d}/{NUM_SAMPLES}] 구조: {s_type:<10} => 결과: {label}")
        if (i+1) % 5 == 0:
            print(f"[{i+1}/{NUM_SAMPLES}] 생성 완료...")
            
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTPUT_DIR, "generated_labels.csv"), index=False)
    
    # 생성된 라벨의 비율 요약 출력
    print("\n✅ 생성 완료! 라벨 분포 요약:")
    print(df['label'].value_counts())