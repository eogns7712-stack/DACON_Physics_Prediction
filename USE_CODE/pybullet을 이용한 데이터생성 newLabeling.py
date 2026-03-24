import pybullet as pb
import pybullet_data
import numpy as np
import cv2
import os
import pandas as pd
import json
import shutil

# ==========================================
# --- 1. 설정 (CFG) ---
# ==========================================
IMG_SIZE = 384
SEED = 42
np.random.seed(SEED)

NUM_SAMPLES = 100  # 1차 목표를 위해 충분한 양 설정
OUTPUT_DIR = os.path.join(os.getcwd(), "newLabel_Dataset")
BLOCK_SIZE = 0.2
BLOCK_MASS = 0.5
THRESHOLD_DIST = 0.015

# ==========================================
# --- 2. 유틸리티 함수 ---
# ==========================================

def setup_directories():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_block(pos, color):
    half_extents = [BLOCK_SIZE/2, BLOCK_SIZE/2, BLOCK_SIZE/2]
    col_shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=half_extents)
    vis_shape = pb.createVisualShape(pb.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    rand_yaw = np.random.uniform(-0.02, 0.02) 
    orn = pb.getQuaternionFromEuler([0, 0, rand_yaw])
    
    block_id = pb.createMultiBody(baseMass=BLOCK_MASS, 
                                  baseCollisionShapeIndex=col_shape, 
                                  baseVisualShapeIndex=vis_shape, 
                                  basePosition=pos,
                                  baseOrientation=orn) # 회전 적용
    pb.changeVisualShape(block_id, -1, specularColor=[1.0, 1.0, 1.0])
    pb.changeDynamics(block_id, -1, lateralFriction=1.0, restitution=0.1) # 마찰력 소폭 하향(기존 1.0)
    return block_id

def render_camera_with_ranges(cam_pos, tgt_pos, fov, width=IMG_SIZE, height=IMG_SIZE):
    view_matrix = pb.computeViewMatrix(cameraEyePosition=cam_pos, cameraTargetPosition=tgt_pos, cameraUpVector=[0, 0, 1])
    proj_matrix = pb.computeProjectionMatrixFOV(fov=fov, aspect=width/height, nearVal=0.1, farVal=100.0)
    
    _, _, rgb, _, _ = pb.getCameraImage(width, height, view_matrix, proj_matrix, renderer=pb.ER_BULLET_HARDWARE_OPENGL)
    
    # uint8 변환 (OpenCV 에러 방지)
    rgb_array = np.array(rgb, dtype=np.uint8).reshape((height, width, 4))
    bgr_array = cv2.cvtColor(rgb_array[:, :, :3], cv2.COLOR_RGB2BGR)
    return bgr_array

def generate_structure_coords(structure_type, block_size):
    """구조별 좌표 생성 로직"""
    coords = []
    margin = 0.011
    # 블록 배치 시 기준이 되는 단위 (블록 크기 + 간격)
    unit = block_size + margin
    
    if structure_type == 'tower':
        h = np.random.randint(8, 15) # 높이를 조금 더 상향
        curr_x, curr_y = 0, 0
        drift_limit = 0.015 # 층마다 어긋날 수 있는 최대치
        
        for z in range(h): 
            # 위로 갈수록 누적되는 오차 추가
            curr_x += np.random.uniform(-drift_limit, drift_limit)
            curr_y += np.random.uniform(-drift_limit, drift_limit)
            coords.append((curr_x, curr_y, z * block_size + block_size/2))
    
    elif structure_type == 'pyramid':
        levels = np.random.randint(4, 8)
        for z in range(levels):
            w = levels - z
            # unit(간격 포함)을 사용하여 층별 오프셋 계산
            off = (levels - w) * unit / 2
            for x in range(w):
                for y in range(w):
                    cx = x * unit + off - (levels * unit / 2)
                    cy = y * unit + off - (levels * unit / 2)
                    cz = z * block_size + (block_size / 2)
                    coords.append((round(cx, 4), round(cy, 4), round(cz, 4)))

    elif structure_type == 'overhang': 
        height = np.random.randint(8, 12)
        lean_factor = np.random.uniform(0.2, 0.4) 
        for z in range(height):
            shift_x = z * (block_size * lean_factor)
            coords.append((shift_x, 0, z * block_size + block_size/2))
            
    elif structure_type == 'wall':
        width = np.random.randint(3, 8)
        height = np.random.randint(8, 14)
        for x in range(width):
            for z in range(height):
                # x축 간격에 unit 적용
                cx = x * unit - (width * unit / 2) + (unit / 2)
                cz = z * block_size + (block_size / 2)
                coords.append((cx, 0, cz))

    elif structure_type == 'grid_tower':
        grid_size = np.random.choice([3, 4])
        height = np.random.randint(8, 12)
        
        for z in range(height):
            for x in range(grid_size):
                for y in range(grid_size):
                    # 간격을 0.001에서 0.002로 아주 살짝 더 벌려 끼임 방지
                    cx = (x * unit) - (grid_size * unit / 2) + (unit / 2)
                    cy = (y * unit) - (grid_size * unit / 2) + (unit / 2)
                    cz = z * block_size + (block_size / 2)
                    coords.append((cx, cy, cz))

    elif structure_type == 'spire': # 스파이어형 스커트 구조
        H_total = np.random.randint(9, 14)
        num_stages = np.random.randint(2, 4)
        widths = [5, 3, 1] if num_stages == 3 else [3, 1]

        if num_stages == 3:
            h1 = np.random.randint(2, 4)
            h2 = np.random.randint(2, 4)
            h3 = H_total - h1 - h2
            stage_heights = [h1, h2, h3]
        else:
            h1 = np.random.randint(3, 5)
            h3 = H_total - h1
            stage_heights = [h1, h3]

        current_layer = 0
        for stage, w in enumerate(widths):
            num_layers = stage_heights[stage]
            # 상단 스파이어 전용 추가 노이즈 판정

            for l in range(num_layers):
                offset = (widths[0] - w) * block_size / 2.0
                for x in range(w):
                    for y in range(w):
                        cx = (x * block_size) + offset - (widths[0] * block_size / 2.0) + (block_size / 2.0)
                        cy = (y * block_size) + offset - (widths[0] * block_size / 2.0) + (block_size / 2.0)
                        
                        # 스파이어 상단부 전용 추가 흔들림 (기존 수치 유지)
                        if w == 1:
                            drift_x = np.random.uniform(-0.03, 0.03)
                            drift_y = np.random.uniform(-0.03, 0.03)
                            cx += drift_x
                            cy += drift_y
                        coords.append((cx, cy, current_layer * block_size + (block_size / 2.0)))
                current_layer += 1
                
    else: 
        for z in range(6): 
            coords.append((np.random.uniform(-0.01, 0.01), 0, z * block_size + block_size/2))
    
    # 미세 노이즈 (생성 시 좌표가 완전히 겹치는 것을 방지)
    # margin보다 작은 노이즈를 주어 간격 효과를 유지합니다.
    noise_level = margin * 0.8
    return [
        (
            c[0] + np.random.uniform(-noise_level, noise_level), 
            c[1] + np.random.uniform(-noise_level, noise_level), 
            c[2]
        ) for c in coords
    ]
    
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
    roll_offset = np.random.uniform(-0.1, 0.1)
    
    view_matrix = pb.computeViewMatrix(
        cameraEyePosition=[cam_x, cam_y, cam_z],
        cameraTargetPosition=[tgt_x, tgt_y, tgt_z],
        cameraUpVector=[roll_offset, 0, 1]
    )
    
    proj_matrix = pb.computeProjectionMatrixFOV(
        fov=fov, aspect=width/height, nearVal=0.1, farVal=100.0
    )
    
    # 광원
    lx = np.random.uniform(4.5, 5.0) * np.random.choice([-1, 1])
    ly = np.random.uniform(5.0, 4.5) * np.random.choice([-1, 1])
    lz = np.random.uniform(15.0, 15.0) 
    light_dir = [lx, ly, lz]

    # [핵심] getCameraImage 옵션 강화
    _, _, rgb, _, _ = pb.getCameraImage(
        width, height, view_matrix, proj_matrix, 
        renderer=pb.ER_BULLET_HARDWARE_OPENGL,
        lightDirection=light_dir,           
        lightColor=[1.0, 1.0, 1.0],         
        lightDistance=30.0,                  # 너무 멀면 그림자가 흐려짐
        lightAmbientCoeff=0.4,              # 환경광을 낮춰야 그림자가 선명해짐
        lightDiffuseCoeff=0.6,              
        shadow=1,                           # 그림자 ON
        flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX # 렌더링 플래그 추가 도움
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

# ==========================================
# --- 3. 샘플 생성 메인 로직 ---
# ==========================================

def generate_sample(sample_idx):
    pb.connect(pb.GUI)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())
    pb.setGravity(0, 0, -9.81)
    pb.loadURDF("plane.urdf")
    
    folder_path = os.path.join(OUTPUT_DIR, f"GEN_{sample_idx:04d}")
    os.makedirs(folder_path, exist_ok=True)
    
    # 구조 생성
    st_types = ['pyramid', 'tower', 'grid_tower', 'overhang', 'wall', 'spire']
    chosen = np.random.choice(st_types)
    positions = generate_structure_coords(chosen, BLOCK_SIZE)
    meta = get_structure_metadata(positions)

    # 블록 배치
    block_ids = [create_block(p, [np.random.rand() for _ in range(3)] + [1.0]) for p in positions]
    for _ in range(30): pb.stepSimulation() # 안정화

    # 블록 배치 직후 실제 좌표 가져오기
    actual_positions = []
    for bid in block_ids:
        pos, _ = pb.getBasePositionAndOrientation(bid)
        actual_positions.append(pos)
    
    # 실제 배치된 좌표를 기반으로 메타데이터 계산
    meta = get_structure_metadata(actual_positions)

    # 3. 이미지 렌더링 및 저장 (영상 녹화 로직 제외)
    # Top View (위에서 수직)
    cam_x_offset = np.random.uniform(0.1, 0.2) * np.random.choice([-1, 1])
    cam_y_offset = np.random.uniform(0.1, 0.2) * np.random.choice([-1, 1])
    
    top_img = render_camera_with_ranges(
        cam_x_range=[cam_x_offset, cam_x_offset], cam_y_range=[cam_y_offset, cam_y_offset], cam_z_range=[4.0, 4.5],
        tgt_x_range=[0.0, 0.0], tgt_y_range=[0.0, 0.0], tgt_z_range=[0.1, 0.2],
        fov_range=[65, 60]
    )
    
    # Front View
    front_img = render_camera_with_ranges(
        cam_x_range=[2.0,2.5], cam_y_range=[-2.0, -2.5], 
        cam_z_range=[2.5, 2.5],
        tgt_x_range=[-0.1, 0.1], tgt_y_range=[-0.1, 0.1], 
        tgt_z_range=[0.0, 0.4],
        fov_range=[75, 60] # 광각 화각
    )

    cv2.imwrite(os.path.join(folder_path, "top.png"), top_img)
    cv2.imwrite(os.path.join(folder_path, "front.png"), front_img)

    initial_positions = {}
    for bid in block_ids:
        pos, _ = pb.getBasePositionAndOrientation(bid)
        initial_positions[bid] = np.array(pos)
    
    # 물리 시뮬레이션 (불안정성 점수 측정)
    for _ in range(240 * 3): pb.stepSimulation()
    
    is_unstable = 0
    max_dist = 0
    for bid in block_ids:
        final_pos, _ = pb.getBasePositionAndOrientation(bid)
        dist = np.linalg.norm(np.array(final_pos) - initial_positions[bid])
        if dist > max_dist: max_dist = dist # 기록용
        
        if dist >= THRESHOLD_DIST: 
            is_unstable = 1
            break # 하나라도 무너지면 검사 중단

    # 라벨링 마무리
    meta.update({
        "sample_id": f"GEN_{sample_idx:04d}",
        "structure_type": chosen,
        "instability_score": round(float(max_dist), 4), # 가장 많이 움직인 거리 저장
        "label": "unstable" if is_unstable == 1 else "stable"
    })
    
    pb.disconnect()
    return meta

# ==========================================
# --- 4. 수정된 메타데이터 계산 (라벨링 간소화) ---
# ==========================================

def get_structure_metadata(block_positions):
    pos_np = np.array(block_positions)
    half = BLOCK_SIZE / 2  # 0.05

    # 1. 층별 인덱스 생성
    z_indices = np.round((pos_np[:, 2] - half) / BLOCK_SIZE).astype(int)
    unique_levels = np.sort(np.unique(z_indices))

    # 2. 0층 가두리 면적 계산 (Bounding Area)
    l0_mask = z_indices == 0
    l0_pos = pos_np[l0_mask]

    if len(l0_pos) > 0:
        min_x = round(float(np.min(l0_pos[:, 0]) - half), 3)
        max_x = round(float(np.max(l0_pos[:, 0]) + half), 3)
        min_y = round(float(np.min(l0_pos[:, 1]) - half), 3)
        max_y = round(float(np.max(l0_pos[:, 1]) + half), 3)
        l0_bounding_area = round((max_x - min_x) * (max_y - min_y), 4)
    else:
        l0_bounding_area = 0.0

    # 3. 층별 블록 분포 (간소화: 숫자 리스트만 추출 가능하도록)
    level_counts = []
    for lv in unique_levels:
        lv_mask = z_indices == lv
        level_counts.append(int(np.sum(lv_mask)))

    return {
        "total_blocks": len(pos_np),
        "max_height": round(float(np.max(pos_np[:, 2]) + half), 2),
        "l0_bounding_area": l0_bounding_area,
        "level_counts": level_counts  # [층별 개수 리스트]
    }

# ==========================================
# --- 5. 수정된 실행 및 데이터 저장 ---
# ==========================================

if __name__ == "__main__":
    setup_directories()
    results = []
    
    for i in range(NUM_SAMPLES):
        print(f"Generating {i+1}/{NUM_SAMPLES}...")
        # generate_sample 내부에서 meta.update 되는 부분도 고려하여 구조 수정
        # (기존 generate_sample 코드 내 meta.update 부분을 아래 순서에 맞게 적용)
        sample_meta = generate_sample(i)
        results.append(sample_meta)
        
    df = pd.DataFrame(results)

    # 요청하신 5가지 핵심 컬럼만 정의
    ordered_columns = [
        "sample_id",            # 1. 식별자
        "structure_type",       # 2. 구조 타입
        "total_blocks",         # 3. 블록 총 개수
        "max_height",           # 4. 최대 높이
        "l0_bounding_area",     # 5. 0층 가두리 면적
        "level_counts",          # 6. 층별 블록 분포
        "label"
    ]

    # 실제 df에서 해당 컬럼만 추출
    final_df = df[[col for col in ordered_columns if col in df.columns]]

    # 저장
    csv_path = os.path.join(OUTPUT_DIR, "physics_labels.csv")
    final_df.to_csv(csv_path, index=False)
    
    print(f"\n✅ 라벨링 수정 및 데이터셋 생성 완료!")
    print(f"📊 최종 컬럼: {list(final_df.columns)}")