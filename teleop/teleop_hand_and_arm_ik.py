import numpy as np
import time
import argparse
import cv2
from multiprocessing import shared_memory, Value, Array, Lock
import threading
import logging_mp
logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)
from utils.ik_related import *
from scipy.spatial.transform import Rotation as R

import os 
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

LOG_FILE_PATH = "../pos_record/H1.txt"


from televuer import TeleVuerWrapper
from teleop.robot_control.robot_arm import G1_29_ArmController, G1_23_ArmController, H1_ArmController
from teleop.robot_control.robot_arm_g1_waist_yaw_ik import G1_29_ArmController as G1_29_ArmController_WaistYaw
from teleop.robot_control.robot_arm_g1_waist_yaw_ik import H1_2_ArmController 
from teleop.robot_control.robot_arm_ik import G1_29_ArmIK, G1_23_ArmIK, H1_2_ArmIK, H1_ArmIK
# from teleop.robot_control.robot_arm_ik_improved import G1_29_ArmIK_Improved as G1_29_ArmIK_Improved
from teleop.robot_control.robot_arm_ik_improved_ik import G1_29_ArmIK_Improved as G1_29_ArmIK_Improved, H1_2_ArmIK_Improved
from teleop.robot_control.robot_hand_unitree import Dex3_1_Controller, Dex1_1_Gripper_Controller
from teleop.robot_control.robot_hand_inspire import Inspire_Controller
from teleop.robot_control.robot_hand_inspire_FTP import Inspire_Controller as Inspire_ControllerFTP
from teleop.robot_control.robot_hand_brainco import Brainco_Controller
from teleop.image_server.image_client import ImageClient
from teleop.utils.episode_writer import EpisodeWriter
from sshkeyboard import listen_keyboard, stop_listening
from copy import deepcopy

# import debugpy
# debugpy.listen(5678)  # 5678 is port
# print("Waiting for debugger attach")
# debugpy.wait_for_client()
# debugpy.breakpoint()
# print('break on this line')

# for simulation
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
def publish_reset_category(category: int,publisher): # Scene Reset signal
    msg = String_(data=str(category))
    publisher.Write(msg)
    logger_mp.info(f"published reset category: {category}")

# state transition
start_signal = False
start_signal = False

running = True
should_toggle_recording = False
is_recording = False

# waist yaw control signals - old discrete rotation (deprecated)
waist_yaw_left_signal = False
waist_yaw_right_signal = False

# waist yaw pedal control signals - new continuous rotation
waist_yaw_pedal_left_pressed = False   # a key (left pedal)
waist_yaw_pedal_right_pressed = False  # b key (right pedal)
waist_yaw_return_home_signal = False   # i key (return to center)

# motion control signals for hand mode (using arrow keys)
motion_forward = False
motion_backward = False
motion_left = False
motion_right = False
motion_turn_left = False
motion_turn_right = False
waist_time = time.time()

# left_arm_pose = np.array([[ 0.28822,  0.06887,  0.95508,  0.02339],
#        [ 0.14524,  0.98273, -0.11469,  0.20339],
#        [-0.94649,  0.17177,  0.27324, -0.11301],
#        [ 0.     ,  0.     ,  0.     ,  1.     ]])

# right_arm_pose = np.array([[ 0.28487, -0.07397,  0.95571,  0.02474],
#        [-0.14768,  0.98173,  0.12001, -0.20368],
#        [-0.94712, -0.17533,  0.26874, -0.11301],
#        [ 0.     ,  0.     ,  0.     ,  1.     ]])
left_arm_pose = None
right_arm_pose = None



trajectory = []
last_motion = None

current_arm_pos = [np.zeros((4,4)), np.zeros((4,4))]
key_press_time = time.time()

# Sequence control variables
sequence_step = 0
is_performing_sequence = False

def pop_trajectory_entry():
    global trajectory, last_motion

    if last_motion is None:
        last_motion = current_arm_pos

    if trajectory:
        last_motion = trajectory.pop(0)
        return last_motion
    else:
        return last_motion



#G1
# TRAJECTORY_SEQUENCE = [
#     {'pose_idx': 0},                       
#     {'pose_idx': 1},
#     {'pose_idx': 2}, 
#     {'pose_idx': 3},                       
#     {'pose_idx': 4},                       
#     {'pose_idx': 5,'waist_yaw': -100},
#     # {'pose_idx': 4},
#     # {'pose_idx': 3},    
#     {'pose_idx': 6},    
#     {'pose_idx': 7},                       
#     {'pose_idx': 8},                       
#     {'pose_idx': 8, 'waist_yaw': 0},                       
#     {'pose_idx': 0}                    

#     # {'pose_idx': 2},                       
#     # {'pose_idx': 1},                       
#     # {'pose_idx': 0},       
#     # {'pose_idx': 0, 'waist_yaw': 0},       
# ]

TRAJECTORY_SEQUENCE = [
    {'pose_idx': 0},                       
    {'pose_idx': 1},
    {'pose_idx': 2},       
    {'pose_idx': 3}       
]

def perform_trajectory(arm_ctrl):
    global last_motion, trajectory, entries, should_toggle_recording
    global sequence_step, is_performing_sequence, waist_yaw_pedal_left_pressed, waist_time

    entries = read_arm_poses_from_log(LOG_FILE_PATH)
    entries_idx = 0

    if last_motion is None:
        last_motion = current_arm_pos
        
    # If we are performing a sequence and the current trajectory is finished (empty)
    if time.time() - waist_time > 2:
        
        if is_performing_sequence and not trajectory:
            print(f"Sequence Step: {sequence_step}")
            if sequence_step == 0:
                should_toggle_recording = True

            if sequence_step < len(TRAJECTORY_SEQUENCE):
                step_data = TRAJECTORY_SEQUENCE[sequence_step]
                pose_idx = step_data['pose_idx']
                
                # Handle Waist Yaw
                if 'waist_yaw' in step_data:
                    yaw_angle = step_data['waist_yaw']
                    arm_ctrl.set_waist_yaw_angle(yaw_angle, 2)
                    logger_mp.info(f"Sequence: Waist yaw set to {yaw_angle}")
                    waist_time = time.time()

                # Move to Pose
                next_pose_entry = entries[pose_idx]
                left, right = next_pose_entry['left_pose'], next_pose_entry['right_pose']
                trajectory = linear_pose_interpolation(last_motion, [left, right], next_pose_entry['time'])
                
                sequence_step += 1

            else:
                # Sequence Finished
                print("Sequence Completed")
                is_performing_sequence = False
                sequence_step = 0
                logger_mp.info("Sequence finished.")
                should_toggle_recording = True
        
    
def on_press(key):
    global running, start_signal, should_toggle_recording, entries
    global waist_yaw_pedal_left_pressed, waist_yaw_pedal_right_pressed, waist_yaw_return_home_signal
    global motion_forward, motion_backward, motion_left, motion_right, motion_turn_left, motion_turn_right
    global right_arm_pose, left_arm_pose, key_press_time, current_arm_pos, trajectory, entries_idx
    global is_performing_sequence, sequence_step, last_motion

    entries = read_arm_poses_from_log(LOG_FILE_PATH)
    entries_idx = 0
    
    if key == 'r':
        start_signal = True
        logger_mp.info("Program start signal received. " + str(key))
    elif key == 'q' and start_signal == True:
        stop_listening()
        running = False
    elif key == 'c' or key == 's':  # Recording keys (c for pedal, s for keyboard)
        if start_signal:
            should_toggle_recording = True
        elif not start_signal:
            start_signal = True
            logger_mp.info("Program start signal received. " + str(key))
    # Pedal controls for waist yaw
    elif key == 'a' and start_signal == True:  # Left pedal - start continuous left rotation
        waist_yaw_pedal_left_pressed = True
        logger_mp.info("Waist yaw left pedal pressed (continuous rotation started)")
    elif key == 'b' and start_signal == True:  # Right pedal - start continuous right rotation
        waist_yaw_pedal_right_pressed = True
        logger_mp.info("Waist yaw right pedal pressed (continuous rotation started)")
    elif key == 'i' and start_signal == True:  # Return to center position
        waist_yaw_return_home_signal = True
        logger_mp.info("Waist yaw return to center signal received")
    # Motion control keys for hand mode (arrow keys and u/o)
    # elif key == 'up' and start_signal == True:
    #     motion_forward = True
    #     logger_mp.info("Motion forward signal received. " + str(key))
    # elif key == 'down' and start_signal == True:
    #     motion_backward = True
    #     logger_mp.info("Motion backward signal received. " + str(key))
    # elif key == 'left' and start_signal == True:
    #     motion_left = True
    #     logger_mp.info("Motion left signal received. " + str(key))
    # elif key == 'right' and start_signal == True:
    #     motion_right = True
    #     logger_mp.info("Motion right signal received. " + str(key))
    elif key == 'u' and start_signal == True:
        motion_turn_left = True
        logger_mp.info("Motion turn left signal received. " + str(key))
    elif key == 'o' and start_signal == True:
        motion_turn_right = True
        logger_mp.info("Motion turn right signal received. " + str(key))

    elif key == 'up' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            next_motion = deepcopy(last_motion)
            # next_motion[0][2,3] += 0.02  # Move up along z-axis
            next_motion[1][2,3] += 0.05  # Move up along z-axis
            trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
            last_motion = next_motion
            print(next_motion)
    elif key == 'down' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            next_motion = deepcopy(last_motion)
            # next_motion[0][2,3] -= 0.02  # Move up along z-axis
            next_motion[1][2,3] -= 0.05  # Move up along z-axis
            trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
            last_motion = next_motion
            print(next_motion)
    # elif key == 'left' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         next_motion = deepcopy(last_motion)
    #         # next_motion[0][1,3] -= 0.02  # Move up along z-axis
    #         next_motion[1][1,3] -= 0.02  # Move up along z-axis
    #         trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
    #         print(last_motion)
    # elif key == 'right' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         next_motion = deepcopy(last_motion)
    #         # next_motion[0][1,3] += 0.02  # Move up along z-axis
    #         next_motion[1][1,3] += 0.02  # Move up along z-axis
    #         trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
    #         print(last_motion)

    elif key == 'n' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            next_motion = deepcopy(last_motion)
            # next_motion[0][0,3] += 0.02  # Move up along z-axis
            next_motion[1][0,3] += 0.05  # Move up along z-axis
            trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
            last_motion = next_motion
            print(next_motion)
    elif key == 'm' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            next_motion = deepcopy(last_motion)
            # next_motion[0][0,3] -= 0.02  # Move up along z-axis
            next_motion[1][0,3] -= 0.05  # Move up along z-axis
            trajectory = linear_pose_interpolation(last_motion, next_motion, 50)
            last_motion = next_motion
            print(next_motion)



    # elif key == 'up' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         r_inc = R.from_euler('x', 5, degrees=True)
    #         T_increment = np.eye(4)
    #         T_increment[:3, :3] = r_inc.as_matrix()
    #         trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
    #         print(last_motion)
    # elif key == 'down' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         r_inc = R.from_euler('x', -5, degrees=True)
    #         T_increment = np.eye(4)
    #         T_increment[:3, :3] = r_inc.as_matrix()
    #         trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
    #         print(last_motion)
    elif key == 'left' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            r_inc = R.from_euler('y', 5, degrees=True)
            T_increment = np.eye(4)
            T_increment[:3, :3] = r_inc.as_matrix()
            trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
            print(last_motion)
    elif key == 'right' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            r_inc = R.from_euler('y', -5, degrees=True)
            T_increment = np.eye(4)
            T_increment[:3, :3] = r_inc.as_matrix()
            trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
            print(last_motion)
    # elif key == 'n' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         r_inc = R.from_euler('z', 5, degrees=True)
    #         T_increment = np.eye(4)
    #         T_increment[:3, :3] = r_inc.as_matrix()
    #         trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
    #         print(last_motion)
    # elif key == 'm' and start_signal == True:
    #     if time.time() - key_press_time >= 0.5:
    #         r_inc = R.from_euler('z', -5, degrees=True)
    #         T_increment = np.eye(4)
    #         T_increment[:3, :3] = r_inc.as_matrix()
    #         trajectory = linear_pose_interpolation(last_motion, [last_motion[0],last_motion[1] @ T_increment], 10)
    #         print(last_motion)


    elif key == 'p' and start_signal == True:
        if time.time() - key_press_time >= 0.5:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            left_pose, right_pose = current_arm_pos[0], current_arm_pos[1]

            try:
                with open(LOG_FILE_PATH, 'a') as f:
                    f.write("\n")
                    f.write("=" * 40 + "\n")
                    f.write(f"Timestamp: {timestamp}\n")
                    f.write("=" * 40 + "\n\n")

                    f.write("[Left Arm Pose (4x4)]\n")
                    # Use np.array2string for clean, readable matrix formatting
                    left_pose_str = np.array2string(left_pose, 
                                                    formatter={'float': lambda x: f"{x:.5f}"})
                    f.write(left_pose_str + "\n\n")
                    
                    f.write("[Right Arm Pose (4x4)]\n")
                    right_pose_str = np.array2string(right_pose,
                                                    formatter={'float': lambda x: f"{x:.5f}"})
                    f.write(right_pose_str + "\n")
                    
                    f.write("[time]\n")
                    f.write("100\n")

                print(f"✅ Successfully logged arm pose data to {LOG_FILE_PATH}")
                trajectory = linear_pose_interpolation(last_motion, last_motion, 10)
            
            except IOError as e:
                print(f"❌ Error writing to file {LOG_FILE_PATH}: {e}")

    elif key == 'space' and start_signal == True:
        # Start the automatic sequence
        logger_mp.info("Starting automatic sequence (1->2->3->4+Waist->5)")
        is_performing_sequence = True
        sequence_step = 0
        trajectory = [] 
    
    elif key == '0' or key == '1' or key == '2' or key == '3' or key == '4' or key == '5' or key == '6' or key == '7' or key == '8' or key == '9':
        sim_time = time.time()
        trajectory_time = 200 if key == '2' else 200
        if sim_time - key_press_time >= 2:
            if not entries:
                # In a real app, you might reload the file here, but for this simulation,
                # we assume we only load once.
                print("Queue empty, skipping file reload in simulation.")
                
            if entries:
                try:
                    next_pose_entry = entries[int(key)]
                    left, right = next_pose_entry['left_pose'], next_pose_entry['right_pose']
                    trajectory = linear_pose_interpolation(last_motion, [left,right], next_pose_entry['time'])
                except IndexError:
                    print("Invalid key pressed. Please enter a valid number.")
                
                print(f"Remaining poses in queue: {len(entries)}")
            else:
                print("Pose queue is empty. End of playback.")

    else:
        logger_mp.info(f"{key} was pressed, but no action is defined for this key.")
    

def on_release(key):
    global waist_yaw_pedal_left_pressed, waist_yaw_pedal_right_pressed
    
    # Stop continuous rotation when pedal is released
    if key == 'a':  # Left pedal released
        if waist_yaw_pedal_left_pressed:
            waist_yaw_pedal_left_pressed = False
            logger_mp.info("Waist yaw left pedal released (continuous rotation stopped)")
    elif key == 'b':  # Right pedal released
        if waist_yaw_pedal_right_pressed:
            waist_yaw_pedal_right_pressed = False
            logger_mp.info("Waist yaw right pedal released (continuous rotation stopped)")

listen_keyboard_thread = threading.Thread(target=listen_keyboard, kwargs={"on_press": on_press, "on_release": on_release, "until": None, "sequential": False,}, daemon=True)
listen_keyboard_thread.start()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_dir', type = str, default = './utils/data', help = 'path to save data')
    parser.add_argument('--frequency', type = float, default = 30.0, help = 'save data\'s frequency')

    # basic control parameters
    parser.add_argument('--xr_mode', type=str, choices=['hand', 'controller','auto'], default='auto', help='Select XR device tracking source')
    parser.add_argument('--arm', type=str, choices=['G1_29', 'G1_23', 'H1_2', 'H1'], default='G1_29', help='Select arm controller')
    parser.add_argument('--ee', type=str, choices=['dex1', 'dex3', 'inspire1', 'brainco', 'inspire2', ''], default='', help='Select end effector controller')
    # mode flags
    parser.add_argument('--record', action = 'store_true', help = 'Enable data recording')
    parser.set_defaults(record=False)
    parser.add_argument('--motion', action = 'store_true', help = 'Enable motion control mode')
    parser.add_argument('--headless', action='store_true', help='Enable headless mode (no display)')
    parser.set_defaults(headless=True)
    parser.add_argument('--sim', action = 'store_true', help = 'Enable isaac simulation mode')

    parser.add_argument('--left_fix', dest='left_fix', action='store_true', help='Fix left arm')
    parser.add_argument('--no_left_fix', dest='left_fix', action='store_false', help='Do not fix left arm')
    parser.set_defaults(left_fix=False)

    args = parser.parse_args()
    logger_mp.info(f"args: {args}")

    CAMERA_HEIGHT = 480          # 카메라의 높이 (모든 카메라 동일)
    HEAD_RGB_SINGLE_WIDTH = 858  # Head 카메라의 단일 RGB 이미지 폭 (Zed = 858, Realsense = 640)
    WRIST_IMG_WIDTH = 0        # Wrist 카메라의 RGB 및 Depth 이미지 각각의 폭 (Realsense = 640)
    # 이미지 파싱 로직에 사용될 상수 정의
    BINOCULAR = True # 쌍안 카메라 사용 여부 (ZED 스테레오 카메라 or OpenCV 쌍안 카메라)
    WRIST = False     # Wrist 카메라가 존재하는지 여부

    # image client: img_config should be the same as the configuration in image_server.py (of Robot's development computing unit)
    if args.sim:
        img_config = {
            "head_enable_depth": True,  # Head 카메라의 Depth 활성화 여부
            "fps": 30,
            "head_camera_type": "zed",
            "head_camera_image_shape": [CAMERA_HEIGHT, HEAD_RGB_SINGLE_WIDTH],  # 단일 head 이미지 해상도 (폭은 나중에 계산)
            "head_camera_id_numbers": [0],
            "wrist_camera_type": "realsense",
            "wrist_camera_image_shape": [CAMERA_HEIGHT, WRIST_IMG_WIDTH],  # 단일 wrist 이미지 해상도
            "wrist_camera_id_numbers": ["336222300294", "218622272884"],  # 손목 카메라 ID 목록 (추가 가능)
            "wrist_enable_depth_flags": [False, False],  # 각 손목 카메라별 Depth 활성화 여부
            "debug": False
        }
    else:
        img_config = {
        "_comment_camera_type": "opencv or realsense or zed",
        "_comment_camera_image_shape": "480, 1716 for Zed Camera. 480, 1280 for Binocular Camera. All other cameras are 480, 640",
        "_comment_camera_id_numbers": "/dev/video_zed_mini for zed camera. Right Wrist = 218622272884. Front = 336222300294. Left Wrist = 218622271781. D435I = 939622071473",
        "head_enable_depth": True, # Head 카메라의 Depth 활성화 여부
        "fps": 30,
        "head_camera_type": "zed",
        "head_camera_image_shape": [CAMERA_HEIGHT, HEAD_RGB_SINGLE_WIDTH], # 단일 head 이미지 해상도 (폭은 나중에 계산)
        "head_camera_id_numbers": [0],
        # "wrist_camera_type": "realsense",
        # "wrist_camera_image_shape": [CAMERA_HEIGHT, WRIST_IMG_WIDTH], # 단일 wrist 이미지 해상도
        # # "wrist_camera_id_numbers": ["336222300294", "218622272884"], # 손목 카메라 ID 목록 (추가 가능)
        # # "wrist_camera_id_numbers": ["336222300294"], # only 복부 카메라 ID 목록 (추가 가능)
        # "wrist_camera_id_numbers": ["939622071473", "218622272884"], # 손목 카메라 ID 목록 (추가 가능)
        # # "wrist_camera_id_numbers": ["939622071473", "336222300294", "218622272884"], # 손목 카메라 ID 목록 (추가 가능)
        # "wrist_enable_depth_flags": [False], # 각 손목 카메라별 Depth 활성화 여부

        "wrist_camera_type": "",
        "wrist_camera_image_shape": [0, 0], # 단일 wrist 이미지 해상도
        # "wrist_camera_id_numbers": ["336222300294", "218622272884"], # 손목 카메라 ID 목록 (추가 가능)
        # "wrist_camera_id_numbers": ["336222300294"], # only 복부 카메라 ID 목록 (추가 가능)
        "wrist_camera_id_numbers": [""], # 손목 카메라 ID 목록 (추가 가능)
        # "wrist_camera_id_numbers": ["939622071473", "336222300294", "218622272884"], # 손목 카메라 ID 목록 (추가 가능)
        "wrist_enable_depth_flags": [False], # 각 손목 카메라별 Depth 활성화 여부
        "debug": False
        }

    total_head_width = HEAD_RGB_SINGLE_WIDTH * 2 if BINOCULAR else HEAD_RGB_SINGLE_WIDTH # RGB1 + RGB2
    if img_config['head_enable_depth']:
        total_head_width += HEAD_RGB_SINGLE_WIDTH # Head Depth

    total_wrist_width = 0
    num_wrist_cameras = len(img_config['wrist_camera_id_numbers']) if WRIST else 0

    # wrist_enable_depth_flags 리스트 길이가 wrist_camera_id_numbers와 일치하는지 확인
    if len(img_config['wrist_enable_depth_flags']) != num_wrist_cameras:
        print("Warning: wrist_enable_depth_flags length does not match wrist_camera_id_numbers. Defaulting all wrist depth to False.")
        img_config['wrist_enable_depth_flags'] = [False] * num_wrist_cameras

    for i in range(num_wrist_cameras):
        total_wrist_width += WRIST_IMG_WIDTH # Wrist RGB
        if img_config['wrist_enable_depth_flags'][i]:
            total_wrist_width += WRIST_IMG_WIDTH # Wrist Depth

    print("total_wrist_width:", total_wrist_width)
    print("total_head_width:", total_head_width)
    TOTAL_IMAGE_WIDTH = total_head_width + total_wrist_width
    print("TOTAL_IMAGE_WIDTH:", TOTAL_IMAGE_WIDTH)
    
    img_config['head_camera_image_shape'][1] = TOTAL_IMAGE_WIDTH

    # img_config 업데이트: head_camera_image_shape의 폭을 최종적으로 계산된 TOTAL_IMAGE_WIDTH로 설정
    # ImageClient가 단일 공유 메모리를 사용하고, 그 크기가 TOTAL_IMAGE_WIDTH로 설정되어야 함
    img_config['head_camera_image_shape'][1] = TOTAL_IMAGE_WIDTH

    # tv_img_shape는 이제 전체 연결된 이미지의 크기를 나타냄
    tv_img_shape = (CAMERA_HEIGHT, TOTAL_IMAGE_WIDTH, 3)
    print(f"Calculated tv_img_shape: {tv_img_shape}") # 동적으로 계산된 최종 이미지 크기 출력
    tv_img_shm = shared_memory.SharedMemory(create=True, size=np.prod(tv_img_shape) * np.uint8().itemsize)
    tv_img_array = np.ndarray(tv_img_shape, dtype=np.uint8, buffer=tv_img_shm.buf)

    # ImageClient 초기화: 모든 이미지가 tv_img_shm을 통해 들어오므로 wrist_img_shape와 wrist_img_shm_name 인자 제거
    # ImageClient는 이제 img_config 전체를 받아들이도록 변경하여 내부에서 동적으로 파싱하도록 할 수 있습니다.
    # 기존 ImageClient의 __init__이 어떤 인자를 받는지 확실하지 않으므로, tv_img_shape와 shm_name만 넘겨주되,
    # ImageClient 내부 로직도 이 config를 바탕으로 이미지 파싱 로직을 업데이트해야 합니다.
    # 여기서는 ImageClient가 전달된 tv_img_shape에 맞춰 공유 메모리에서 데이터를 읽는다고 가정합니다.
    if args.sim:
        img_client = ImageClient(tv_img_shape=tv_img_shape, tv_img_shm_name=tv_img_shm.name, Unit_Test=False, server_address="127.0.0.1") # img_config 전달
    else:
        img_client = ImageClient(tv_img_shape=tv_img_shape, tv_img_shm_name=tv_img_shm.name, Unit_Test=False) # img_config 전달

    image_receive_thread = threading.Thread(target = img_client.receive_process, daemon = True)
    image_receive_thread.daemon = True
    image_receive_thread.start()

    # television: obtain hand pose data from the XR device and transmit the robot's head camera image to the XR device.
    tv_wrapper = TeleVuerWrapper(binocular=BINOCULAR, use_hand_tracking=args.xr_mode == "hand", img_shape=tv_img_shape, img_shm_name=tv_img_shm.name, 
                                 return_state_data=True, return_hand_rot_data = False)

    # arm
    if args.arm == "G1_29":
        # Use waist yaw supported controller for G1_29
        arm_ctrl = G1_29_ArmController_WaistYaw(motion_mode=args.motion, simulation_mode=args.sim, left_fix=args.left_fix)
        arm_ik = G1_29_ArmIK_Improved()
        # Enable waist yaw control
        arm_ctrl.waist_yaw_enabled = True
        logger_mp.info("G1_29 waist yaw pedal control enabled. Use 'a' (left pedal), 'b' (right pedal), 'i' (return home).")
    elif args.arm == "G1_23":
        arm_ctrl = G1_23_ArmController(simulation_mode=args.sim)
        arm_ik = G1_23_ArmIK()
    elif args.arm == "H1_2":
        arm_ctrl = H1_2_ArmController(motion_mode=args.motion, simulation_mode=args.sim)
        arm_ik = H1_2_ArmIK_Improved()
    elif args.arm == "H1":
        arm_ctrl = H1_ArmController(simulation_mode=args.sim)

    # end-effector
    if args.ee == "dex3":
        left_hand_pos_array = Array('d', 75, lock = True)      # [input]
        right_hand_pos_array = Array('d', 75, lock = True)     # [input]
        dual_hand_data_lock = Lock()
        dual_hand_state_array = Array('d', 14, lock = False)   # [output] current left, right hand state(14) data.
        dual_hand_action_array = Array('d', 14, lock = False)  # [output] current left, right hand action(14) data.
        hand_ctrl = Dex3_1_Controller(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim)
    elif args.ee == "dex1":
        left_gripper_value = Value('d', 0.0, lock=True)        # [input]
        right_gripper_value = Value('d', 0.0, lock=True)       # [input]
        dual_gripper_data_lock = Lock()
        dual_gripper_state_array = Array('d', 2, lock=False)   # current left, right gripper state(2) data.
        dual_gripper_action_array = Array('d', 2, lock=False)  # current left, right gripper action(2) data.
        gripper_ctrl = Dex1_1_Gripper_Controller(left_gripper_value, right_gripper_value, dual_gripper_data_lock, dual_gripper_state_array, dual_gripper_action_array, simulation_mode=args.sim)
    elif args.ee == "inspire1":
        left_hand_pos_array = Array('d', 75, lock = True)      # [input]
        right_hand_pos_array = Array('d', 75, lock = True)     # [input]
        dual_hand_data_lock = Lock()
        dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
        dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
        hand_ctrl = Inspire_Controller(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim, left_fix=args.left_fix)
    elif args.ee == "brainco":
        left_hand_pos_array = Array('d', 75, lock=True)  # [input]
        right_hand_pos_array = Array('d', 75, lock=True)  # [input]
        dual_hand_data_lock = Lock()
        dual_hand_state_array = Array('d', 12, lock=False)  # [output] current left, right hand state(12) data.
        dual_hand_action_array = Array('d', 12, lock=False)  # [output] current left, right hand action(12) data.
        hand_ctrl = Brainco_Controller(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock,
                                       dual_hand_state_array, dual_hand_action_array, simulation_mode=args.sim)
    elif args.ee == "inspire2":
        left_hand_pos_array = Array('d', 75, lock=True)
        right_hand_pos_array = Array('d', 75, lock=True)
        dual_hand_data_lock = Lock()
        dual_hand_state_array = Array('d', 12, lock=False)
        dual_hand_action_array = Array('d', 12, lock=False)
        hand_ctrl = Inspire_ControllerFTP(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array)
    else:
        pass

    # simulation mode
    if args.sim:
        reset_pose_publisher = ChannelPublisher("rt/reset_pose/cmd", String_)
        reset_pose_publisher.Init()
        from teleop.utils.sim_state_topic import start_sim_state_subscribe
        sim_state_subscriber = start_sim_state_subscribe()

    # motion mode (both controller and hand mode)
    if args.motion:
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        sport_client = LocoClient()
        sport_client.SetTimeout(0.0001)
        sport_client.Init()
        logger_mp.info(f"Motion control enabled for {args.xr_mode} mode")
    
    # record + headless mode
    if args.record and args.headless:
        recorder = EpisodeWriter(task_dir = args.task_dir, frequency = args.frequency, rerun_log = False)
    elif args.record and not args.headless:
        recorder = EpisodeWriter(task_dir = args.task_dir, frequency = args.frequency, rerun_log = True)
        
    try:
        logger_mp.info("Please enter the start signal (enter 'r' to start the subsequent program)")
        if args.arm == "G1_29":
            logger_mp.info("Waist Yaw Pedal Control Keys:")
            logger_mp.info("  'a' - LEFT pedal (hold for continuous LEFT rotation)")
            logger_mp.info("  'b' - RIGHT pedal (hold for continuous RIGHT rotation)")
            logger_mp.info("  'i' - Return to CENTER position (0°)")
        if args.motion:
            if args.xr_mode == "hand":
                logger_mp.info("Motion Control Keys (Hand Mode):")
                logger_mp.info("  '↑' - Move FORWARD")
                logger_mp.info("  '↓' - Move BACKWARD") 
                logger_mp.info("  '←' - Move LEFT")
                logger_mp.info("  '→' - Move RIGHT")
                logger_mp.info("  'u' - Turn LEFT")
                logger_mp.info("  'o' - Turn RIGHT")
            elif args.xr_mode == "controller":
                logger_mp.info("Motion Control (Controller Mode):")
                logger_mp.info("  Left joystick - Move forward/backward/left/right")
                logger_mp.info("  Right joystick - Turn left/right")
                logger_mp.info("  Both joystick press - Damping mode")
                logger_mp.info("  Right A button - Quit program")
        logger_mp.info("General Keys:")
        logger_mp.info("  'q' - Quit program")
        logger_mp.info("  'c'/'s' - Toggle recording")

        while not start_signal:
            time.sleep(0.01)
        # arm_ctrl.speed_gradual_max()
       
        
        #####
        # For Robot initial position

        CONST_HAND_ROT = np.tile(np.eye(3)[None, :, :], (25, 1, 1))
        #####

        # left_arm_pose_list=[CONST_LEFT_ARM_POSE for i in range(99999)]
        # right_arm_pose_list=[CONST_RIGHT_ARM_POSE for i in range(99999)]


        # for i in range(len(left_arm_pose_list)):
        while running:
            start_time = time.time()

            if args.record and should_toggle_recording:
                should_toggle_recording = False
                if not is_recording:
                    if recorder.create_episode():
                        is_recording = True
                    else:
                        logger_mp.error("Failed to create episode. Recording not started.")
                else:
                    is_recording = False
                    recorder.save_episode()
                    if args.sim:
                        publish_reset_category(1, reset_pose_publisher)
            # get input data
            tele_data = tv_wrapper.get_motion_state_data()
            if (args.ee == "dex3" or args.ee == "inspire1" or args.ee == "brainco" or args.ee == "inspire2") and args.xr_mode == "hand":
                with left_hand_pos_array.get_lock():
                    left_hand_pos_array[:] = tele_data.left_hand_pos.flatten()
                with right_hand_pos_array.get_lock():
                    right_hand_pos_array[:] = tele_data.right_hand_pos.flatten()
            elif args.ee == "dex1" and args.xr_mode == "controller":
                with left_gripper_value.get_lock():
                    left_gripper_value.value = tele_data.left_trigger_value
                with right_gripper_value.get_lock():
                    right_gripper_value.value = tele_data.right_trigger_value
            elif args.ee == "dex1" and args.xr_mode == "hand":
                with left_gripper_value.get_lock():
                    left_gripper_value.value = tele_data.left_pinch_value
                with right_gripper_value.get_lock():
                    right_gripper_value.value = tele_data.right_pinch_value
            else:
                pass        
            
            # high level control
            if args.motion:
                if args.xr_mode == "controller":
                    # Controller motion control
                    # quit teleoperate
                    if tele_data.tele_state.right_aButton:
                        stop_listening()
                        running = False
                    # command robot to enter damping mode. soft emergency stop function
                    if tele_data.tele_state.left_thumbstick_state and tele_data.tele_state.right_thumbstick_state:
                        sport_client.Damp()
                    # control, limit velocity to within 0.3
                    sport_client.Move(-tele_data.tele_state.left_thumbstick_value[1]  * 0.3,
                                      -tele_data.tele_state.left_thumbstick_value[0]  * 0.3,
                                      -tele_data.tele_state.right_thumbstick_value[0] * 0.3)
                
                elif args.xr_mode == "hand":
                    # Keyboard motion control for hand mode (arrow keys)
                    move_x = 0.0  # forward/backward
                    move_y = 0.0  # left/right
                    move_yaw = 0.0  # rotation
                    
                    motion_speed = 0.3  # Same speed limit as controller mode
                    
                    # Process motion signals and reset them
                    if motion_forward:
                        move_x = motion_speed
                        motion_forward = False
                        logger_mp.debug("Motion: Moving forward")
                    elif motion_backward:
                        move_x = -motion_speed
                        motion_backward = False
                        logger_mp.debug("Motion: Moving backward")
                        
                    if motion_left:
                        move_y = motion_speed
                        motion_left = False
                        logger_mp.debug("Motion: Moving left")
                    elif motion_right:
                        move_y = -motion_speed
                        motion_right = False
                        logger_mp.debug("Motion: Moving right")
                        
                    if motion_turn_left:
                        move_yaw = motion_speed
                        motion_turn_left = False
                        logger_mp.debug("Motion: Turning left")
                    elif motion_turn_right:
                        move_yaw = -motion_speed
                        motion_turn_right = False
                        logger_mp.debug("Motion: Turning right")
                    
                    # Send motion command
                    sport_client.Move(move_x, move_y, move_yaw)

            # get current robot state data.
            current_lr_arm_q  = arm_ctrl.get_current_dual_arm_q()
            current_lr_arm_dq = arm_ctrl.get_current_dual_arm_dq()
            current_lr_arm_tau = arm_ctrl.get_current_dual_arm_tau()

            # get current leg state data.
            # current_lr_leg_q  = arm_ctrl.get_current_leg_q()
            # current_lr_leg_dq = arm_ctrl.get_current_leg_dq()
            # current_lr_leg_tau = arm_ctrl.get_current_leg_tau()


            # solve ik using motor data and wrist pose, then use ik results to control arms.
            time_ik_start = time.time()

            if args.xr_mode == 'hand':
            #teleoperation
                sol_q, sol_tauff, sol_dq  = arm_ik.solve_ik(tele_data.left_arm_pose, tele_data.right_arm_pose, current_lr_arm_q, current_lr_arm_dq)
                current_arm_pos = arm_ik.get_current_quat(current_lr_arm_q)


            # sol_q, sol_tauff, sol_dq  = arm_ik.solve_ik(left_arm_pose_list[i], right_arm_pose_list[i], current_lr_arm_q, current_lr_arm_dq)
            # left_arm_pose, right_arm_pose = arm_ik.get_current_quat(current_lr_arm_q)

            elif args.xr_mode == 'auto':
                current_arm_pos = arm_ik.get_current_quat(current_lr_arm_q)
                #ik
                if left_arm_pose is None:
                    left_arm_pose, right_arm_pose = arm_ik.get_current_quat(current_lr_arm_q)
                
                # Call perform_trajectory to handle sequence updates
                perform_trajectory(arm_ctrl)
                
                left_arm_pose, right_arm_pose = pop_trajectory_entry()
                sol_q, sol_tauff, sol_dq  = arm_ik.solve_ik(left_arm_pose, right_arm_pose, current_lr_arm_q, current_lr_arm_dq)
            
                

            # sol_tauff *= 0
            # print(arm_ik.get_current_quat(current_lr_arm_q))
            time_ik_end = time.time()
            if args.left_fix == True:
                left_arm_fix_q = np.concatenate([
                    np.array([0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884]),
                    sol_q[7:].copy()
                ])
                sol_q = left_arm_fix_q
            logger_mp.debug(f"ik:\t{round(time_ik_end - time_ik_start, 6)}")
            # sol_q = current_lr_arm_q * 0.9 + sol_q * 0.1 # smooth ik result
            arm_ctrl.ctrl_dual_arm(sol_q, sol_tauff)

            # Waist yaw control for G1_29 (new pedal-based system)
            if args.arm == "G1_29":
                # Handle continuous pedal rotation
                if waist_yaw_pedal_left_pressed:
                    # arm_ctrl.start_continuous_left_rotation()
                    arm_ctrl.set_waist_yaw_angle(-90, 3)
                elif waist_yaw_pedal_right_pressed:
                    # arm_ctrl.start_continuous_right_rotation()
                    arm_ctrl.set_waist_yaw_angle(0, 3)

                else:
                    # Stop continuous rotation when no pedal is pressed
                    # arm_ctrl.stop_continuous_rotation()
                    pass
                
                # Handle return to center command
                if waist_yaw_return_home_signal:
                    waist_yaw_return_home_signal = False  # Reset signal
                    arm_ctrl.return_waist_yaw_to_center(2.0)  # 2초 동안 중앙으로 복귀
                    logger_mp.info("Executing waist yaw return to center (0°) in 2s")

            if args.xr_mode == 'hand':
                current_full_image = tv_img_array.copy()

                # 이미지 슬라이싱 및 시각화 준비
                current_idx = 0

                # 이미지를 두 줄로 나누기 위한 리스트
                first_row_images = []
                second_row_images = []

                # Head RGB1
                current_head_rgb1 = current_full_image[:, current_idx : current_idx + HEAD_RGB_SINGLE_WIDTH]
                current_idx += HEAD_RGB_SINGLE_WIDTH
                first_row_images.append(cv2.resize(current_head_rgb1, (HEAD_RGB_SINGLE_WIDTH // 2, CAMERA_HEIGHT // 2)))

                # Head RGB2
                if BINOCULAR:
                    current_head_rgb2 = current_full_image[:, current_idx : current_idx + HEAD_RGB_SINGLE_WIDTH]
                    current_idx += HEAD_RGB_SINGLE_WIDTH
                    first_row_images.append(cv2.resize(current_head_rgb2, (HEAD_RGB_SINGLE_WIDTH // 2, CAMERA_HEIGHT // 2)))

                # Head Depth (head_enable_depth에 따라 포함)
                current_head_depth = None
                if img_config['head_enable_depth']:
                    current_head_depth = current_full_image[:, current_idx : current_idx + HEAD_RGB_SINGLE_WIDTH]
                    current_idx += HEAD_RGB_SINGLE_WIDTH
                    first_row_images.append(cv2.resize(current_head_depth, (HEAD_RGB_SINGLE_WIDTH // 2, CAMERA_HEIGHT // 2)))

                # Wrist Cameras (RGB + Depth) 동적 처리
                current_wrist_rgb_images = {}
                current_wrist_depth_images = {}

                # 전체 카메라 이미지 개수를 세어 4개씩 줄을 나눔
                # Head RGB1, Head RGB2, Head Depth (선택적) -> 최대 3개
                # 나머지 Wrist 카메라 이미지는 한 카메라당 RGB, Depth (선택적) -> 최대 2개

                # Head 카메라 이미지가 3개인 경우, 첫 번째 줄에 3개 이미지가 들어가고,
                # 첫 번째 Wrist 카메라의 RGB가 첫 번째 줄의 4번째 이미지로 들어감
                # 이후 이미지는 두 번째 줄로 이동

                wrist_images_processed_count = 0
                if WRIST:
                    for i, wrist_id in enumerate(img_config['wrist_camera_id_numbers']):
                        # Wrist RGB
                        wrist_rgb_image = current_full_image[:, current_idx : current_idx + WRIST_IMG_WIDTH]
                        current_idx += WRIST_IMG_WIDTH

                        resized_wrist_rgb = cv2.resize(wrist_rgb_image, (WRIST_IMG_WIDTH // 2, CAMERA_HEIGHT // 2))
                        if len(first_row_images) < 4:
                            first_row_images.append(resized_wrist_rgb)
                        else:
                            second_row_images.append(resized_wrist_rgb)
                        current_wrist_rgb_images[f"wrist_color_{i}"] = wrist_rgb_image
                        wrist_images_processed_count += 1

                        # Wrist Depth (wrist_enable_depth_flags에 따라 포함)
                        if img_config['wrist_enable_depth_flags'][i]:
                            wrist_depth_image = current_full_image[:, current_idx : current_idx + WRIST_IMG_WIDTH]
                            current_idx += WRIST_IMG_WIDTH

                            resized_wrist_depth = cv2.resize(wrist_depth_image, (WRIST_IMG_WIDTH // 2, CAMERA_HEIGHT // 2))
                            if len(first_row_images) < 4:
                                first_row_images.append(resized_wrist_depth)
                            else:
                                second_row_images.append(resized_wrist_depth)
                            current_wrist_depth_images[f"wrist_depth_{i}"] = wrist_depth_image
                            wrist_images_processed_count += 1

                # 모든 이미지를 가로로 합쳐서 표시합니다.
                # np.hstack은 리스트의 모든 이미지를 동일한 높이로 가정합니다.

                final_display_image = None

                if first_row_images:
                    first_row_hstack = np.hstack(first_row_images)
                    if second_row_images:
                        second_row_hstack = np.hstack(second_row_images)

                        # 두 줄의 폭을 맞춰야 함 (더 짧은 줄에 빈 공간 추가)
                        max_row_width = max(first_row_hstack.shape[1], second_row_hstack.shape[1])

                        if first_row_hstack.shape[1] < max_row_width:
                            padding = np.zeros((first_row_hstack.shape[0], max_row_width - first_row_hstack.shape[1], 3), dtype=np.uint8)
                            first_row_hstack = np.hstack((first_row_hstack, padding))
                        elif second_row_hstack.shape[1] < max_row_width:
                            padding = np.zeros((second_row_hstack.shape[0], max_row_width - second_row_hstack.shape[1], 3), dtype=np.uint8)
                            second_row_hstack = np.hstack((second_row_hstack, padding))

                        final_display_image = np.vstack((first_row_hstack, second_row_hstack))
                    else:
                        final_display_image = first_row_hstack
                elif second_row_images: # 첫 번째 줄이 비어있고 두 번째 줄만 있을 경우
                    final_display_image = np.hstack(second_row_images)

                # if not args.headless:
                tv_resized_image = cv2.resize(tv_img_array, (tv_img_shape[1] // 2, tv_img_shape[0] // 2))
                cv2.imshow("record image", final_display_image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    stop_listening()
                    running = False
                    if args.sim:
                        publish_reset_category(1, reset_pose_publisher)
                elif key == ord('c') or key == ord('s'):
                    should_toggle_recording = True
                elif key == ord('a'):
                    if args.sim:
                        publish_reset_category(2, reset_pose_publisher)
                elif key == ord('b'):
                    if args.sim:
                        publish_reset_category(1, reset_pose_publisher)

            # record data
            if args.record:
                # dex hand or gripper
                if args.ee == "dex3" and args.xr_mode == "hand":
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:7]
                        right_ee_state = dual_hand_state_array[-7:]
                        left_hand_action = dual_hand_action_array[:7]
                        right_hand_action = dual_hand_action_array[-7:]
                        
                        # Include waist yaw data for G1_29
                        if args.arm == "G1_29":
                            current_waist_yaw_state = arm_ctrl.get_current_motor_q()[12]  # kWaistYaw = 12
                            current_waist_yaw_target = arm_ctrl.waist_yaw_target
                            current_body_state = [current_waist_yaw_state]
                            current_body_action = [current_waist_yaw_target]
                        else:
                            current_body_state = []
                            current_body_action = []
                elif args.ee == "dex1" and args.xr_mode == "hand":
                    with dual_gripper_data_lock:
                        left_ee_state = [dual_gripper_state_array[0]]
                        right_ee_state = [dual_gripper_state_array[1]]
                        left_hand_action = [dual_gripper_action_array[0]]
                        right_hand_action = [dual_gripper_action_array[1]]
                        
                        # Include waist yaw data for G1_29
                        if args.arm == "G1_29":
                            current_waist_yaw_state = arm_ctrl.get_current_motor_q()[12]  # kWaistYaw = 12
                            current_waist_yaw_target = arm_ctrl.waist_yaw_target
                            current_body_state = [current_waist_yaw_state]
                            current_body_action = [current_waist_yaw_target]
                        else:
                            current_body_state = []
                            current_body_action = []
                elif args.ee == "dex1" and args.xr_mode == "controller":
                    with dual_gripper_data_lock:
                        left_ee_state = [dual_gripper_state_array[0]]
                        right_ee_state = [dual_gripper_state_array[1]]
                        left_hand_action = [dual_gripper_action_array[0]]
                        right_hand_action = [dual_gripper_action_array[1]]
                        current_body_state = arm_ctrl.get_current_motor_q().tolist()
                        
                        # Include waist yaw target in motion action for G1_29
                        motion_action = [-tele_data.tele_state.left_thumbstick_value[1]  * 0.3,
                                        -tele_data.tele_state.left_thumbstick_value[0]  * 0.3,
                                        -tele_data.tele_state.right_thumbstick_value[0] * 0.3]
                        if args.arm == "G1_29":
                            motion_action.append(arm_ctrl.waist_yaw_target)  # Add waist yaw target
                        current_body_action = motion_action
                elif (args.ee == "inspire1" or args.ee == "brainco" or args.ee == "inspire2") and args.xr_mode == "hand":
                    with dual_hand_data_lock:
                        left_ee_state = dual_hand_state_array[:6]
                        right_ee_state = dual_hand_state_array[-6:]
                        left_hand_action = dual_hand_action_array[:6]
                        right_hand_action = dual_hand_action_array[-6:]
                        
                        # Include waist yaw data for G1_29
                        if args.arm == "G1_29":
                            current_waist_yaw_state = arm_ctrl.get_current_motor_q()[12]  # kWaistYaw = 12
                            current_waist_yaw_target = arm_ctrl.waist_yaw_target
                            current_body_state = [current_waist_yaw_state]
                            current_body_action = [current_waist_yaw_target]
                        else:
                            current_body_state = []
                            current_body_action = []
                else:
                    # Default case: include waist yaw data for G1_29
                    left_ee_state = []
                    right_ee_state = []
                    left_hand_action = []
                    right_hand_action = []
                    
                    if args.arm == "G1_29":
                        # Get current waist yaw state and target (action)
                        current_waist_yaw_state = arm_ctrl.get_current_motor_q()[12]  # kWaistYaw = 12
                        current_waist_yaw_target = arm_ctrl.waist_yaw_target
                        
                        # Body state: current waist yaw position
                        current_body_state = [current_waist_yaw_state]
                        # Body action: target waist yaw position
                        current_body_action = [current_waist_yaw_target]
                        
                        logger_mp.debug(f"Recording waist yaw - State: {np.rad2deg(current_waist_yaw_state):.2f}°, Action: {np.rad2deg(current_waist_yaw_target):.2f}°")
                    else:
                        current_body_state = []
                        current_body_action = []

                # arm state and action
                left_arm_state  = current_lr_arm_q[:7]
                right_arm_state = current_lr_arm_q[-7:]
                left_arm_dq_state = current_lr_arm_dq[:7]
                right_arm_dq_state = current_lr_arm_dq[-7:]
                left_arm_tau_state = current_lr_arm_tau[:7]
                right_arm_tau_state = current_lr_arm_tau[-7:]
                left_arm_action = sol_q[:7]
                right_arm_action = sol_q[-7:]
                left_arm_dq = sol_dq[:7]
                right_arm_dq = sol_dq[-7:]
                left_arm_tau_action = sol_tauff[:7]
                right_arm_tau_action = sol_tauff[-7:]
                
                # leg state
                left_leg_state  = current_lr_leg_q[:6]
                right_leg_state = current_lr_leg_q[-6:]
                left_leg_dq_state = current_lr_leg_dq[:6]
                right_leg_dq_state = current_lr_leg_dq[-6:]
                left_leg_tau_state = current_lr_leg_tau[:6]
                right_leg_tau_state = current_lr_leg_tau[-6:]

                if is_recording:
                    colors = {}
                    depths = {}
                    colors[f"head_color_0"] = current_head_rgb1
                    if BINOCULAR:
                        colors[f"head_color_1"] = current_head_rgb2
                    if img_config['head_enable_depth'] and current_head_depth is not None:
                        depths[f"head_depth_0"] = current_head_depth # Head Depth를 colors에 저장


                    # Wrist Cameras RGB 및 Depth 동적 기록 (모두 colors에 저장)
                    if WRIST:
                        colors.update(current_wrist_rgb_images) # 모든 wrist RGB 이미지 추가
                        depths.update(current_wrist_depth_images) # 모든 wrist Depth 이미지 추가 (colors에 저장)
                    states = {
                        "left_arm": {
                            "qpos":   left_arm_state.tolist(),    # numpy.array -> list
                            "qvel":   left_arm_dq_state.tolist(),
                            "torque": left_arm_tau_state.tolist(),
                        },
                        "right_arm": {
                            "qpos":   right_arm_state.tolist(),
                            "qvel":   right_arm_dq_state.tolist(),
                            "torque": right_arm_tau_state.tolist(),
                        },
                        "left_ee": {
                            "qpos":   left_ee_state,
                            "qvel":   [],
                            "torque": [],
                        },
                        "right_ee": {
                            "qpos":   right_ee_state,
                            "qvel":   [],
                            "torque": [],
                        },
                        "body": {
                            "qpos": current_body_state,
                        },
                        "left_leg" : {
                            "qpos":   left_leg_state.tolist(),
                            "qvel":   left_leg_dq_state.tolist(),
                            "torque": left_leg_tau_state.tolist(),
                        },
                        "right_leg" : {
                            "qpos":   right_leg_state.tolist(),
                            "qvel":   right_leg_dq_state.tolist(),
                            "torque": right_leg_tau_state.tolist(),
                        }
                    }
                    actions = {
                        "left_arm": {
                            "qpos":   left_arm_action.tolist(),
                            "qvel":   left_arm_dq.tolist(),
                            "torque": left_arm_tau_action.tolist(),
                        },
                        "right_arm": {
                            "qpos":   right_arm_action.tolist(),
                            "qvel":   right_arm_dq.tolist(),
                            "torque": right_arm_tau_action.tolist(),
                        },
                        "left_ee": {
                            "qpos":   left_hand_action,
                            "qvel":   [],
                            "torque": [],
                        },
                        "right_ee": {
                            "qpos":   right_hand_action,
                            "qvel":   [],
                            "torque": [],
                        },
                        "body": {
                            "qpos": current_body_action,
                        },
                        "left_leg" : {
                            "qpos":   [],
                            "qvel":   [],
                            "torque": [],
                        },
                        "right_leg" : {
                            "qpos":   [],
                            "qvel":   [],
                            "torque": [],
                        }
                    }
                    if args.sim:
                        sim_state = sim_state_subscriber.read_data()
                        recorder.add_item(colors=colors, depths=depths, states=states, actions=actions, sim_state=sim_state)
                    else:
                        recorder.add_item(colors=colors, depths=depths, states=states, actions=actions)

            current_time = time.time()
            time_elapsed = current_time - start_time
            if time_elapsed > (1 / args.frequency):
                logger_mp.info(f"Time elapsed: {time_elapsed:.6f} seconds, which is longer than the target frequency interval.")
                # sleep to maintain the desired frequency
            sleep_time = max(0, (1 / args.frequency) - time_elapsed)
            time.sleep(sleep_time)
            logger_mp.debug(f"main process sleep: {sleep_time}")

    except KeyboardInterrupt:
        logger_mp.info("KeyboardInterrupt, exiting program...")
    finally:
        arm_ctrl.ctrl_dual_arm_go_home()
        if args.sim:
            sim_state_subscriber.stop_subscribe()
        tv_img_shm.close()
        tv_img_shm.unlink()
        if args.record:
            recorder.close()
        listen_keyboard_thread.join()
        logger_mp.info("Finally, exiting program...")
        exit(0)
