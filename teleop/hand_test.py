import os 
import sys
import time
from multiprocessing import Array, Lock

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from teleop.robot_control.robot_hand_inspire_test import Inspire_Controller

if __name__ == '__main__':

    left_hand_array = Array('d', 75, lock=True)  # [input]
    right_hand_array = Array('d', 75, lock=True)  # [input]
    dual_hand_data_lock = Lock()
    dual_hand_state_array = Array('d', 12, lock=False)  # [output] current left, right hand state(12) data.
    dual_hand_action_array = Array('d', 12, lock=False)  # [output] current left, right hand action(12) data.
    hand_ctrl = Inspire_Controller(left_hand_array, right_hand_array, dual_hand_data_lock, dual_hand_state_array,
                                   dual_hand_action_array, Unit_Test = False)
    # dual_hand_action_array[:] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.3, 0.3]
    # time.sleep(1)  # wait for hand state subscribe thread
    # dual_hand_action_array[:] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.3, 0.3]
    # time.sleep(1)  # wait for hand state subscribe thread
    
    cnt = 1
    while True:
        time.sleep(0.05)  # 100ms sleep
        # if cnt % 60 == 0:
            # hand_ctrl.ctrl_dual_hand([0,0,0,0,1,1], [0,0,0,0,1,1])
        # elif cnt % 30 == 0:
            # hand_ctrl.ctrl_dual_hand([1, 1, 1, 1,1,1], [1, 1, 1, 1,1,1])


        # print("-- Hand State --")
        print(" R:", dual_hand_state_array[:6])
        print(" L:", dual_hand_state_array[-6:])
        print("\033[3A")  # Move cursor up 3 lines
        cnt += 1

