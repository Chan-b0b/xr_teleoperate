# this file is legacy, need to fix.
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_                           # idl
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

from teleop.robot_control.hand_retargeting import HandRetargeting, HandType
import numpy as np
from enum import IntEnum
import threading
import time
from multiprocessing import Process, Array

import logging_mp
logger_mp = logging_mp.get_logger(__name__)

Dynamixel_Num_Motors = 2
kTopicDynamixelCommand = "rt/dynamixel/cmd"
kTopicDynamixelState = "rt/dynamixel/state"

class Dynamixel_Controller:
    def __init__(self, motor_array, yaw_lock = None, roll_lock = None,
                       fps = 100.0, Unit_Test = False): # yaw: motor 0, roll: motor 1
        logger_mp.info("Initialize Dynamixel_Controller...")
        self.fps = fps
        self.Unit_Test = Unit_Test
        ChannelFactoryInitialize(0)

        # initialize headcmd publisher and headstate subscriber
        self.HeadCmd_publisher = ChannelPublisher(kTopicDynamixelCommand, MotorCmds_)
        self.HeadCmd_publisher.Init()

        self.HeadState_subscriber = ChannelSubscriber(kTopicDynamixelState, MotorStates_)
        self.HeadState_subscriber.Init()

        # Shared Arrays for head states
        self.motor_state_array  = Array('d', Dynamixel_Num_Motors, lock=True)  

        # initialize subscribe thread
        self.subscribe_state_thread = threading.Thread(target=self._subscribe_head_state)
        self.subscribe_state_thread.daemon = True
        self.subscribe_state_thread.start()

        while True:
            if any(self.motor_state_array): # any(self.left_hand_state_array) and 
                print('[Dynamixel_Controller] Init motor_state_array: ', self.motor_state_array)
                break
            time.sleep(0.01)
            logger_mp.warning("[Dynamixel_Controller] Waiting to subscribe dds...")
        logger_mp.info("[Dynamixel_Controller] Subscribe dds ok.")

        head_control_process = Process(target=self.control_process, args=(motor_array, self.motor_state_array))
        head_control_process.daemon = True
        head_control_process.start()

        logger_mp.info("Initialize Dynamixel_Controller OK!\n")

    def _subscribe_head_state(self):
        while True:
            motor_msg  = self.HeadState_subscriber.Read()
            if motor_msg is not None:
                for idx, id in enumerate(Dynamixel_Head_JointIndex):
                    self.motor_state_array[idx] = motor_msg.states[id].q
            time.sleep(0.002)

    def ctrl_head(self, head_q_target):
        """
        Set current head motor state target q
        """
        for idx, id in enumerate(Dynamixel_Head_JointIndex):
            self.head_msg.cmds[id].q = head_q_target[idx]

        self.HeadCmd_publisher.Write(self.head_msg)
        # logger_mp.debug("head ctrl publish ok.")

    def control_process(self, motor_array, motor_state_array):
        self.running = True

        # initialize inspire head's cmd msg
        self.head_msg  = MotorCmds_()
        self.head_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Dynamixel_Head_JointIndex))]
        init_pos = [1.574, 0] # Initial values (yaw, roll)
        for idx in range(len(init_pos)):
            motor_array[idx] = init_pos[idx]
        
        try:
            while self.running:
                start_time = time.time()

                # state_data = np.concatenate(np.array(motor_state_array[:]))
                state_data = np.array(self.motor_state_array[:], dtype=np.float64)
                action_data = np.array(motor_array[:], dtype=np.float64)

                self.ctrl_head(motor_array) # arg: array
                current_time = time.time()
                time_elapsed = current_time - start_time
                sleep_time = max(0, (1 / self.fps) - time_elapsed)
                time.sleep(sleep_time)

        finally:
            logger_mp.info("Dynamixel_Controller has been closed.")
            self.running = False
            
            # Reset motors to initial state
            logger_mp.info("Resetting motors to initial state...")
            self.ctrl_head(init_pos) # arg: array
            time.sleep(2)  # Wait for motors to stabilize

class Dynamixel_Head_JointIndex(IntEnum):
    kYaw = 0
    kRoll = 1