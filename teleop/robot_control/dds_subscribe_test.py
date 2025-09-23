from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_                           # idl
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

import numpy as np
from enum import IntEnum
import threading
import time
from multiprocessing import Process, Array

class Dynamixel_Head_JointIndex(IntEnum):
    kYaw = 0 # 좌우
    kRoll = 1 # 앞뒤 

def subscribe_cmd_process(HeadState_subscriber):
    while True:
        head_msg = HeadState_subscriber.Read()
        if head_msg is not None:
            for idx, id in enumerate(Dynamixel_Head_JointIndex):
                # print(f"Head Joint {idx}: {head_msg.states[id].q}")
                print(f"Head Joint {idx}: {head_msg.cmds[id].q}")
        time.sleep(1)

def subscribe_state_process(HeadState_subscriber):
    while True:
        head_msg = HeadState_subscriber.Read()
        if head_msg is not None:
            for idx, id in enumerate(Dynamixel_Head_JointIndex):
                # print(f"Head Joint {idx}: {head_msg.states[id].q}")
                print(f"Head Joint {idx}: {head_msg.states[id].q}")
        time.sleep(5)

def publish_process(HeadCmd_publisher):
    head_msg = MotorCmds_()
    head_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Dynamixel_Head_JointIndex))]

    for idx, id in enumerate(Dynamixel_Head_JointIndex):
        head_msg.cmds[id].q = 1.0  # Set initial position

    while True:
        HeadCmd_publisher.Write(head_msg)
        print("Published head command.")
        time.sleep(1)  # Publish every second


if __name__ == "__main__":
    Dynamixel_Num_Motors = 2
    kTopicDynamixelCommand = "rt/dynamixel/cmd"
    kTopicDynamixelState = "rt/dynamixel/state"
    
    ChannelFactoryInitialize(0)

    # HeadCmd_subscriber = ChannelSubscriber(kTopicDynamixelCommand, MotorCmds_)
    # HeadCmd_subscriber.Init()
    # print("HeadCmd_subscriber initialized.")
    # subscribe_cmd_process(HeadCmd_subscriber)  # Start the subscribe process

    HeadState_subscriber = ChannelSubscriber(kTopicDynamixelState, MotorStates_)
    HeadState_subscriber.Init()
    print("HeadState_subscriber initialized.")
    subscribe_state_process(HeadState_subscriber)  # Start the subscribe process

    # var_subscribe_process = Process(target=subscribe_process)
    # var_subscribe_process.daemon = True
    # var_subscribe_process.start()