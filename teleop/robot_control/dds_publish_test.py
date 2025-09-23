from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_                           # idl
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

import numpy as np
from enum import IntEnum
import threading
import time
from multiprocessing import Process, Array
import math
from typing import TypeVar


M_PI = 3.14159265358979323846
CENTER_TICK = 2048
TICKS_PER_RAD = 4096.0 / (2.0 * M_PI)  # ≈ 651.89865
POS_MIN     = 0
POS_MAX    = 4095
BIAS_TICK_AT_POS = 0  # DYNAMIXEL의 물리적 설치 방향에 따라 + 또는 - 값이 들어감.

class Dynamixel_Head_JointIndex(IntEnum):
    kYaw = 0 # 좌우
    kRoll = 1 # 앞뒤

def wrap_0_2pi(r: float) -> float:
    """
    [0, 2π) 범위로 각도(rad)를 래핑
    C++의 fmod와 동일하게 동작
    """
    two_pi = 2.0 * math.pi
    r = math.fmod(r, two_pi)
    if r < 0:
        r += two_pi
    return r

def llround_py(x: float) -> int:
    """C++ std::llround의 반올림과 동일(0.5는 무조건 멀리로)."""
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)

T = TypeVar("T", int, float)
def clamp(v: T, lo: T, hi: T) -> T:
    """lo와 hi가 뒤바뀌어 들어와도 안전하게 처리."""
    if hi < lo:
        lo, hi = hi, lo
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

# ===== rad2tick_centered =====
def rad2tick_centered(rad: float) -> int:
    """
    모터 중앙 기준 라디안(rad)을 DYNAMIXEL 포지션 틱으로 변환.
    C++: CENTER_TICK + rad * TICKS_PER_RAD + BIAS_TICK_AT_POS
         -> llround -> clamp[POS_MIN, POS_MAX]
    """
    tick_f = CENTER_TICK + rad * TICKS_PER_RAD + BIAS_TICK_AT_POS
    tick = llround_py(tick_f)
    return int(clamp(tick, POS_MIN, POS_MAX))

def rad2tick(rad):
    return int(rad/(2*math.pi) * POS_MAX)

def subscribe_process(HeadState_subscriber):
    while True:
        head_msg = HeadState_subscriber.Read()
        if head_msg is not None:
            for idx, id in enumerate(Dynamixel_Head_JointIndex):
                # print(f"Head Joint {idx}: {head_msg.states[id].q}")
                print(f"Head Joint {idx}: {head_msg.cmds[id].q}")
        time.sleep(0.002)

def publish_process(HeadCmd_publisher):
    import random
    head_msg = MotorCmds_()
    # head_msg = HeadCmds_()
    head_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Dynamixel_Head_JointIndex))]
    # head_msg.cmds = [open_television_msg_dds__HeadCmd_() for _ in range(len(Dynamixel_Head_JointIndex))]

    while True:
        rand_list = []
        for idx, id in enumerate(Dynamixel_Head_JointIndex):
        # head_msg.cmds[id].q = 1.0  # Set initial position
            rand_val = 2 - 4 * random.random()
            print(f"Random Value {idx}: {rand_val}")
            rand_list.append(rand_val)
            with_offset = rand_val + (M_PI) # PI
            print(f"With Offset Value {idx}: {with_offset}")
            wrapped = wrap_0_2pi(with_offset)
            print(f"Wrapped Value {idx}: {wrapped}")
            goal_tick = rad2tick(wrapped)
            print(f"Goal Tick Value {idx}: {goal_tick}")
            head_msg.cmds[id].q = goal_tick  # Set goal position

        HeadCmd_publisher.Write(head_msg)
        print(f"Rand List: {rand_list}" )
        print(f"Joint Command Value: [{[head_msg.cmds[0].q, head_msg.cmds[1].q]}]" )
        print("Published head command.")
        rand_list.clear()
        time.sleep(1)  # Publish every second


if __name__ == "__main__":
    Dynamixel_Num_Motors = 2
    kTopicDynamixelCommand = "rt/dynamixel/cmd"
    kTopicDynamixelState = "rt/dynamixel/state"
    
    ChannelFactoryInitialize(0)


    HeadCmd_publisher = ChannelPublisher(kTopicDynamixelCommand, MotorCmds_)
    HeadCmd_publisher.Init()
    print("HeadCmd_publisher initialized.")

    publish_process(HeadCmd_publisher)  # Start the publish process

    # var_publish_process = Process(target=publish_process)
    # var_publish_process.daemon = True
    # var_publish_process.start()