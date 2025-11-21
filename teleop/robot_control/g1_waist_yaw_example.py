import time
import sys

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

import numpy as np

G1_NUM_MOTOR = 29

Kp = [
    60, 60, 60, 100, 40, 40,      # legs
    60, 60, 60, 100, 40, 40,      # legs
    60, 40, 40,                   # waist
    40, 40, 40, 40,  40, 40, 40,  # arms
    40, 40, 40, 40,  40, 40, 40   # arms
]

Kd = [
    1, 1, 1, 2, 1, 1,     # legs
    1, 1, 1, 2, 1, 1,     # legs
    1, 1, 1,              # waist
    1, 1, 1, 1, 1, 1, 1,  # arms
    1, 1, 1, 1, 1, 1, 1   # arms 
]

class G1JointIndex:
    LeftHipPitch = 0
    LeftHipRoll = 1
    LeftHipYaw = 2
    LeftKnee = 3
    LeftAnklePitch = 4
    LeftAnkleB = 4
    LeftAnkleRoll = 5
    LeftAnkleA = 5
    RightHipPitch = 6
    RightHipRoll = 7
    RightHipYaw = 8
    RightKnee = 9
    RightAnklePitch = 10
    RightAnkleB = 10
    RightAnkleRoll = 11
    RightAnkleA = 11
    WaistYaw = 12
    WaistRoll = 13        # NOTE: INVALID for g1 23dof/29dof with waist locked
    WaistA = 13           # NOTE: INVALID for g1 23dof/29dof with waist locked
    WaistPitch = 14       # NOTE: INVALID for g1 23dof/29dof with waist locked
    WaistB = 14           # NOTE: INVALID for g1 23dof/29dof with waist locked
    LeftShoulderPitch = 15
    LeftShoulderRoll = 16
    LeftShoulderYaw = 17
    LeftElbow = 18
    LeftWristRoll = 19
    LeftWristPitch = 20   # NOTE: INVALID for g1 23dof
    LeftWristYaw = 21     # NOTE: INVALID for g1 23dof
    RightShoulderPitch = 22
    RightShoulderRoll = 23
    RightShoulderYaw = 24
    RightElbow = 25
    RightWristRoll = 26
    RightWristPitch = 27  # NOTE: INVALID for g1 23dof
    RightWristYaw = 28    # NOTE: INVALID for g1 23dof


class Mode:
    PR = 0  # Series Control for Pitch/Roll Joints
    AB = 1  # Parallel Control for A/B Joints

class WaistYawController:
    def __init__(self):
        self.time_ = 0.0
        self.control_dt_ = 0.002  # [2ms]
        self.duration_ = 3.0      # [3 s] - duration for each stage
        self.counter_ = 0
        self.mode_pr_ = Mode.PR
        self.mode_machine_ = 0
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()  
        self.low_state = None 
        self.update_mode_machine_ = False
        self.crc = CRC()
        
        # Waist Yaw parameters
        self.max_yaw_angle = np.pi * 45.0 / 180.0  # 45 degrees in radians
        self.rotation_period = 4.0  # 4 seconds for one complete cycle (-45 to 45 to -45)
        
        # Shutdown parameters
        self.shutdown_requested = False
        self.shutdown_start_time = 0.0
        self.shutdown_duration = 3.0  # 3 seconds for graceful shutdown
        self.shutdown_positions = [0.0] * G1_NUM_MOTOR  # Store positions at shutdown start

    def Init(self):
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()

        status, result = self.msc.CheckMode()
        # while result['name']:
        #     self.msc.ReleaseMode()
        #     status, result = self.msc.CheckMode()
        #     time.sleep(1)

        # create publisher #
        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher_.Init()

        # create subscriber # 
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)

    def control_loop(self):
        """Control loop that can be stopped gracefully"""
        continue_control = self.LowCmdWrite()
        if not continue_control:
            # Stop the control thread gracefully
            if hasattr(self, 'lowCmdWriteThreadPtr'):
                self.lowCmdWriteThreadPtr.Stop()
            return False
        return True

    def Start(self):
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=self.control_dt_, target=self.control_loop, name="control"
        )
        while self.update_mode_machine_ == False:
            time.sleep(1)

        if self.update_mode_machine_ == True:
            self.lowCmdWriteThreadPtr.Start()

    def LowStateHandler(self, msg: LowState_):
        self.low_state = msg

        if self.update_mode_machine_ == False:
            self.mode_machine_ = self.low_state.mode_machine
            self.update_mode_machine_ = True
        
        self.counter_ +=1
        if (self.counter_ % 500 == 0) :
            self.counter_ = 0
            # Print current waist yaw angle and IMU data
            current_waist_yaw = self.low_state.motor_state[G1JointIndex.WaistYaw].q
            print(f"Current Waist Yaw: {current_waist_yaw * 180.0 / np.pi:.2f} degrees, IMU RPY: {self.low_state.imu_state.rpy}")

    def request_shutdown(self):
        """Request graceful shutdown"""
        if not self.shutdown_requested:
            self.shutdown_requested = True
            self.shutdown_start_time = self.time_
            # Store current positions at shutdown start
            if self.low_state is not None:
                for i in range(G1_NUM_MOTOR):
                    self.shutdown_positions[i] = self.low_state.motor_state[i].q
            print("Graceful shutdown initiated. Moving to zero posture...")

    def LowCmdWrite(self):
        self.time_ += self.control_dt_

        # Initialize all motor commands
        for i in range(G1_NUM_MOTOR):
            self.low_cmd.mode_pr = Mode.PR
            self.low_cmd.mode_machine = self.mode_machine_
            self.low_cmd.motor_cmd[i].mode = 1  # 1:Enable, 0:Disable
            self.low_cmd.motor_cmd[i].tau = 0.
            self.low_cmd.motor_cmd[i].dq = 0.
            self.low_cmd.motor_cmd[i].kp = Kp[i]
            self.low_cmd.motor_cmd[i].kd = Kd[i]

        if self.shutdown_requested:
            # [Shutdown Stage]: Gracefully return to zero posture and reduce stiffness
            shutdown_elapsed = self.time_ - self.shutdown_start_time
            
            if shutdown_elapsed < self.shutdown_duration:
                # Phase 1: Move to zero posture (first 2/3 of shutdown duration)
                position_phase_duration = self.shutdown_duration * 2.0 / 3.0
                if shutdown_elapsed < position_phase_duration:
                    ratio = np.clip(shutdown_elapsed / position_phase_duration, 0.0, 1.0)
                    # Smooth transition using cosine interpolation for more natural movement
                    smooth_ratio = (1.0 - np.cos(ratio * np.pi)) / 2.0
                    
                    for i in range(G1_NUM_MOTOR):
                        self.low_cmd.motor_cmd[i].q = (1.0 - smooth_ratio) * self.shutdown_positions[i]
                        self.low_cmd.motor_cmd[i].kp = Kp[i]
                        self.low_cmd.motor_cmd[i].kd = Kd[i]
                
                # Phase 2: Gradually reduce stiffness (last 1/3 of shutdown duration)
                else:
                    damping_phase_start = position_phase_duration
                    damping_elapsed = shutdown_elapsed - damping_phase_start
                    damping_duration = self.shutdown_duration - position_phase_duration
                    damping_ratio = np.clip(damping_elapsed / damping_duration, 0.0, 1.0)
                    
                    for i in range(G1_NUM_MOTOR):
                        self.low_cmd.motor_cmd[i].q = 0.0
                        # Gradually reduce stiffness to allow natural settling
                        self.low_cmd.motor_cmd[i].kp = Kp[i] * (1.0 - damping_ratio * 0.8)  # Reduce to 20% of original
                        self.low_cmd.motor_cmd[i].kd = Kd[i] * (1.0 - damping_ratio * 0.5)  # Reduce to 50% of original
                    
                    if self.counter_ % 250 == 0:  # Print every 0.5 seconds
                        print(f"Reducing stiffness... {damping_ratio*100:.1f}% complete")
            
            else:
                # Shutdown complete - keep motors enabled but with zero stiffness
                for i in range(G1_NUM_MOTOR):
                    self.low_cmd.motor_cmd[i].mode = 1  # Keep enabled
                    self.low_cmd.motor_cmd[i].q = 0.0
                    self.low_cmd.motor_cmd[i].kp = 0.0  # Zero stiffness
                    self.low_cmd.motor_cmd[i].kd = 0.1  # Minimal damping for stability
                
                print("Graceful shutdown complete. Motors in free mode.")
                return False  # Signal to stop the control loop
        
        elif self.time_ < self.duration_:
            # [Stage 1]: Move to zero posture smoothly
            for i in range(G1_NUM_MOTOR):
                ratio = np.clip(self.time_ / self.duration_, 0.0, 1.0)
                if self.low_state is not None:
                    self.low_cmd.motor_cmd[i].q = (1.0 - ratio) * self.low_state.motor_state[i].q
                else:
                    self.low_cmd.motor_cmd[i].q = 0.0

        else:
            # [Stage 2]: Waist Yaw rotation
            # Keep all other joints at zero position
            for i in range(G1_NUM_MOTOR):
                self.low_cmd.motor_cmd[i].q = 0.0

            # Calculate sinusoidal waist yaw motion
            t = self.time_ - self.duration_
            waist_yaw_des = self.max_yaw_angle * np.sin(2.0 * np.pi * t / self.rotation_period)
            
            # Apply waist yaw command
            self.low_cmd.motor_cmd[G1JointIndex.WaistYaw].q = waist_yaw_des
            
            # Print desired angle for debugging
            if self.counter_ % 500 == 0:
                print(f"Desired Waist Yaw: {waist_yaw_des * 180.0 / np.pi:.2f} degrees")

        # Calculate CRC and publish command
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher_.Write(self.low_cmd)
        return True  # Continue control loop

if __name__ == '__main__':

    print("WARNING: G1 Waist Yaw Rotation Example")
    print("This example will rotate the robot's waist yaw from -45 to +45 degrees continuously.")
    print("Please ensure there are no obstacles around the robot and that the robot is in a stable position.")
    print("The robot will first move to zero posture, then start waist yaw rotation.")
    input("Press Enter to continue...")

    if len(sys.argv)>1:
        ChannelFactoryInitialize(1, "lo") #sys.argv[1])
    else:
        ChannelFactoryInitialize(0)

    controller = WaistYawController()
    controller.Init()
    controller.Start()

    print("Waist Yaw rotation started. Press Ctrl+C to stop.")
    try:
        while True:        
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nInitiating graceful shutdown...")
        controller.request_shutdown()
        
        # Wait for graceful shutdown to complete
        shutdown_timeout = controller.shutdown_duration + 2.0  # Add 2 seconds buffer
        start_wait = time.time()
        
        while (time.time() - start_wait) < shutdown_timeout:
            if not controller.shutdown_requested or (time.time() - start_wait) > controller.shutdown_duration:
                break
            time.sleep(0.1)
        
        print("Shutdown complete. Exiting...")
        sys.exit(0)