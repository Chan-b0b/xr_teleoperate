import numpy as np
import threading
import time
from enum import IntEnum

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import ( LowCmd_  as hg_LowCmd, LowState_ as hg_LowState) # idl for g1, h1_2
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_go.msg.dds_ import ( LowCmd_  as go_LowCmd, LowState_ as go_LowState)  # idl for h1
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

# stand_q = [
#     -0.26773834, -0.02886438,  0.02314281,  0.51035547, -0.2644988,   0.02171616,
#     -0.23802385,  0.00666428, -0.00588036,  0.45418596, -0.25564903, -0.05142117,
#     -0.00171757,  0.,          0.,
#     0.2911973,   0.21536684, -0.02536267,  0.97964668,  0.06205654,  0.07514071, -0.0302031,
#     0.29247999, -0.21656477, 0.03466272,  0.97904754, -0.12390709,  0.0477674,   0.04607249
# ] lower
# stand_q = [
#     -0.071, 0.005,  0.008,  0.132, -0.072,   -0.00435,
#     -0.032,  0.009, 0.018,  0.126, -0.123, -0.01502,
#     -0.0,  0.,          0.,
#     0.2911973,   0.21536684, -0.02536267,  0.97964668,  0.06205654,  0.07514071, -0.0302031,
#     0.29247999, -0.21656477, 0.03466272,  0.97904754, -0.12390709,  0.0477674,   0.04607249
# ] # higher
stand_q = [
    -0.165, -0.007, -0.006, 0.317, -0.258, -0.061,
    -0.239, -0.061, -0.044, 0.373, -0.135, -0.001,
    -0.0,  0.,          0.,
    0.2911973,   0.21536684, -0.02536267,  0.97964668,  0.06205654,  0.07514071, -0.0302031,
    0.29247999, -0.21656477, 0.03466272,  0.97904754, -0.12390709,  0.0477674,   0.04607249
] # For tote pick up demo
stand_dq = [
    0.01542746, -0.00109083, -0.00685665, -0.00545415,  0.00538498, -0.00921441,
    0.01714163, -0.0141808,  -0.00685665, -0.01090831, -0.00652994, -0.00921766,
    -0.03942574, 0.,          0.,
    -0.0076699,  -0.01073787,  0.01687379,     0.,      -0.00306796, -0.00294524,  0.01079922,
    0.00613592,  0.00613592,  -0.01227185, -0.00613592, -0.01227185,  0.00490874, -0.00883573
]
stand_tau = [
    -5.81676149,   6.15234375,  -2.51686788, -13.62304688,   1.25451958, -1.86804092,
    5.59303999,  -6.6796875,    3.69140625,  -7.11914062,   3.93602324,  -2.33069181,
    0.279652,     0.,           0.,
    0.625,        1.875,        0.5625,     -0.6875,       0.25,   -0.234375,     0.14648438,
    0.8125,      -2.1875,     -0.5,   -0.375,       -0.1875,      -0.15625,     -0.15625]

left_arm_fix_q = [ 0, 0, 0, 0, 0, 0,
                   0, 0, 0, 0, 0, 0,
                   0, 0, 0,
    0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884]


import logging_mp
logger_mp = logging_mp.get_logger(__name__)

class G1_29_JointLegIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    kWaistYaw = 12
    kWaistRoll = 13
    kWaistPitch = 14

class G1_29_JointLegWOWaistIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

kTopicLowCommand_Debug  = "rt/lowcmd"
kTopicLowCommand_Motion = "rt/arm_sdk"
kTopicLowState = "rt/lowstate"

G1_29_Num_Motors = 35
G1_23_Num_Motors = 35
H1_2_Num_Motors = 35
H1_Num_Motors = 20
 

class MotorState:
    def __init__(self):
        self.q = None
        self.dq = None
        self.ddq = None
        self.tau = None

class G1_29_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(G1_29_Num_Motors)]

class G1_23_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(G1_23_Num_Motors)]

class H1_2_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(H1_2_Num_Motors)]

class H1_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(H1_Num_Motors)]

class DataBuffer:
    def __init__(self):
        self.data = None
        self.lock = threading.Lock()

    def GetData(self):
        with self.lock:
            return self.data

    def SetData(self, data):
        with self.lock:
            self.data = data

class G1_29_ArmController:
    def __init__(self, motion_mode = False, simulation_mode = False, left_fix = True):
        logger_mp.info("Initialize G1_29_ArmController...")
        self.left_fix = left_fix
        
        self.q_target = np.array([0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884, 
                                      0, 0, 0, 0, 0, 0, 0]) if self.left_fix else np.zeros(14)
        # self.q_target = np.zeros(14)
        # self.q_target[3] = 0.8
        # self.q_target[10] = 0.8
        self.q_target = np.array([ 1.4,  0.2, -0.00681,  -0.4,  0.11159,  0.02447,  0.00122,  1.4, -0.2, -0.002  , -0.4, -0.12921,  0.03798,  0.00199])

        self.tauff_target = np.zeros(14)
        self.dq_target = np.zeros(14)
        self.motion_mode = motion_mode
        self.simulation_mode = simulation_mode
        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.arm_velocity_limit = 20.0
        self.control_dt = 1.0 / 250.0

        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None

        # Waist Yaw rotation parameters
        self.waist_yaw_enabled = False
        self.waist_yaw_target = 0.0  # Target waist yaw angle in radians
        self.waist_yaw_start_angle = 0.0  # Starting angle for rotation
        self.waist_yaw_start_time = 0.0
        self.waist_yaw_duration = 2.0  # Default rotation duration in seconds
        self.waist_yaw_max_angle = np.pi * 90.0 / 180.0  # Max 90 degrees
        self.waist_yaw_rotation_active = False
        self.waist_yaw_cumulative_angle = 0.0  # Track cumulative rotation from initial position

        # Continuous rotation parameters
        self.waist_yaw_continuous_left = False  # Left pedal pressed
        self.waist_yaw_continuous_right = False  # Right pedal pressed
        self.waist_yaw_continuous_speed = np.deg2rad(45.0)  # 30 degrees per second
        self.waist_yaw_returning_home = False  # Returning to center position
        
        # Current time tracking
        self.current_time = 0.0

        # initialize lowcmd publisher and lowstate subscriber
        if self.simulation_mode:
            ChannelFactoryInitialize(1)
        else:
            ChannelFactoryInitialize(0)
            # motion 모드가 아닐 때 디버그 모드 전환
            if not motion_mode:
                msc = MotionSwitcherClient()
                msc.SetTimeout(2.0)
                msc.Init()
                msc.ReleaseMode()

        if self.motion_mode:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Motion, hg_LowCmd)
        else:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        while not self.lowstate_buffer.GetData():
            time.sleep(0.1)
            logger_mp.warning("[G1_29_ArmController] Waiting to subscribe dds...")
        logger_mp.info("[G1_29_ArmController] Subscribe dds ok.")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        logger_mp.info(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.info(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info("Lock all joints except two arms...\n")

        arm_indices = set(member.value for member in G1_29_JointArmIndex)
        for id in G1_29_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q  = self.all_motor_q[id]
        logger_mp.info("Lock OK!\n")

        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize G1_29_ArmController OK!\n")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_29_LowState()
                for id in range(G1_29_Num_Motors):
                    lowstate.motor_state[id].q  = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                    lowstate.motor_state[id].ddq = msg.motor_state[id].ddq
                    lowstate.motor_state[id].tau = msg.motor_state[id].tau_est
                self.lowstate_buffer.SetData(lowstate)
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_arm_q_target
    
    def LowCmdStandWrite(self):
        self.all_motor_q = self.get_current_motor_q()

        _time = 0.
        _delta_dt = 0.02
        _duration = 3.
        start_time = time.time()
        
        while _time <= _duration:
            for id in G1_29_JointLegIndex:
                self.msg.motor_cmd[id].tau = stand_tau[id]
                self.msg.motor_cmd[id].dq = stand_dq[id]
                # target - current
                delta = stand_q[id] - self.all_motor_q[id]
                self.msg.motor_cmd[id].q = self.all_motor_q[id] + delta * (_time / _duration)
            if self.left_fix == True:
                for id in G1_29_LeftJointArmIndex:
                    self.msg.motor_cmd[id].tau = stand_tau[id]
                    self.msg.motor_cmd[id].dq = stand_dq[id]
                    delta_arm = left_arm_fix_q[id] - self.all_motor_q[id]
                    self.msg.motor_cmd[id].q = self.all_motor_q[id] + delta_arm * (_time / _duration)

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            _time += _delta_dt
            time.sleep(0.01)

    def _ctrl_motor_state(self):

        self.LowCmdStandWrite()

        if self.motion_mode:
            self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = 1.0;

        while True:
            start_time = time.time()
            self.current_time = start_time

            with self.ctrl_lock:
                arm_q_target     = self.q_target
                arm_dq_target     = self.dq_target
                arm_tauff_target = self.tauff_target

            if self.simulation_mode:
                cliped_arm_q_target = arm_q_target
            else:
                cliped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit = self.arm_velocity_limit)

            # Set arm motor commands
            for idx, id in enumerate(G1_29_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = arm_dq_target[idx]
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx]   

            # Waist yaw control logic
            if self.waist_yaw_enabled:
                # Handle continuous rotation (pedal press)
                if self.waist_yaw_continuous_left or self.waist_yaw_continuous_right:
                    # Continuous rotation: update cumulative angle gradually
                    if self.waist_yaw_continuous_left:
                        angle_delta = self.waist_yaw_continuous_speed * self.control_dt
                        self.waist_yaw_cumulative_angle += angle_delta
                    elif self.waist_yaw_continuous_right:
                        angle_delta = -self.waist_yaw_continuous_speed * self.control_dt
                        self.waist_yaw_cumulative_angle += angle_delta
                    
                    # Apply angle limits
                    self.waist_yaw_cumulative_angle = np.clip(self.waist_yaw_cumulative_angle, 
                                                            -self.waist_yaw_max_angle, 
                                                             self.waist_yaw_max_angle)
                    
                    self.msg.motor_cmd[G1_29_JointIndex.kWaistYaw].q = self.waist_yaw_cumulative_angle
                    self.waist_yaw_target = self.waist_yaw_cumulative_angle
                
                elif self.waist_yaw_rotation_active:
                    # Handle discrete rotation or return to home
                    elapsed_time = self.current_time - self.waist_yaw_start_time
                    
                    if elapsed_time < self.waist_yaw_duration:
                        # Smooth interpolation using cosine function
                        ratio = elapsed_time / self.waist_yaw_duration
                        smooth_ratio = (1.0 - np.cos(ratio * np.pi)) / 2.0  # Cosine interpolation for smoothness
                        
                        current_waist_yaw = (self.waist_yaw_start_angle + 
                                           smooth_ratio * (self.waist_yaw_target - self.waist_yaw_start_angle))
                        
                        self.msg.motor_cmd[G1_29_JointIndex.kWaistYaw].q = current_waist_yaw
                    else:
                        # Rotation complete
                        self.msg.motor_cmd[G1_29_JointIndex.kWaistYaw].q = self.waist_yaw_target
                        self.waist_yaw_cumulative_angle = self.waist_yaw_target  # Update cumulative angle
                        self.waist_yaw_rotation_active = False
                        if self.waist_yaw_returning_home:
                            self.waist_yaw_returning_home = False
                            logger_mp.info("Waist yaw returned to home position (0°)")
                        else:
                            logger_mp.info(f"Waist yaw rotation completed. New cumulative angle: {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}°")
                else:
                    # Maintain target position
                    self.msg.motor_cmd[G1_29_JointIndex.kWaistYaw].q = self.waist_yaw_target
            else:
                # Default: maintain zero position when waist yaw is disabled
                self.msg.motor_cmd[G1_29_JointIndex.kWaistYaw].q = 0.0

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            if self._speed_gradual_max is True:
                t_elapsed = start_time - self._gradual_start_time
                self.arm_velocity_limit = 20.0 + (10.0 * min(1.0, t_elapsed / 5.0))

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)
            # logger_mp.debug(f"arm_velocity_limit:{self.arm_velocity_limit}")
            # logger_mp.debug(f"sleep_time:{sleep_time}")

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target
    
    def ctrl_dual_arm_with_dq(self, q_target, dq_target, tauff_target):
        '''Set control target values q, dq & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.dq_target = dq_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        return self.lowstate_subscriber.Read().mode_machine
    
    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointIndex])

    def get_current_leg_q(self):
        '''Return current state q of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointLegWOWaistIndex])
    def get_current_leg_dq(self):
        '''Return current state q of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in G1_29_JointLegWOWaistIndex])
    def get_current_leg_tau(self):
        '''Return current state tau of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].tau for id in G1_29_JointLegWOWaistIndex])
    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointArmIndex])
    
    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in G1_29_JointArmIndex])
    
    def get_current_dual_arm_ddq(self):
        '''Return current state ddq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].ddq for id in G1_29_JointArmIndex])
    
    def get_current_dual_arm_tau(self):
        '''Return current state tau of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].tau for id in G1_29_JointArmIndex])
    
    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        logger_mp.info("[G1_29_ArmController] ctrl_dual_arm_go_home start...")
        max_attempts = 100

        current_attempts = 0
        with self.ctrl_lock:
            # self.q_target = np.array([0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884, 
            #                           0, 0, 0, 0, 0, 0, 0]) if self.left_fix else np.zeros(14)
            # self.q_target = np.array([ 0.28395,  1.1, -0.00681,  0.96922,  0.11159,  0.02447,  0.00122,  0.28101, -1.1, -0.002,  0.96877, -0.12921,  0.03798,  0.00199])
            self.q_target = np.array([ 0,  1.2, 0,  -0.5,  0.11159,  0.02447,  0.00122,  0, -1.2, 0 , -0.5, -0.11159,  0.03798,  0.00199])

            self.tauff_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[G1_29_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

        current_attempts = 0
        with self.ctrl_lock:
            # self.q_target = np.array([0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884, 
            #                           0, 0, 0, 0, 0, 0, 0]) if self.left_fix else np.zeros(14)
            self.q_target = np.array([ 2.0,  0.5, 0,  -0.5,  0.11159,  0.02447,  0.00122,  2.0, -0.5, 0  , -0.5, -0.12921,  0.03798,  0.00199])

            self.tauff_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[G1_29_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

        current_attempts = 0
        with self.ctrl_lock:
            # self.q_target = np.array([0.072, 0.250, 0.397, 0.869, -0.012, -0.884, 0.2884, 
            #                           0, 0, 0, 0, 0, 0, 0]) if self.left_fix else np.zeros(14)
            self.q_target = np.array([ 0.28395,  0.13244, -0.00681,  0.96922,  0.11159,  0.02447,  0.00122,  0.28101, -0.12942, -0.002  ,  0.96877, -0.12921,  0.03798,  0.00199])

            # self.tauff_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[G1_29_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

    def speed_gradual_max(self, t = 5.0):
        '''Parameter t is the total time required for arms velocity to gradually increase to its maximum value, in seconds. The default is 5.0.'''
        self._gradual_start_time = time.time()
        self._gradual_time = t
        self._speed_gradual_max = True

    def speed_instant_max(self):
        '''set arms velocity to the maximum value immediately, instead of gradually increasing.'''
        self.arm_velocity_limit = 30.0

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            # Left arm
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            # Right arm
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,
        ]
        return motor_index.value in weak_motors
    
    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors

    def rotate_waist_yaw_left(self, angle_degrees=30.0, duration=2.0):
        '''Rotate waist yaw to the left by specified angle in degrees.
        
        Args:
            angle_degrees: Rotation angle in degrees (positive for left rotation)
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring left rotation command.")
            return
            
        # Stop any continuous rotation first
        self.stop_continuous_rotation()
        
        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, 0, self.waist_yaw_max_angle)
        
        # Update cumulative angle (positive for left rotation)
        new_cumulative_angle = self.waist_yaw_cumulative_angle + angle_rad
        
        # Start rotation from current cumulative position
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = new_cumulative_angle
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True
        
        logger_mp.info(f"Waist yaw left rotation started: {angle_degrees}° in {duration}s")
        logger_mp.info(f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {np.rad2deg(new_cumulative_angle):.2f}°")
    
    def rotate_waist_yaw_right(self, angle_degrees=30.0, duration=2.0):
        '''Rotate waist yaw to the right by specified angle in degrees.
        
        Args:
            angle_degrees: Rotation angle in degrees (positive for right rotation)
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring right rotation command.")
            return
            
        # Stop any continuous rotation first
        self.stop_continuous_rotation()
        
        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, 0, self.waist_yaw_max_angle)
        
        # Update cumulative angle (negative for right rotation)
        new_cumulative_angle = self.waist_yaw_cumulative_angle - angle_rad
        
        # Start rotation from current cumulative position
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = new_cumulative_angle
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True
        
        logger_mp.info(f"Waist yaw right rotation started: {angle_degrees}° in {duration}s")
        logger_mp.info(f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {np.rad2deg(new_cumulative_angle):.2f}°")
    
    def set_waist_yaw_angle(self, angle_degrees=0.0, duration=2.0):
        '''Set waist yaw to specific absolute angle in degrees.
        
        Args:
            angle_degrees: Target angle in degrees (0 is center position)
            duration: Duration of rotation in seconds
        '''
        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, -self.waist_yaw_max_angle, self.waist_yaw_max_angle)
        
        # Set target to absolute angle
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = angle_rad
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True
        
        logger_mp.info(f"Waist yaw set to absolute angle: {angle_degrees}° in {duration}s")
        logger_mp.info(f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {angle_degrees}°")
    
    def stop_waist_yaw_rotation(self):
        '''Stop waist yaw rotation and maintain current position.'''
        self.waist_yaw_rotation_active = False
        if self.all_motor_q is not None:
            self.waist_yaw_target = self.all_motor_q[G1_29_JointIndex.kWaistYaw]
        logger_mp.info("Waist yaw rotation stopped")
    
    def start_continuous_left_rotation(self):
        '''Start continuous left rotation (pedal pressed).'''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring continuous rotation command.")
            return
        
        # Only log when starting for the first time to avoid spam
        if not self.waist_yaw_continuous_left:
            logger_mp.info("Started continuous left rotation")
            
        self.waist_yaw_continuous_left = True
        self.waist_yaw_continuous_right = False
        self.waist_yaw_enabled = True
    
    def start_continuous_right_rotation(self):
        '''Start continuous right rotation (pedal pressed).'''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring continuous rotation command.")
            return
        
        # Only log when starting for the first time to avoid spam
        if not self.waist_yaw_continuous_right:
            logger_mp.info("Started continuous right rotation")
            
        self.waist_yaw_continuous_right = True
        self.waist_yaw_continuous_left = False
        self.waist_yaw_enabled = True
    
    def stop_continuous_rotation(self):
        '''Stop continuous rotation (pedal released).'''
        if self.waist_yaw_continuous_left or self.waist_yaw_continuous_right:
            self.waist_yaw_continuous_left = False
            self.waist_yaw_continuous_right = False
            logger_mp.info(f"Stopped continuous rotation at {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}°")
    
    def return_waist_yaw_to_center(self, duration=3.0):
        '''Return waist yaw to center position (0 degrees).
        
        Args:
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw operation in progress. Ignoring return to center command.")
            return
            
        # Stop any continuous rotation first
        self.stop_continuous_rotation()
        
        self.waist_yaw_returning_home = True
        self.set_waist_yaw_angle(0.0, duration)
        logger_mp.info("Returning waist yaw to center position (0°)")
    
    def disable_waist_yaw_control(self):
        '''Disable waist yaw control and return to zero position.'''
        self.waist_yaw_enabled = False
        self.waist_yaw_rotation_active = False
        self.waist_yaw_target = 0.0
        self.waist_yaw_cumulative_angle = 0.0  # Reset cumulative angle
        logger_mp.info("Waist yaw control disabled")
    
class G1_29_LeftJointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

class G1_29_JointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28

class G1_29_JointIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    kWaistYaw = 12
    kWaistRoll = 13
    kWaistPitch = 14

    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28
    
    # not used
    kNotUsedJoint0 = 29
    kNotUsedJoint1 = 30
    kNotUsedJoint2 = 31
    kNotUsedJoint3 = 32
    kNotUsedJoint4 = 33
    kNotUsedJoint5 = 34

class G1_23_ArmController:
    def __init__(self, motion_mode = False, simulation_mode = False):
        self.simulation_mode = simulation_mode
        self.motion_mode = motion_mode

        logger_mp.info("Initialize G1_23_ArmController...")
        self.q_target = np.zeros(10)
        self.tauff_target = np.zeros(10)

        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.arm_velocity_limit = 20.0
        self.control_dt = 1.0 / 250.0

        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None

        # initialize lowcmd publisher and lowstate subscriber
        if self.simulation_mode:
            ChannelFactoryInitialize(1)
        else:
            ChannelFactoryInitialize(0)
        
        if self.motion_mode:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Motion, hg_LowCmd)
        else:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        while not self.lowstate_buffer.GetData():
            time.sleep(0.1)
            logger_mp.warning("[G1_23_ArmController] Waiting to subscribe dds...")
        logger_mp.info("[G1_23_ArmController] Subscribe dds ok.")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        logger_mp.info(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.info(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info("Lock all joints except two arms...\n")

        arm_indices = set(member.value for member in G1_23_JointArmIndex)
        for id in G1_23_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q  = self.all_motor_q[id]
        logger_mp.info("Lock OK!\n")

        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize G1_23_ArmController OK!\n")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_23_LowState()
                for id in range(G1_23_Num_Motors):
                    lowstate.motor_state[id].q  = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                self.lowstate_buffer.SetData(lowstate)
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_arm_q_target

    def _ctrl_motor_state(self):
        if self.motion_mode:
            self.msg.motor_cmd[G1_23_JointIndex.kNotUsedJoint0].q = 1.0;

        while True:
            start_time = time.time()

            with self.ctrl_lock:
                arm_q_target     = self.q_target
                arm_tauff_target = self.tauff_target

            if self.simulation_mode:
                cliped_arm_q_target = arm_q_target
            else:
                cliped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit = self.arm_velocity_limit)

            for idx, id in enumerate(G1_23_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = 0
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx]      

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            if self._speed_gradual_max is True:
                t_elapsed = start_time - self._gradual_start_time
                self.arm_velocity_limit = 20.0 + (10.0 * min(1.0, t_elapsed / 5.0))

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)
            # logger_mp.debug(f"arm_velocity_limit:{self.arm_velocity_limit}")
            # logger_mp.debug(f"sleep_time:{sleep_time}")

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        return self.lowstate_subscriber.Read().mode_machine
    
    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_23_JointIndex])
    
    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_23_JointArmIndex])
    
    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in G1_23_JointArmIndex])
    
    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        logger_mp.info("[G1_23_ArmController] ctrl_dual_arm_go_home start...")
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(10)
            # self.tauff_target = np.zeros(10)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[G1_23_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[G1_23_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

    def speed_gradual_max(self, t = 5.0):
        '''Parameter t is the total time required for arms velocity to gradually increase to its maximum value, in seconds. The default is 5.0.'''
        self._gradual_start_time = time.time()
        self._gradual_time = t
        self._speed_gradual_max = True

    def speed_instant_max(self):
        '''set arms velocity to the maximum value immediately, instead of gradually increasing.'''
        self.arm_velocity_limit = 30.0

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_23_JointIndex.kLeftAnklePitch.value,
            G1_23_JointIndex.kRightAnklePitch.value,
            # Left arm
            G1_23_JointIndex.kLeftShoulderPitch.value,
            G1_23_JointIndex.kLeftShoulderRoll.value,
            G1_23_JointIndex.kLeftShoulderYaw.value,
            G1_23_JointIndex.kLeftElbow.value,
            # Right arm
            G1_23_JointIndex.kRightShoulderPitch.value,
            G1_23_JointIndex.kRightShoulderRoll.value,
            G1_23_JointIndex.kRightShoulderYaw.value,
            G1_23_JointIndex.kRightElbow.value,
        ]
        return motor_index.value in weak_motors
    
    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_23_JointIndex.kLeftWristRoll.value,
            G1_23_JointIndex.kRightWristRoll.value,
        ]
        return motor_index.value in wrist_motors

class G1_23_JointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26

class G1_23_JointIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    kWaistYaw = 12
    kWaistRollNotUsed = 13
    kWaistPitchNotUsed = 14

    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitchNotUsed = 20
    kLeftWristyawNotUsed = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitchNotUsed = 27
    kRightWristYawNotUsed = 28
    
    # not used
    kNotUsedJoint0 = 29
    kNotUsedJoint1 = 30
    kNotUsedJoint2 = 31
    kNotUsedJoint3 = 32
    kNotUsedJoint4 = 33
    kNotUsedJoint5 = 34

class H1_2_ArmController:
    def __init__(self, motion_mode=False, simulation_mode=False, left_fix = True):
        self.left_fix = left_fix
        self.simulation_mode = simulation_mode
        self.motion_mode = motion_mode

        logger_mp.info("Initialize H1_2_ArmController...")
        # self.q_target = np.zeros(14)
        self.q_target = np.array(
            [ 0.65, 0.2,  0.00681,  -0.4,  0.0,  0.0,  0.0,
           0.65, -0.2, -0.00681  , -0.4, -0.0,  0.0,  0.0])

        self.dq_target = np.zeros(14)
        self.tauff_target = np.zeros(14)

        self.kp_high = 300.0
        self.kd_high = 5.0
        self.kp_low = 160.0
        self.kd_low = 3.0
        self.kp_wrist = 50.0
        self.kd_wrist = 2.0

        self.all_motor_q = None
        self.arm_velocity_limit = 20.0
        self.control_dt = 1.0 / 250.0

        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None

        # Waist Yaw rotation parameters
        self.waist_yaw_enabled = False
        self.waist_yaw_target = 0.0  # Target waist yaw angle in radians
        self.waist_yaw_start_angle = 0.0  # Starting angle for rotation
        self.waist_yaw_start_time = 0.0
        self.waist_yaw_duration = 2.0  # Default rotation duration in seconds
        self.waist_yaw_max_angle = np.pi * 90.0 / 180.0  # Max 90 degrees
        self.waist_yaw_rotation_active = False
        self.waist_yaw_cumulative_angle = 0.0  # Track cumulative rotation from initial position

        # Continuous rotation parameters
        self.waist_yaw_continuous_left = False  # Left pedal pressed
        self.waist_yaw_continuous_right = False  # Right pedal pressed
        self.waist_yaw_continuous_speed = np.deg2rad(45.0)  # 30 degrees per second
        self.waist_yaw_returning_home = False  # Returning to center position

        # Current time tracking
        self.current_time = 0.0

        # initialize lowcmd publisher and lowstate subscriber
        if self.simulation_mode:
            ChannelFactoryInitialize(1)
        else:
            ChannelFactoryInitialize(0)
            # motion mode가 아닐 경우 디버그 모드 전환
            if not self.motion_mode:
                msc = MotionSwitcherClient()
                msc.SetTimeout(2.0)
                msc.Init()
                msc.ReleaseMode()

        if self.motion_mode:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Motion, hg_LowCmd)
        else:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        while not self.lowstate_buffer.GetData():
            time.sleep(0.1)
            logger_mp.warning("[H1_2_ArmController] Waiting to subscribe dds...")
        logger_mp.info("[H1_2_ArmController] Subscribe dds ok.")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        logger_mp.info(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.info(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info("Lock all joints except two arms...\n")

        arm_indices = set(member.value for member in H1_2_JointArmIndex)
        for id in H1_2_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q = self.all_motor_q[id]
        logger_mp.info("Lock OK!\n")

        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize H1_2_ArmController OK!\n")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = H1_2_LowState()
                for id in range(H1_2_Num_Motors):
                    lowstate.motor_state[id].q = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                    lowstate.motor_state[id].tau = msg.motor_state[id].tau_est
                self.lowstate_buffer.SetData(lowstate)
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_arm_q_target

    def _ctrl_motor_state(self):
        if self.motion_mode:
            self.msg.motor_cmd[H1_2_JointIndex.kNotUsedJoint0].q = 1.0;

        while True:
            start_time = time.time()
            self.current_time = start_time

            with self.ctrl_lock:
                arm_q_target = self.q_target
                arm_dq_target = self.dq_target
                arm_tauff_target = self.tauff_target

            if self.simulation_mode:
                cliped_arm_q_target = arm_q_target
            else:
                cliped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit=self.arm_velocity_limit)

            for idx, id in enumerate(H1_2_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = arm_dq_target[idx]
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx]

            # Waist yaw control logic
            if self.waist_yaw_enabled:
                # Handle continuous rotation (pedal press)
                if self.waist_yaw_continuous_left or self.waist_yaw_continuous_right:
                    # Continuous rotation: update cumulative angle gradually
                    if self.waist_yaw_continuous_left:
                        angle_delta = self.waist_yaw_continuous_speed * self.control_dt
                        self.waist_yaw_cumulative_angle += angle_delta
                    elif self.waist_yaw_continuous_right:
                        angle_delta = -self.waist_yaw_continuous_speed * self.control_dt
                        self.waist_yaw_cumulative_angle += angle_delta

                    # Apply angle limits
                    self.waist_yaw_cumulative_angle = np.clip(self.waist_yaw_cumulative_angle,
                                                              -self.waist_yaw_max_angle,
                                                              self.waist_yaw_max_angle)

                    self.msg.motor_cmd[H1_2_JointIndex.kWaistYaw].q = self.waist_yaw_cumulative_angle
                    self.waist_yaw_target = self.waist_yaw_cumulative_angle

                elif self.waist_yaw_rotation_active:
                    # Handle discrete rotation or return to home
                    elapsed_time = self.current_time - self.waist_yaw_start_time

                    if elapsed_time < self.waist_yaw_duration:
                        # Smooth interpolation using cosine function
                        ratio = elapsed_time / self.waist_yaw_duration
                        smooth_ratio = (1.0 - np.cos(ratio * np.pi)) / 2.0  # Cosine interpolation for smoothness

                        current_waist_yaw = (self.waist_yaw_start_angle +
                                             smooth_ratio * (self.waist_yaw_target - self.waist_yaw_start_angle))

                        self.msg.motor_cmd[H1_2_JointIndex.kWaistYaw].q = current_waist_yaw
                    else:
                        # Rotation complete
                        self.msg.motor_cmd[H1_2_JointIndex.kWaistYaw].q = self.waist_yaw_target
                        self.waist_yaw_cumulative_angle = self.waist_yaw_target  # Update cumulative angle
                        self.waist_yaw_rotation_active = False
                        if self.waist_yaw_returning_home:
                            self.waist_yaw_returning_home = False
                            logger_mp.info("Waist yaw returned to home position (0°)")
                        else:
                            logger_mp.info(
                                f"Waist yaw rotation completed. New cumulative angle: {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}°")
                else:
                    # Maintain target position
                    self.msg.motor_cmd[H1_2_JointIndex.kWaistYaw].q = self.waist_yaw_target
            else:
                # Default: maintain zero position when waist yaw is disabled
                self.msg.motor_cmd[H1_2_JointIndex.kWaistYaw].q = 0.0

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            if self._speed_gradual_max is True:
                t_elapsed = start_time - self._gradual_start_time
                self.arm_velocity_limit = 20.0 + (10.0 * min(1.0, t_elapsed / 5.0))

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)
            # logger_mp.debug(f"arm_velocity_limit:{self.arm_velocity_limit}")
            # logger_mp.debug(f"sleep_time:{sleep_time}")

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def ctrl_dual_arm_with_dq(self, q_target, dq_target, tauff_target):
        '''Set control target values q, dq & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.dq_target = dq_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        return self.lowstate_subscriber.Read().mode_machine

    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in H1_2_JointIndex])

    def get_current_leg_q(self):
        '''Return current state q of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in H1_2_JointLegWOWaistIndex])
    def get_current_leg_dq(self):
        '''Return current state q of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in H1_2_JointLegWOWaistIndex])
    def get_current_leg_tau(self):
        '''Return current state tau of all leg motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].tau for id in H1_2_JointLegWOWaistIndex])

    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in H1_2_JointArmIndex])
    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in H1_2_JointArmIndex])
    def get_current_dual_arm_ddq(self):
        '''Return current state ddq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].ddq for id in H1_2_JointArmIndex])
    def get_current_dual_arm_tau(self):
        '''Return current state tau of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].tau for id in H1_2_JointArmIndex])

    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        logger_mp.info("[H1_2_ArmController] ctrl_dual_arm_go_home start...")
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(14)
            # self.tauff_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[H1_2_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[H1_2_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)
        logger_mp.info("[H1_2_ArmController] ctrl_dual_arm_go_home end...")

    def speed_gradual_max(self, t=5.0):
        '''Parameter t is the total time required for arms velocity to gradually increase to its maximum value, in seconds. The default is 5.0.'''
        self._gradual_start_time = time.time()
        self._gradual_time = t
        self._speed_gradual_max = True

    def speed_instant_max(self):
        '''set arms velocity to the maximum value immediately, instead of gradually increasing.'''
        self.arm_velocity_limit = 30.0

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            H1_2_JointIndex.kLeftAnkle.value,
            H1_2_JointIndex.kRightAnkle.value,
            # Left arm
            H1_2_JointIndex.kLeftShoulderPitch.value,
            H1_2_JointIndex.kLeftShoulderRoll.value,
            H1_2_JointIndex.kLeftShoulderYaw.value,
            H1_2_JointIndex.kLeftElbowPitch.value,
            # Right arm
            H1_2_JointIndex.kRightShoulderPitch.value,
            H1_2_JointIndex.kRightShoulderRoll.value,
            H1_2_JointIndex.kRightShoulderYaw.value,
            H1_2_JointIndex.kRightElbowPitch.value,
        ]
        return motor_index.value in weak_motors

    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            H1_2_JointIndex.kLeftElbowRoll.value,
            H1_2_JointIndex.kLeftWristPitch.value,
            H1_2_JointIndex.kLeftWristyaw.value,
            H1_2_JointIndex.kRightElbowRoll.value,
            H1_2_JointIndex.kRightWristPitch.value,
            H1_2_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors

    def rotate_waist_yaw_left(self, angle_degrees=30.0, duration=2.0):
        '''Rotate waist yaw to the left by specified angle in degrees.

        Args:
            angle_degrees: Rotation angle in degrees (positive for left rotation)
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring left rotation command.")
            return

        # Stop any continuous rotation first
        self.stop_continuous_rotation()

        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, 0, self.waist_yaw_max_angle)

        # Update cumulative angle (positive for left rotation)
        new_cumulative_angle = self.waist_yaw_cumulative_angle + angle_rad

        # Start rotation from current cumulative position
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = new_cumulative_angle
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True

        logger_mp.info(f"Waist yaw left rotation started: {angle_degrees}° in {duration}s")
        logger_mp.info(
            f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {np.rad2deg(new_cumulative_angle):.2f}°")

    def rotate_waist_yaw_right(self, angle_degrees=30.0, duration=2.0):
        '''Rotate waist yaw to the right by specified angle in degrees.

        Args:
            angle_degrees: Rotation angle in degrees (positive for right rotation)
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring right rotation command.")
            return

        # Stop any continuous rotation first
        self.stop_continuous_rotation()

        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, 0, self.waist_yaw_max_angle)

        # Update cumulative angle (negative for right rotation)
        new_cumulative_angle = self.waist_yaw_cumulative_angle - angle_rad

        # Start rotation from current cumulative position
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = new_cumulative_angle
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True

        logger_mp.info(f"Waist yaw right rotation started: {angle_degrees}° in {duration}s")
        logger_mp.info(
            f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {np.rad2deg(new_cumulative_angle):.2f}°")

    def set_waist_yaw_angle(self, angle_degrees=0.0, duration=2.0):
        '''Set waist yaw to specific absolute angle in degrees.

        Args:
            angle_degrees: Target angle in degrees (0 is center position)
            duration: Duration of rotation in seconds
        '''
        angle_rad = np.deg2rad(angle_degrees)
        angle_rad = np.clip(angle_rad, -self.waist_yaw_max_angle, self.waist_yaw_max_angle)

        # Set target to absolute angle
        self.waist_yaw_start_angle = self.waist_yaw_cumulative_angle
        self.waist_yaw_target = angle_rad
        self.waist_yaw_start_time = self.current_time
        self.waist_yaw_duration = duration
        self.waist_yaw_rotation_active = True
        self.waist_yaw_enabled = True

        logger_mp.info(f"Waist yaw set to absolute angle: {angle_degrees}° in {duration}s")
        logger_mp.info(f"From cumulative {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}° to {angle_degrees}°")

    def stop_waist_yaw_rotation(self):
        '''Stop waist yaw rotation and maintain current position.'''
        self.waist_yaw_rotation_active = False
        if self.all_motor_q is not None:
            self.waist_yaw_target = self.all_motor_q[G1_29_JointIndex.kWaistYaw]
        logger_mp.info("Waist yaw rotation stopped")

    def start_continuous_left_rotation(self):
        '''Start continuous left rotation (pedal pressed).'''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring continuous rotation command.")
            return

        # Only log when starting for the first time to avoid spam
        if not self.waist_yaw_continuous_left:
            logger_mp.info("Started continuous left rotation")

        self.waist_yaw_continuous_left = True
        self.waist_yaw_continuous_right = False
        self.waist_yaw_enabled = True

    def start_continuous_right_rotation(self):
        '''Start continuous right rotation (pedal pressed).'''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw rotation in progress. Ignoring continuous rotation command.")
            return

        # Only log when starting for the first time to avoid spam
        if not self.waist_yaw_continuous_right:
            logger_mp.info("Started continuous right rotation")

        self.waist_yaw_continuous_right = True
        self.waist_yaw_continuous_left = False
        self.waist_yaw_enabled = True

    def stop_continuous_rotation(self):
        '''Stop continuous rotation (pedal released).'''
        if self.waist_yaw_continuous_left or self.waist_yaw_continuous_right:
            self.waist_yaw_continuous_left = False
            self.waist_yaw_continuous_right = False
            logger_mp.info(f"Stopped continuous rotation at {np.rad2deg(self.waist_yaw_cumulative_angle):.2f}°")

    def return_waist_yaw_to_center(self, duration=3.0):
        '''Return waist yaw to center position (0 degrees).

        Args:
            duration: Duration of rotation in seconds
        '''
        if self.waist_yaw_rotation_active or self.waist_yaw_returning_home:
            logger_mp.warning("Waist yaw operation in progress. Ignoring return to center command.")
            return

        # Stop any continuous rotation first
        self.stop_continuous_rotation()

        self.waist_yaw_returning_home = True
        self.set_waist_yaw_angle(0.0, duration)
        logger_mp.info("Returning waist yaw to center position (0°)")

    def disable_waist_yaw_control(self):
        '''Disable waist yaw control and return to zero position.'''
        self.waist_yaw_enabled = False
        self.waist_yaw_rotation_active = False
        self.waist_yaw_target = 0.0
        self.waist_yaw_cumulative_angle = 0.0  # Reset cumulative angle
        logger_mp.info("Waist yaw control disabled")
    
class H1_2_JointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 13
    kLeftShoulderRoll = 14
    kLeftShoulderYaw = 15
    kLeftElbowPitch = 16
    kLeftElbowRoll = 17
    kLeftWristPitch = 18
    kLeftWristyaw = 19

    # Right arm
    kRightShoulderPitch = 20
    kRightShoulderRoll = 21
    kRightShoulderYaw = 22
    kRightElbowPitch = 23
    kRightElbowRoll = 24
    kRightWristPitch = 25
    kRightWristYaw = 26

class H1_2_JointIndex(IntEnum):
    # Left leg
    kLeftHipYaw = 0
    kLeftHipRoll = 1
    kLeftHipPitch = 2
    kLeftKnee = 3
    kLeftAnkle = 4
    kLeftAnkleRoll = 5
    # Right leg
    kRightHipYaw = 6
    kRightHipRoll = 7
    kRightHipPitch = 8
    kRightKnee = 9
    kRightAnkle = 10
    kRightAnkleRoll = 11
    # waist
    kWaistYaw = 12
    # Left arm
    kLeftShoulderPitch = 13
    kLeftShoulderRoll = 14
    kLeftShoulderYaw = 15
    kLeftElbowPitch = 16
    kLeftElbowRoll = 17
    kLeftWristPitch = 18
    kLeftWristyaw = 19
    # Right arm
    kRightShoulderPitch = 20
    kRightShoulderRoll = 21
    kRightShoulderYaw = 22
    kRightElbowPitch = 23
    kRightElbowRoll = 24
    kRightWristPitch = 25
    kRightWristYaw = 26
    # not used
    kNotUsedJoint0 = 27
    kNotUsedJoint1 = 28
    kNotUsedJoint2 = 29
    kNotUsedJoint3 = 30
    kNotUsedJoint4 = 31
    kNotUsedJoint5 = 32
    kNotUsedJoint6 = 33
    kNotUsedJoint7 = 34

class H1_2_JointLegIndex(IntEnum):
    # Left leg
    kLeftHipYaw = 0
    kLeftHipRoll = 1
    kLeftHipPitch = 2
    kLeftKnee = 3
    kLeftAnkle = 4
    kLeftAnkleRoll = 5
    # Right leg
    kRightHipYaw = 6
    kRightHipRoll = 7
    kRightHipPitch = 8
    kRightKnee = 9
    kRightAnkle = 10
    kRightAnkleRoll = 11
    # waist
    kWaistYaw = 12

class H1_2_JointLegWOWaistIndex(IntEnum):
    # Left leg
    kLeftHipYaw = 0
    kLeftHipRoll = 1
    kLeftHipPitch = 2
    kLeftKnee = 3
    kLeftAnkle = 4
    kLeftAnkleRoll = 5
    # Right leg
    kRightHipYaw = 6
    kRightHipRoll = 7
    kRightHipPitch = 8
    kRightKnee = 9
    kRightAnkle = 10
    kRightAnkleRoll = 11

if __name__ == "__main__":
    from robot_arm_ik import G1_29_ArmIK, G1_23_ArmIK, H1_2_ArmIK, H1_ArmIK
    import pinocchio as pin 

    arm_ik = G1_29_ArmIK(Unit_Test = True, Visualization = False)
    arm = G1_29_ArmController(simulation_mode=True)
    # arm_ik = G1_23_ArmIK(Unit_Test = True, Visualization = False)
    # arm = G1_23_ArmController()
    # arm_ik = H1_2_ArmIK(Unit_Test = True, Visualization = False)
    # arm = H1_2_ArmController()
    # arm_ik = H1_ArmIK(Unit_Test = True, Visualization = True)
    # arm = H1_ArmController()

    # initial positon
    L_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.25, +0.25, 0.1]),
    )

    R_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.25, -0.25, 0.1]),
    )

    rotation_speed = 0.005  # Rotation speed in radians per iteration

    user_input = input("Please enter the start signal (enter 's' to start the subsequent program): \n")
    if user_input.lower() == 's':
        step = 0
        arm.speed_gradual_max()
        
        print("\nWaist Yaw Test Commands:")
        print("During teleop, you can test waist yaw rotation by typing these commands in another terminal:")
        print("Left rotation:   arm.rotate_waist_yaw_left(30.0, 2.0)")
        print("Right rotation:  arm.rotate_waist_yaw_right(30.0, 2.0)")
        print("Set angle:       arm.set_waist_yaw_angle(15.0, 2.0)")
        print("Stop rotation:   arm.stop_waist_yaw_rotation()")
        print("Disable control: arm.disable_waist_yaw_control()")
        print("\nStarting teleop with waist yaw support...\n")
        
        # Enable waist yaw control
        arm.waist_yaw_enabled = True
        
        while True:
            if step <= 120:
                angle = rotation_speed * step
                L_quat = pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)  # y axis
                R_quat = pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))  # z axis

                L_tf_target.translation += np.array([0.001,  0.001, 0.001])
                R_tf_target.translation += np.array([0.001, -0.001, 0.001])
                
                # Test waist yaw rotation automatically every 50 steps
                if step == 50:
                    arm.rotate_waist_yaw_left(20.0, 1.5)
                    print("Auto test: Rotating waist yaw left 20°")
                elif step == 100:
                    arm.rotate_waist_yaw_right(40.0, 2.0)
                    print("Auto test: Rotating waist yaw right 40°")
            else:
                angle = rotation_speed * (240 - step)
                L_quat = pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)  # y axis
                R_quat = pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))  # z axis

                L_tf_target.translation -= np.array([0.001,  0.001, 0.001])
                R_tf_target.translation -= np.array([0.001, -0.001, 0.001])
                
                # Test return to center
                if step == 180:
                    arm.set_waist_yaw_angle(0.0, 2.0)
                    print("Auto test: Returning to center position")

            L_tf_target.rotation = L_quat.toRotationMatrix()
            R_tf_target.rotation = R_quat.toRotationMatrix()

            current_lr_arm_q  = arm.get_current_dual_arm_q()
            current_lr_arm_dq = arm.get_current_dual_arm_dq()

            sol_q, sol_tauff = arm_ik.solve_ik(L_tf_target.homogeneous, R_tf_target.homogeneous, current_lr_arm_q, current_lr_arm_dq)

            arm.ctrl_dual_arm(sol_q, sol_tauff)

            step += 1
            if step > 240:
                step = 0
            time.sleep(0.01)