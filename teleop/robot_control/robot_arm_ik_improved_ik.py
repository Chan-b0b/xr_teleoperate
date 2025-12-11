import casadi                                                                       
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin                             
import time
from pinocchio import casadi as cpin    
from pinocchio.visualize import MeshcatVisualizer   
import os
import sys
import logging_mp
logger_mp = logging_mp.get_logger(__name__)
parent2_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(parent2_dir)

from teleop.utils.weighted_moving_filter import WeightedMovingFilter

class G1_29_ArmIK_Improved:
    def __init__(self, Unit_Test = False, Visualization = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        if not self.Unit_Test:
            self.robot = pin.RobotWrapper.BuildFromURDF('../assets/g1/g1_body29_hand14.urdf', '../assets/g1/')
        else:
            self.robot = pin.RobotWrapper.BuildFromURDF('../../assets/g1/g1_body29_hand14.urdf', '../../assets/g1/') # for test

        self.mixed_jointsToLockIDs = [
                                        "left_hip_pitch_joint" ,
                                        "left_hip_roll_joint" ,
                                        "left_hip_yaw_joint" ,
                                        "left_knee_joint" ,
                                        "left_ankle_pitch_joint" ,
                                        "left_ankle_roll_joint" ,
                                        "right_hip_pitch_joint" ,
                                        "right_hip_roll_joint" ,
                                        "right_hip_yaw_joint" ,
                                        "right_knee_joint" ,
                                        "right_ankle_pitch_joint" ,
                                        "right_ankle_roll_joint" ,
                                        "waist_yaw_joint" ,
                                        "waist_roll_joint" ,
                                        "waist_pitch_joint" ,
                                        
                                        "left_hand_thumb_0_joint" ,
                                        "left_hand_thumb_1_joint" ,
                                        "left_hand_thumb_2_joint" ,
                                        "left_hand_middle_0_joint" ,
                                        "left_hand_middle_1_joint" ,
                                        "left_hand_index_0_joint" ,
                                        "left_hand_index_1_joint" ,
                                        
                                        "right_hand_thumb_0_joint" ,
                                        "right_hand_thumb_1_joint" ,
                                        "right_hand_thumb_2_joint" ,
                                        "right_hand_index_0_joint" ,
                                        "right_hand_index_1_joint" ,
                                        "right_hand_middle_0_joint",
                                        "right_hand_middle_1_joint"
                                    ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0.0] * self.robot.model.nq),
        )

        self.reduced_robot.model.addFrame(
            pin.Frame('L_ee',
                      self.reduced_robot.model.getJointId('left_wrist_yaw_joint'),
                      pin.SE3(np.eye(3),
                              np.array([0.05,0,0]).T),
                      pin.FrameType.OP_FRAME)
        )
        
        self.reduced_robot.model.addFrame(
            pin.Frame('R_ee',
                      self.reduced_robot.model.getJointId('right_wrist_yaw_joint'),
                      pin.SE3(np.eye(3),
                              np.array([0.05,0,0]).T),
                      pin.FrameType.OP_FRAME)
        )

        # for i in range(self.reduced_robot.model.nframes):
        #     frame = self.reduced_robot.model.frames[i]
        #     frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #     logger_mp.debug(f"Frame ID: {frame_id}, Name: {frame.name}")
        # for idx, name in enumerate(self.reduced_robot.model.names):
        #     logger_mp.debug(f"{idx}: {name}")

        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1) 
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the hand joint ID and define the error function
        self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")


        joint_names = [self.reduced_robot.model.names[i] for i in range(1, self.reduced_robot.model.njoints)]
        self.left_roll_idx = joint_names.index("left_shoulder_roll_joint") 
        self.right_roll_idx = joint_names.index("right_shoulder_roll_joint") 

        self.left_yaw_idx = joint_names.index("left_shoulder_yaw_joint") 
        self.right_yaw_idx = joint_names.index("right_shoulder_yaw_joint") 

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3,3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3,3]
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3,:3].T),
                    cpin.log3(self.cdata.oMf[self.R_hand_id].rotation @ self.cTf_r[:3,:3].T)
                )
            ],
        )


        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        self.max_shoulder_roll_cost = casadi.sumsqr(self.var_q[self.left_roll_idx]) + casadi.sumsqr(self.var_q[self.right_roll_idx])
        self.max_shoulder_yaw_cost = casadi.sumsqr(self.var_q[self.left_yaw_idx]) + casadi.sumsqr(self.var_q[self.right_yaw_idx])
        
        self.reduced_robot.model.upperPositionLimit[joint_names.index("right_shoulder_pitch_joint")] = 0.8
        self.reduced_robot.model.upperPositionLimit[joint_names.index("left_shoulder_pitch_joint")] = 0.8
        self.reduced_robot.model.lowerPositionLimit[joint_names.index("right_shoulder_pitch_joint")] = -0.8
        self.reduced_robot.model.lowerPositionLimit[joint_names.index("left_shoulder_pitch_joint")] = -0.8
                
        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )

        self.translational_cost_coef = 40
        self.rotation_cost_coef = 20
        self.regularization_cost_coef = 0.002
        self.smooth_cost_coef = 0.001
        self.max_shoulder_roll_cost_coef = -0.2
        self.max_shoulder_yaw_cost_coef = -2

        self.opti.minimize(self.translational_cost_coef * self.translational_cost
        + self.rotation_cost_coef * self.rotation_cost
        + self.regularization_cost_coef * self.regularization_cost 
        + self.smooth_cost_coef * self.smooth_cost 
        - self.max_shoulder_roll_cost_coef * self.max_shoulder_roll_cost
        - self.max_shoulder_yaw_cost_coef * self.max_shoulder_yaw_cost)

        opts = {
            'ipopt':{
                'print_level':0,
                'max_iter':50,
                'tol':1e-6
            },
            'print_time':False,# print or not
            'calc_lam_p':False # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
        }
        self.opti.solver("ipopt", opts)

        # 기본 상태 변수들
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), 14)
        
        # 속도 계산을 위한 개선된 변수들
        self.prev_time = None  # 첫 번째 호출에서 초기화
        self.prev_velocity = None
        self.velocity_filter = WeightedMovingFilter(np.array([0.5, 0.3, 0.2]), 14)
        self.target_dt = 1.0 / 30.0  # 30Hz = 0.033초
        self.max_dt = 1.0 / 10.0     # 최대 dt 제한 (10Hz)
        self.min_dt = 1.0 / 100.0    # 최소 dt 제한 (100Hz)
        self.is_first_call = True    # 첫 번째 호출 플래그
        
        # Low Pass 필터 파라미터들
        self.alpha = 0.05  # 기본 지수 평활 계수
        self.velocity_buffer = []  # 버터워스 필터용
        self.buffer_size = 5
        
        # 관절별 alpha 값 설정 (G1_29 기준)
        self.setup_joint_specific_alphas()
        
        # 필터 설정
        self.filter_type = "exponential"  # 기본 필터 타입
        self.beta = 0.2  # 이중 지수 평활화를 위한 beta 계수
        self.window_size = 5  # 이동 평균 윈도우 크기
        self.weighted_filter = None  # WeightedMovingFilter 인스턴스
        
        # 필터 상태 변수들
        self.prev_q = None
        self.prev_v = None
        self.trend_q = None
        self.trend_v = None
        self.q_history = []
        self.v_history = []
        
        self.vis = None

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
            self.vis.initViewer(open=True) 
            self.vis.loadViewerModel("pinocchio") 
            self.vis.displayFrames(True, frame_ids=[107, 108], axis_length = 0.15, axis_width = 5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target', 'R_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )

    def setup_joint_specific_alphas(self):
        """
        관절별 alpha 값 설정
        - 손목 관절: 낮은 alpha (더 부드러운 필터링)
        - 어깨/팔꿈치: 높은 alpha (더 빠른 반응)
        """
        # G1_29 관절 인덱스 (14개 관절)
        # [0:7] 왼팔: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, 
        #              wrist_roll, wrist_pitch, wrist_yaw
        # [7:14] 오른팔: 동일한 순서
        
        self.joint_alphas = np.full(14, self.alpha)  # 기본값으로 초기화
        
        # 손목 관절 인덱스 (robot_arm.py의 _Is_wrist_motor 참조)
        wrist_indices = [
            4, 5, 6,    # 왼쪽: wrist_roll, wrist_pitch, wrist_yaw
            11, 12, 13  # 오른쪽: wrist_roll, wrist_pitch, wrist_yaw
        ]
        
        # 어깨/팔꿈치 관절 인덱스
        shoulder_elbow_indices = [
            0, 1, 2, 3,    # 왼쪽: shoulder_pitch, roll, yaw, elbow
            7, 8, 9, 10    # 오른쪽: shoulder_pitch, roll, yaw, elbow
        ]
        
        # 관절별 alpha 값 설정
        wrist_alpha = 0.5       # 손목: 빠른 반응
        shoulder_elbow_alpha = 0.2  # 어깨/팔꿈치: 부드러운 필터링
        
        for idx in wrist_indices:
            self.joint_alphas[idx] = wrist_alpha
            
        for idx in shoulder_elbow_indices:
            self.joint_alphas[idx] = shoulder_elbow_alpha
            
        logger_mp.info(f"Joint-specific alphas initialized:")
        logger_mp.info(f"  Wrist joints: {wrist_alpha}")
        logger_mp.info(f"  Shoulder/Elbow joints: {shoulder_elbow_alpha}")
        logger_mp.info(f"  Alpha array: {self.joint_alphas}")

    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.60, robot_arm_length=0.75):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose
    
    def get_current_quat(self, current_lr_arm_motor_q):
        """
        현재 관절 각도에서 손목 쿼터니언 추출
        
        Args:
            current_lr_arm_motor_q: 현재 관절 각도
            
        Returns:
            left_wrist_quat: 왼쪽 손목 쿼터니언
            right_wrist_quat: 오른쪽 손목 쿼터니언
        """
        model = self.reduced_robot.model
        data = model.createData()
        L_ee_id = model.getFrameId("L_ee")
        R_ee_id = model.getFrameId("R_ee")
        pin.forwardKinematics(model, data, current_lr_arm_motor_q)
        pin.updateFramePlacements(model, data)

        left_arm_pose_SE3 = data.oMf[L_ee_id]
        right_arm_pose_SE3 = data.oMf[R_ee_id]
        left_arm_pose = left_arm_pose_SE3.homogeneous
        right_arm_pose = right_arm_pose_SE3.homogeneous
        return left_arm_pose, right_arm_pose
    
    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q=None, current_lr_arm_motor_dq=None):
        """
        개선된 역기구학 해결 함수 - 속도와 동역학을 포함
        
        Args:
            left_wrist: 왼쪽 손목 목표 변환 행렬 (4x4)
            right_wrist: 오른쪽 손목 목표 변환 행렬 (4x4)
            current_lr_arm_motor_q: 현재 관절 각도 (선택적)
            current_lr_arm_motor_dq: 현재 관절 속도 (선택적)
            
        Returns:
            sol_q: 계산된 관절 각도
            sol_tauff: 필요한 토크 (동역학 포함)
            sol_velocity_filtered: 필터링된 관절 속도
        """
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        # left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data)

        try:
            sol = self.opti.solve()
            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            # 개선된 속도 계산 로직
            current_time = time.time()
            
            if self.is_first_call:
                # 첫 번째 호출: dt를 목표값으로 설정
                dt = self.target_dt
                self.prev_time = current_time
                self.is_first_call = False
                sol_velocity_filtered = np.zeros(self.reduced_robot.model.nv)
                logger_mp.info(f"First IK call - using target dt: {dt:.4f}s (30Hz)")
            else:
                # 실제 dt 계산
                dt = current_time - self.prev_time
                
                # dt 유효성 검사 및 보정
                if dt <= self.min_dt:
                    # logger_mp.warning(f"dt too small: {dt:.4f}s, using target dt: {self.target_dt:.4f}s")
                    dt = self.target_dt
                elif dt > self.max_dt:
                    logger_mp.warning(f"dt too large: {dt:.4f}s, using target dt: {self.target_dt:.4f}s")
                    dt = self.target_dt
                
                # 속도 계산
                if current_lr_arm_motor_dq is not None:
                    # 센서 데이터가 있으면 우선 사용
                    sol_velocity_raw = current_lr_arm_motor_dq
                    logger_mp.debug("Using sensor velocity data")
                else:
                    # 수치 미분으로 속도 계산
                    sol_velocity_raw = (sol_q - self.init_data) / dt
                    logger_mp.debug(f"Computed velocity via numerical differentiation (dt={dt:.4f}s)")
                
                # Low Pass 필터 적용 - 관절별 alpha 값 사용
                # 위치와 속도를 함께 필터링
                
                # 방법 1: 단순 지수 평활 (기본, 빠름) - 관절별 alpha 적용
                sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                    sol_q, sol_velocity_raw)
                
                # 다른 필터 방법들 (필요시 위 코드를 주석하고 아래 중 선택)
                # self.filter_type = "double_exponential"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)
                
                # self.filter_type = "moving_average"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)
                
                # self.filter_type = "adaptive"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)
                
                # 필터링된 위치 값 사용
                sol_q = sol_q_filtered
            
            # 가속도 계산
            if self.prev_velocity is not None and dt > 0:
                sol_acceleration = (sol_velocity_filtered - self.prev_velocity) / dt
                logger_mp.debug(f"Computed acceleration (max: {np.max(np.abs(sol_acceleration)):.3f})")
            else:
                sol_acceleration = np.zeros(self.reduced_robot.model.nv)
                logger_mp.debug("Using zero acceleration")
            
            # 완전한 동역학 계산: τ = M(q)q̈ + C(q,q̇)q̇ + G(q)
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, 
                               sol_q, sol_velocity_filtered, sol_acceleration)
            
            # 상태 업데이트
            self.init_data = sol_q.copy()
            self.prev_time = current_time
            self.prev_velocity = sol_velocity_filtered.copy()

            if self.Visualization:
                self.vis.display(sol_q)

            logger_mp.debug(f"IK success - dt: {dt:.4f}s, max_vel: {np.max(np.abs(sol_velocity_filtered)):.3f}")
            return sol_q, sol_tauff, sol_velocity_filtered
        
        except Exception as e:
            logger_mp.error(f"ERROR in convergence: {e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            # 예외 상황에서도 속도 추정 시도
            if hasattr(self, 'prev_velocity') and self.prev_velocity is not None:
                sol_velocity_filtered = self.prev_velocity
            else:
                sol_velocity_filtered = np.zeros(self.reduced_robot.model.nv)

            self.init_data = sol_q.copy()

            # 예외 상황에서는 중력 보상만 계산
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, 
                               sol_q, sol_velocity_filtered, np.zeros(self.reduced_robot.model.nv))

            logger_mp.error(f"sol_q: {sol_q}\nmotorstate: {current_lr_arm_motor_q}\nleft_pose: {left_wrist}\nright_pose: {right_wrist}")
            
            if self.Visualization:
                self.vis.display(sol_q)

            # 안전한 대체 값 반환
            if current_lr_arm_motor_q is not None:
                return current_lr_arm_motor_q, np.zeros(self.reduced_robot.model.nv), np.zeros(self.reduced_robot.model.nv)
            else:
                return sol_q, sol_tauff, sol_velocity_filtered

    def apply_low_pass_filter(self, current_q, current_v):
        """
        다중 필터 옵션을 지원하는 low pass filter 적용
        관절별 alpha 값 지원
        
        Args:
            current_q: 현재 관절 위치
            current_v: 현재 관절 속도
            
        Returns:
            tuple: (filtered_q, filtered_v)
        """
        if self.filter_type == "exponential":
            # 관절별 지수 평활화 필터
            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
            else:
                # 관절별 alpha 값 사용
                filtered_q = (self.joint_alphas * current_q +
                              (1 - self.joint_alphas) * self.prev_q)
                filtered_v = (self.joint_alphas * current_v +
                              (1 - self.joint_alphas) * self.prev_v)
                
        elif self.filter_type == "double_exponential":
            # 이중 지수 평활화 필터 (추세 추적) - 관절별 적용
            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
                self.trend_q = np.zeros_like(current_q)
                self.trend_v = np.zeros_like(current_v)
            else:
                # 위치 필터링 - 관절별 alpha
                smoothed_q = (self.joint_alphas * current_q +
                              (1 - self.joint_alphas) *
                              (self.prev_q + self.trend_q))
                trend_q = (self.beta * (smoothed_q - self.prev_q) +
                           (1 - self.beta) * self.trend_q)
                filtered_q = smoothed_q + trend_q
                
                # 속도 필터링 - 관절별 alpha
                smoothed_v = (self.joint_alphas * current_v +
                              (1 - self.joint_alphas) *
                              (self.prev_v + self.trend_v))
                trend_v = (self.beta * (smoothed_v - self.prev_v) +
                           (1 - self.beta) * self.trend_v)
                filtered_v = smoothed_v + trend_v
                
                self.trend_q = trend_q
                self.trend_v = trend_v
                
        elif self.filter_type == "moving_average":
            # 이동 평균 필터 (관절별 alpha는 적용하지 않음)
            self.q_history.append(current_q)
            self.v_history.append(current_v)
            
            if len(self.q_history) > self.window_size:
                self.q_history.pop(0)
                self.v_history.pop(0)
                
            filtered_q = np.mean(self.q_history, axis=0)
            filtered_v = np.mean(self.v_history, axis=0)
            
        elif self.filter_type == "weighted_moving":
            # WeightedMovingFilter 사용 (기본 alpha 사용)
            if self.weighted_filter is None:
                self.weighted_filter = WeightedMovingFilter(
                    alpha=self.alpha,
                    window_size=self.window_size
                )
                
            combined_state = np.concatenate([current_q, current_v])
            filtered_state = self.weighted_filter.update(combined_state)
            
            half_size = len(current_q)
            filtered_q = filtered_state[:half_size]
            filtered_v = filtered_state[half_size:]
            
        elif self.filter_type == "adaptive":
            # 적응형 필터 - 관절별 alpha 기반으로 적응
            velocity_magnitude = np.linalg.norm(current_v)
            # 관절별 adaptive alpha 계산
            adaptive_alphas = (self.joint_alphas *
                               (1 + 0.1 * velocity_magnitude))
            adaptive_alphas = np.minimum(adaptive_alphas, 0.5)  # 최대값 제한
            
            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
            else:
                filtered_q = (adaptive_alphas * current_q +
                              (1 - adaptive_alphas) * self.prev_q)
                filtered_v = (adaptive_alphas * current_v +
                              (1 - adaptive_alphas) * self.prev_v)
        
        else:
            # 필터 없음
            filtered_q = current_q
            filtered_v = current_v
            
        # 이전 값 저장
        self.prev_q = filtered_q.copy()
        self.prev_v = filtered_v.copy()
        
        return filtered_q, filtered_v

    def get_dynamics_components(self, q, v):
        """
        동역학 성분들을 개별적으로 계산
        
        Args:
            q: 관절 각도
            v: 관절 속도
            
        Returns:
            M: 관성 행렬
            nle: 비선형 효과 (C(q,v)v + G(q))
            g: 중력 벡터
        """
        pin.computeAllTerms(self.reduced_robot.model, self.reduced_robot.data, q, v)
        M = self.reduced_robot.data.M.copy()  # 관성 행렬
        nle = self.reduced_robot.data.nle.copy()  # 비선형 효과
        
        # 중력만 따로 계산
        g = pin.computeGeneralizedGravity(self.reduced_robot.model, self.reduced_robot.data, q)
        
        return M, nle, g

    def set_filter_parameters(self, filter_type=None, alpha=None, 
                             beta=None, window_size=None):
        """
        Low Pass 필터 파라미터 설정
        
        Args:
            filter_type: 필터 타입 
                        ("exponential", "double_exponential", 
                         "moving_average", "weighted_moving", "adaptive", "none")
            alpha: 지수 평활 계수 (0~1, 작을수록 더 부드러움)
            beta: 이중 지수 평활화의 추세 계수 (0~1)
            window_size: 이동 평균 윈도우 크기
        """
        if filter_type is not None:
            valid_types = ["exponential", "double_exponential", 
                          "moving_average", "weighted_moving", "adaptive", "none"]
            if filter_type in valid_types:
                self.filter_type = filter_type
                # 필터 상태 리셋
                self.prev_q = None
                self.prev_v = None
                self.trend_q = None
                self.trend_v = None
                self.q_history = []
                self.v_history = []
                self.weighted_filter = None
                logger_mp.info(f"Filter type set to: {filter_type}")
            else:
                logger_mp.warning(f"Invalid filter type: {filter_type}")
                
        if alpha is not None:
            self.alpha = np.clip(alpha, 0.001, 1.0)
            # 관절별 alpha도 업데이트
            self.setup_joint_specific_alphas()
            logger_mp.info(f"Alpha set to: {self.alpha}")
            
        if beta is not None:
            self.beta = np.clip(beta, 0.001, 1.0)
            logger_mp.info(f"Beta set to: {self.beta}")
            
        if window_size is not None:
            self.window_size = max(1, int(window_size))
            # 기존 히스토리 크기 조정
            if len(self.q_history) > self.window_size:
                self.q_history = self.q_history[-self.window_size:]
            if len(self.v_history) > self.window_size:
                self.v_history = self.v_history[-self.window_size:]
            logger_mp.info(f"Window size set to: {self.window_size}")

    def reset_velocity_tracking(self):
        """속도 추적 상태 리셋"""
        self.prev_time = None
        self.prev_velocity = None
        self.is_first_call = True
        logger_mp.info("Velocity tracking reset")
        
    def reset_filter_state(self):
        """필터 상태 리셋"""
        self.prev_q = None
        self.prev_v = None
        self.trend_q = None
        self.trend_v = None
        self.q_history = []
        self.v_history = []
        self.weighted_filter = None
        logger_mp.info("Filter state reset")


if __name__ == "__main__":
    # 테스트 코드
    arm_ik = G1_29_ArmIK_Improved(Unit_Test=True, Visualization=True)
    
    # 초기 위치
    L_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.25, +0.25, 0.1]),
    )

    R_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.25, -0.25, 0.1]),
    )

    print("30Hz 속도 테스트 - 's'를 입력하여 시작:")
    user_input = input()
    if user_input.lower() == 's':
        step = 0
        while step < 100:  # 100번만 테스트
            # 작은 움직임 생성
            noise = 0.01
            L_tf_target.translation += np.random.normal(0, noise, 3)
            R_tf_target.translation += np.random.normal(0, noise, 3)
            
            start_time = time.time()
            q, tau, v = arm_ik.solve_ik(L_tf_target.homogeneous, R_tf_target.homogeneous)
            solve_time = time.time() - start_time
            
            print(f"Step {step}: solve_time={solve_time*1000:.2f}ms, max_vel={np.max(np.abs(v)):.3f}")
            
            step += 1
            time.sleep(max(0, 1.0/30.0 - solve_time))  # 30Hz 유지

class H1_2_ArmIK_Improved:
    def __init__(self, Unit_Test=False, Visualization=False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        if not self.Unit_Test:
            self.robot = pin.RobotWrapper.BuildFromURDF('../assets/h1_2/h1_2.urdf', '../assets/h1_2/')
        else:
            self.robot = pin.RobotWrapper.BuildFromURDF('../../assets/h1_2/h1_2.urdf', '../../assets/h1_2/')  # for test

        self.mixed_jointsToLockIDs = [
            "left_hip_yaw_joint",
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_knee_joint",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_hip_yaw_joint",
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_knee_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
            "torso_joint",
            "L_index_proximal_joint",
            "L_index_intermediate_joint",
            "L_middle_proximal_joint",
            "L_middle_intermediate_joint",
            "L_pinky_proximal_joint",
            "L_pinky_intermediate_joint",
            "L_ring_proximal_joint",
            "L_ring_intermediate_joint",
            "L_thumb_proximal_yaw_joint",
            "L_thumb_proximal_pitch_joint",
            "L_thumb_intermediate_joint",
            "L_thumb_distal_joint",
            "R_index_proximal_joint",
            "R_index_intermediate_joint",
            "R_middle_proximal_joint",
            "R_middle_intermediate_joint",
            "R_pinky_proximal_joint",
            "R_pinky_intermediate_joint",
            "R_ring_proximal_joint",
            "R_ring_intermediate_joint",
            "R_thumb_proximal_yaw_joint",
            "R_thumb_proximal_pitch_joint",
            "R_thumb_intermediate_joint",
            "R_thumb_distal_joint"
        ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0.0] * self.robot.model.nq),
        )

        self.reduced_robot.model.addFrame(
            pin.Frame('L_ee',
                      self.reduced_robot.model.getJointId('left_wrist_yaw_joint'),
                      pin.SE3(np.eye(3),
                              np.array([0.05, 0, 0]).T),
                      pin.FrameType.OP_FRAME)
        )

        self.reduced_robot.model.addFrame(
            pin.Frame('R_ee',
                      self.reduced_robot.model.getJointId('right_wrist_yaw_joint'),
                      pin.SE3(np.eye(3),
                              np.array([0.05, 0, 0]).T),
                      pin.FrameType.OP_FRAME)
        )

        # for i in range(self.reduced_robot.model.nframes):
        #     frame = self.reduced_robot.model.frames[i]
        #     frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #     logger_mp.debug(f"Frame ID: {frame_id}, Name: {frame.name}")
        # for idx, name in enumerate(self.reduced_robot.model.names):
        #     logger_mp.debug(f"{idx}: {name}")

        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the hand joint ID and define the error function
        self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")

        joint_names = [self.reduced_robot.model.names[i] for i in range(1, self.reduced_robot.model.njoints)]

        self.left_roll_idx = joint_names.index("left_shoulder_roll_joint") 
        self.right_roll_idx = joint_names.index("right_shoulder_roll_joint") 

        self.left_yaw_idx = joint_names.index("left_shoulder_yaw_joint") 
        self.right_yaw_idx = joint_names.index("right_shoulder_yaw_joint") 


        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3, 3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3, 3]
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3, :3].T),
                    cpin.log3(self.cdata.oMf[self.R_hand_id].rotation @ self.cTf_r[:3, :3].T)
                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)  # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        self.max_shoulder_roll_cost = casadi.sumsqr(self.var_q[self.left_roll_idx]) 
        self.max_shoulder_yaw_cost = casadi.sumsqr(self.var_q[self.left_yaw_idx]) 


        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )

        self.translational_cost_coef = 40
        self.rotation_cost_coef = 20
        self.regularization_cost_coef = 0.01
        self.smooth_cost_coef = 0.001
        self.max_shoulder_roll_cost_coef = -0.1
        self.max_shoulder_yaw_cost_coef = -0.

        self.opti.minimize(self.translational_cost_coef * self.translational_cost
        + self.rotation_cost_coef * self.rotation_cost
        + self.regularization_cost_coef * self.regularization_cost 
        + self.smooth_cost_coef * self.smooth_cost 
        - self.max_shoulder_roll_cost_coef * self.max_shoulder_roll_cost
        - self.max_shoulder_yaw_cost_coef * self.max_shoulder_yaw_cost)


        opts = {
            'ipopt': {
                'print_level': 0,
                'max_iter': 50,
                'tol': 1e-6
            },
            'print_time': False,  # print or not
            'calc_lam_p': False
            # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
        }
        self.opti.solver("ipopt", opts)

        # 기본 상태 변수들
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), 14)

        # 속도 계산을 위한 개선된 변수들
        self.prev_time = None  # 첫 번째 호출에서 초기화
        self.prev_velocity = None
        self.velocity_filter = WeightedMovingFilter(np.array([0.5, 0.3, 0.2]), 14)
        self.target_dt = 1.0 / 30.0  # 30Hz = 0.033초
        self.max_dt = 1.0 / 10.0  # 최대 dt 제한 (10Hz)
        self.min_dt = 1.0 / 100.0  # 최소 dt 제한 (100Hz)
        self.is_first_call = True  # 첫 번째 호출 플래그

        # Low Pass 필터 파라미터들
        self.alpha = 0.05  # 기본 지수 평활 계수
        self.velocity_buffer = []  # 버터워스 필터용
        self.buffer_size = 5

        # 관절별 alpha 값 설정 (G1_29 기준)
        self.setup_joint_specific_alphas()

        # 필터 설정
        self.filter_type = "exponential"  # 기본 필터 타입
        self.beta = 0.2  # 이중 지수 평활화를 위한 beta 계수
        self.window_size = 5  # 이동 평균 윈도우 크기
        self.weighted_filter = None  # WeightedMovingFilter 인스턴스

        # 필터 상태 변수들
        self.prev_q = None
        self.prev_v = None
        self.trend_q = None
        self.trend_v = None
        self.q_history = []
        self.v_history = []

        self.vis = None

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model,
                                         self.reduced_robot.visual_model)
            self.vis.initViewer(open=True)
            self.vis.loadViewerModel("pinocchio")
            self.vis.displayFrames(True, frame_ids=[107, 108], axis_length=0.15, axis_width=5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target', 'R_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )

    def setup_joint_specific_alphas(self):
        """
        관절별 alpha 값 설정
        - 손목 관절: 낮은 alpha (더 부드러운 필터링)
        - 어깨/팔꿈치: 높은 alpha (더 빠른 반응)
        """
        # G1_29 관절 인덱스 (14개 관절)
        # [0:7] 왼팔: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow,
        #              wrist_roll, wrist_pitch, wrist_yaw
        # [7:14] 오른팔: 동일한 순서

        self.joint_alphas = np.full(14, self.alpha)  # 기본값으로 초기화

        # 손목 관절 인덱스 (robot_arm.py의 _Is_wrist_motor 참조)
        wrist_indices = [
            4, 5, 6,  # 왼쪽: wrist_roll, wrist_pitch, wrist_yaw
            11, 12, 13  # 오른쪽: wrist_roll, wrist_pitch, wrist_yaw
        ]

        # 어깨/팔꿈치 관절 인덱스
        shoulder_elbow_indices = [
            0, 1, 2, 3,  # 왼쪽: shoulder_pitch, roll, yaw, elbow
            7, 8, 9, 10  # 오른쪽: shoulder_pitch, roll, yaw, elbow
        ]

        # 관절별 alpha 값 설정
        wrist_alpha = 0.5  # 손목: 빠른 반응
        shoulder_elbow_alpha = 0.2  # 어깨/팔꿈치: 부드러운 필터링

        for idx in wrist_indices:
            self.joint_alphas[idx] = wrist_alpha

        for idx in shoulder_elbow_indices:
            self.joint_alphas[idx] = shoulder_elbow_alpha

        logger_mp.info(f"Joint-specific alphas initialized:")
        logger_mp.info(f"  Wrist joints: {wrist_alpha}")
        logger_mp.info(f"  Shoulder/Elbow joints: {shoulder_elbow_alpha}")
        logger_mp.info(f"  Alpha array: {self.joint_alphas}")

    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.60, robot_arm_length=0.75):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q=None, current_lr_arm_motor_dq=None):
        """
        개선된 역기구학 해결 함수 - 속도와 동역학을 포함

        Args:
            left_wrist: 왼쪽 손목 목표 변환 행렬 (4x4)
            right_wrist: 오른쪽 손목 목표 변환 행렬 (4x4)
            current_lr_arm_motor_q: 현재 관절 각도 (선택적)
            current_lr_arm_motor_dq: 현재 관절 속도 (선택적)

        Returns:
            sol_q: 계산된 관절 각도
            sol_tauff: 필요한 토크 (동역학 포함)
            sol_velocity_filtered: 필터링된 관절 속도
        """
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        # left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data)

        try:
            sol = self.opti.solve()
            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            # 개선된 속도 계산 로직
            current_time = time.time()

            if self.is_first_call:
                # 첫 번째 호출: dt를 목표값으로 설정
                dt = self.target_dt
                self.prev_time = current_time
                self.is_first_call = False
                sol_velocity_filtered = np.zeros(self.reduced_robot.model.nv)
                logger_mp.info(f"First IK call - using target dt: {dt:.4f}s (30Hz)")
            else:
                # 실제 dt 계산
                dt = current_time - self.prev_time

                # dt 유효성 검사 및 보정
                if dt <= self.min_dt:
                    logger_mp.warning(f"dt too small: {dt:.4f}s, using target dt: {self.target_dt:.4f}s")
                    dt = self.target_dt
                elif dt > self.max_dt:
                    logger_mp.warning(f"dt too large: {dt:.4f}s, using target dt: {self.target_dt:.4f}s")
                    dt = self.target_dt

                # 속도 계산
                if current_lr_arm_motor_dq is not None:
                    # 센서 데이터가 있으면 우선 사용
                    sol_velocity_raw = current_lr_arm_motor_dq
                    logger_mp.debug("Using sensor velocity data")
                else:
                    # 수치 미분으로 속도 계산
                    sol_velocity_raw = (sol_q - self.init_data) / dt
                    logger_mp.debug(f"Computed velocity via numerical differentiation (dt={dt:.4f}s)")

                # Low Pass 필터 적용 - 관절별 alpha 값 사용
                # 위치와 속도를 함께 필터링

                # 방법 1: 단순 지수 평활 (기본, 빠름) - 관절별 alpha 적용
                sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                    sol_q, sol_velocity_raw)

                # 다른 필터 방법들 (필요시 위 코드를 주석하고 아래 중 선택)
                # self.filter_type = "double_exponential"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)

                # self.filter_type = "moving_average"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)

                # self.filter_type = "adaptive"
                # sol_q_filtered, sol_velocity_filtered = self.apply_low_pass_filter(
                #     sol_q, sol_velocity_raw)

                # 필터링된 위치 값 사용
                sol_q = sol_q_filtered

            # 가속도 계산
            if self.prev_velocity is not None and dt > 0:
                sol_acceleration = (sol_velocity_filtered - self.prev_velocity) / dt
                logger_mp.debug(f"Computed acceleration (max: {np.max(np.abs(sol_acceleration)):.3f})")
            else:
                sol_acceleration = np.zeros(self.reduced_robot.model.nv)
                logger_mp.debug("Using zero acceleration")

            # 완전한 동역학 계산: τ = M(q)q̈ + C(q,q̇)q̇ + G(q)
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data,
                                 sol_q, sol_velocity_filtered, sol_acceleration)

            # 상태 업데이트
            self.init_data = sol_q.copy()
            self.prev_time = current_time
            self.prev_velocity = sol_velocity_filtered.copy()

            if self.Visualization:
                self.vis.display(sol_q)

            logger_mp.debug(f"IK success - dt: {dt:.4f}s, max_vel: {np.max(np.abs(sol_velocity_filtered)):.3f}")
            return sol_q, sol_tauff, sol_velocity_filtered

        except Exception as e:
            logger_mp.error(f"ERROR in convergence: {e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            # 예외 상황에서도 속도 추정 시도
            if hasattr(self, 'prev_velocity') and self.prev_velocity is not None:
                sol_velocity_filtered = self.prev_velocity
            else:
                sol_velocity_filtered = np.zeros(self.reduced_robot.model.nv)

            self.init_data = sol_q.copy()

            # 예외 상황에서는 중력 보상만 계산
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data,
                                 sol_q, sol_velocity_filtered, np.zeros(self.reduced_robot.model.nv))

            logger_mp.error(
                f"sol_q: {sol_q}\nmotorstate: {current_lr_arm_motor_q}\nleft_pose: {left_wrist}\nright_pose: {right_wrist}")

            if self.Visualization:
                self.vis.display(sol_q)

            # 안전한 대체 값 반환
            if current_lr_arm_motor_q is not None:
                return current_lr_arm_motor_q, np.zeros(self.reduced_robot.model.nv), np.zeros(
                    self.reduced_robot.model.nv)
            else:
                return sol_q, sol_tauff, sol_velocity_filtered

    def apply_low_pass_filter(self, current_q, current_v):
        """
        다중 필터 옵션을 지원하는 low pass filter 적용
        관절별 alpha 값 지원

        Args:
            current_q: 현재 관절 위치
            current_v: 현재 관절 속도

        Returns:
            tuple: (filtered_q, filtered_v)
        """
        if self.filter_type == "exponential":
            # 관절별 지수 평활화 필터
            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
            else:
                # 관절별 alpha 값 사용
                filtered_q = (self.joint_alphas * current_q +
                              (1 - self.joint_alphas) * self.prev_q)
                filtered_v = (self.joint_alphas * current_v +
                              (1 - self.joint_alphas) * self.prev_v)

        elif self.filter_type == "double_exponential":
            # 이중 지수 평활화 필터 (추세 추적) - 관절별 적용
            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
                self.trend_q = np.zeros_like(current_q)
                self.trend_v = np.zeros_like(current_v)
            else:
                # 위치 필터링 - 관절별 alpha
                smoothed_q = (self.joint_alphas * current_q +
                              (1 - self.joint_alphas) *
                              (self.prev_q + self.trend_q))
                trend_q = (self.beta * (smoothed_q - self.prev_q) +
                           (1 - self.beta) * self.trend_q)
                filtered_q = smoothed_q + trend_q

                # 속도 필터링 - 관절별 alpha
                smoothed_v = (self.joint_alphas * current_v +
                              (1 - self.joint_alphas) *
                              (self.prev_v + self.trend_v))
                trend_v = (self.beta * (smoothed_v - self.prev_v) +
                           (1 - self.beta) * self.trend_v)
                filtered_v = smoothed_v + trend_v

                self.trend_q = trend_q
                self.trend_v = trend_v

        elif self.filter_type == "moving_average":
            # 이동 평균 필터 (관절별 alpha는 적용하지 않음)
            self.q_history.append(current_q)
            self.v_history.append(current_v)

            if len(self.q_history) > self.window_size:
                self.q_history.pop(0)
                self.v_history.pop(0)

            filtered_q = np.mean(self.q_history, axis=0)
            filtered_v = np.mean(self.v_history, axis=0)

        elif self.filter_type == "weighted_moving":
            # WeightedMovingFilter 사용 (기본 alpha 사용)
            if self.weighted_filter is None:
                self.weighted_filter = WeightedMovingFilter(
                    alpha=self.alpha,
                    window_size=self.window_size
                )

            combined_state = np.concatenate([current_q, current_v])
            filtered_state = self.weighted_filter.update(combined_state)

            half_size = len(current_q)
            filtered_q = filtered_state[:half_size]
            filtered_v = filtered_state[half_size:]

        elif self.filter_type == "adaptive":
            # 적응형 필터 - 관절별 alpha 기반으로 적응
            velocity_magnitude = np.linalg.norm(current_v)
            # 관절별 adaptive alpha 계산
            adaptive_alphas = (self.joint_alphas *
                               (1 + 0.1 * velocity_magnitude))
            adaptive_alphas = np.minimum(adaptive_alphas, 0.5)  # 최대값 제한

            if self.prev_q is None:
                filtered_q = current_q
                filtered_v = current_v
            else:
                filtered_q = (adaptive_alphas * current_q +
                              (1 - adaptive_alphas) * self.prev_q)
                filtered_v = (adaptive_alphas * current_v +
                              (1 - adaptive_alphas) * self.prev_v)

        else:
            # 필터 없음
            filtered_q = current_q
            filtered_v = current_v

        # 이전 값 저장
        self.prev_q = filtered_q.copy()
        self.prev_v = filtered_v.copy()

        return filtered_q, filtered_v

    def get_dynamics_components(self, q, v):
        """
        동역학 성분들을 개별적으로 계산

        Args:
            q: 관절 각도
            v: 관절 속도

        Returns:
            M: 관성 행렬
            nle: 비선형 효과 (C(q,v)v + G(q))
            g: 중력 벡터
        """
        pin.computeAllTerms(self.reduced_robot.model, self.reduced_robot.data, q, v)
        M = self.reduced_robot.data.M.copy()  # 관성 행렬
        nle = self.reduced_robot.data.nle.copy()  # 비선형 효과

        # 중력만 따로 계산
        g = pin.computeGeneralizedGravity(self.reduced_robot.model, self.reduced_robot.data, q)

        return M, nle, g

    def set_filter_parameters(self, filter_type=None, alpha=None,
                              beta=None, window_size=None):
        """
        Low Pass 필터 파라미터 설정

        Args:
            filter_type: 필터 타입
                        ("exponential", "double_exponential",
                         "moving_average", "weighted_moving", "adaptive", "none")
            alpha: 지수 평활 계수 (0~1, 작을수록 더 부드러움)
            beta: 이중 지수 평활화의 추세 계수 (0~1)
            window_size: 이동 평균 윈도우 크기
        """
        if filter_type is not None:
            valid_types = ["exponential", "double_exponential",
                           "moving_average", "weighted_moving", "adaptive", "none"]
            if filter_type in valid_types:
                self.filter_type = filter_type
                # 필터 상태 리셋
                self.prev_q = None
                self.prev_v = None
                self.trend_q = None
                self.trend_v = None
                self.q_history = []
                self.v_history = []
                self.weighted_filter = None
                logger_mp.info(f"Filter type set to: {filter_type}")
            else:
                logger_mp.warning(f"Invalid filter type: {filter_type}")

        if alpha is not None:
            self.alpha = np.clip(alpha, 0.001, 1.0)
            # 관절별 alpha도 업데이트
            self.setup_joint_specific_alphas()
            logger_mp.info(f"Alpha set to: {self.alpha}")

        if beta is not None:
            self.beta = np.clip(beta, 0.001, 1.0)
            logger_mp.info(f"Beta set to: {self.beta}")

        if window_size is not None:
            self.window_size = max(1, int(window_size))
            # 기존 히스토리 크기 조정
            if len(self.q_history) > self.window_size:
                self.q_history = self.q_history[-self.window_size:]
            if len(self.v_history) > self.window_size:
                self.v_history = self.v_history[-self.window_size:]
            logger_mp.info(f"Window size set to: {self.window_size}")

    def reset_velocity_tracking(self):
        """속도 추적 상태 리셋"""
        self.prev_time = None
        self.prev_velocity = None
        self.is_first_call = True
        logger_mp.info("Velocity tracking reset")

    def reset_filter_state(self):
        """필터 상태 리셋"""
        self.prev_q = None
        self.prev_v = None
        self.trend_q = None
        self.trend_v = None
        self.q_history = []
        self.v_history = []
        self.weighted_filter = None
        logger_mp.info("Filter state reset")

    def get_current_quat(self, current_lr_arm_motor_q):
        """
        현재 관절 각도에서 손목 쿼터니언 추출

        Args:
            current_lr_arm_motor_q: 현재 관절 각도

        Returns:
            left_wrist_quat: 왼쪽 손목 쿼터니언
            right_wrist_quat: 오른쪽 손목 쿼터니언
        """
        model = self.reduced_robot.model
        data = model.createData()
        L_ee_id = model.getFrameId("L_ee")
        R_ee_id = model.getFrameId("R_ee")
        pin.forwardKinematics(model, data, current_lr_arm_motor_q)
        pin.updateFramePlacements(model, data)

        left_arm_pose_SE3 = data.oMf[L_ee_id]
        right_arm_pose_SE3 = data.oMf[R_ee_id]
        left_arm_pose = left_arm_pose_SE3.homogeneous
        right_arm_pose = right_arm_pose_SE3.homogeneous
        return left_arm_pose, right_arm_pose