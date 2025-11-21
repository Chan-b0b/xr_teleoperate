# G1_29 Waist Yaw Control Integration

이 구현은 G1_29 로봇의 텔레오퍼레이션 시스템에 waist yaw 회전 기능을 추가합니다.

## 주요 기능

### 1. 텔레오퍼레이션 유지
- 기존의 양팔 텔레오퍼레이션 기능은 그대로 유지됩니다
- waist yaw 제어가 추가되어도 팔 제어에 간섭하지 않습니다

### 2. Waist Yaw 회전 메서드

#### `rotate_waist_yaw_left(angle_degrees, duration)`
- 왼쪽으로 지정된 각도만큼 회전
- `angle_degrees`: 회전 각도 (도 단위, 기본값: 30도)
- `duration`: 회전 시간 (초 단위, 기본값: 2초)

#### `rotate_waist_yaw_right(angle_degrees, duration)`
- 오른쪽으로 지정된 각도만큼 회전
- `angle_degrees`: 회전 각도 (도 단위, 기본값: 30도)
- `duration`: 회전 시간 (초 단위, 기본값: 2초)

#### `set_waist_yaw_angle(angle_degrees, duration)`
- 절대 각도로 waist yaw 위치 설정
- `angle_degrees`: 목표 각도 (도 단위, 0은 중앙 위치)
- `duration`: 회전 시간 (초 단위, 기본값: 2초)

#### `stop_waist_yaw_rotation()`
- 현재 진행 중인 회전을 중지하고 현재 위치를 유지

#### `disable_waist_yaw_control()`
- waist yaw 제어를 비활성화하고 0도 위치로 복귀

## 사용 예시

```python
from robot_arm_g1_waist_yaw import G1_29_ArmController

# 컨트롤러 초기화
arm = G1_29_ArmController()

# Waist yaw 제어 활성화 (기본적으로 활성화됨)
arm.waist_yaw_enabled = True

# 30도 왼쪽 회전 (2초 동안)
arm.rotate_waist_yaw_left(30.0, 2.0)

# 45도 오른쪽 회전 (1.5초 동안)
arm.rotate_waist_yaw_right(45.0, 1.5)

# 절대 위치로 설정 (15도, 3초 동안)
arm.set_waist_yaw_angle(15.0, 3.0)

# 중앙으로 복귀
arm.set_waist_yaw_angle(0.0, 2.0)

# 회전 중지
arm.stop_waist_yaw_rotation()

# 제어 비활성화
arm.disable_waist_yaw_control()
```

## 텔레오퍼레이션과 함께 사용하기

```python
# teleop_hand_and_arm.py에서 사용 예시
import threading
import time

def waist_yaw_control_thread():
    """별도 스레드에서 waist yaw 제어"""
    time.sleep(5)  # 텔레오퍼레이션 시작 후 5초 대기
    
    # 주기적으로 좌우 회전
    while True:
        arm.rotate_waist_yaw_left(20.0, 1.5)
        time.sleep(3)
        arm.rotate_waist_yaw_right(40.0, 2.0)
        time.sleep(4)
        arm.set_waist_yaw_angle(0.0, 1.5)
        time.sleep(3)

# 메인 텔레오퍼레이션 루프와 병렬 실행
waist_thread = threading.Thread(target=waist_yaw_control_thread)
waist_thread.daemon = True
waist_thread.start()
```

## 안전 기능

1. **각도 제한**: 최대 ±45도로 제한되어 안전한 범위 내에서만 동작
2. **부드러운 움직임**: 코사인 보간을 사용하여 자연스러운 움직임 구현
3. **실시간 제어**: 250Hz 제어 루프에서 실시간으로 처리
4. **충돌 방지**: 기존 팔 제어와 독립적으로 동작하여 간섭 최소화

## 주요 개선사항

- `g1_waist_yaw_example.py`의 부드러운 회전 로직 적용
- 텔레오퍼레이션과 병렬로 동작하는 안전한 구조
- 실시간 상태 모니터링 및 로깅
- 사용자 친화적인 API 제공

## 주의사항

1. G1_29 DOF 로봇에만 적용됨
2. waist yaw 제어 시 로봇 주변에 장애물이 없는지 확인
3. 텔레오퍼레이션 중 급격한 waist yaw 움직임은 피해야 함
4. 안전을 위해 항상 `disable_waist_yaw_control()` 호출하여 종료