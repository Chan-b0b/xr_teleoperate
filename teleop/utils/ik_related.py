import numpy as np
import os

def _parse_matrix_from_string(matrix_string):
    """Helper function to parse a matrix string block into a 4x4 NumPy array."""
    lines = matrix_string.strip().split('\n')
    rows = []
    for line in lines:
        clean_line = line.strip().replace('[', '').replace(']', '').replace(',', '')
        try:
            row = np.fromstring(clean_line, sep=' ')
            if row.size > 0:
                rows.append(row)
        except ValueError:
            continue
    
    if rows:
        stacked_matrix = np.vstack(rows)
        if stacked_matrix.shape == (4, 4):
            return stacked_matrix
        
    return np.zeros((4, 4))

def read_arm_poses_from_log(file_path):
    """
    Reads the arm pose data from the log file and returns it as a list of entries.

    Each entry is a dictionary:
    {'timestamp': str, 'left_pose': np.array, 'right_pose': np.array}
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return []

    try:
        with open(file_path, 'r') as f:
            content = f.read()
    except IOError as e:
        print(f"Error reading file {file_path}: {e}")
        return []
        
    entries = []
    
    # Split the file content by the separator line "========================================"
    # We ignore the first split element which is usually empty (or partial header)
    sections = content.split("=" * 40)
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
            
        # 1. Extract Timestamp
        if "Timestamp:" in section:
            lines = section.split('\n')
            timestamp = lines[0].replace('Timestamp:', '').strip()
            continue
        # 2. Extract Matrix Strings
        
        # Find start and end indices of the Left Arm matrix block
        left_start = section.find("[Left Arm Pose (4x4)]")
        right_start = section.find("[Right Arm Pose (4x4)]")
        time_start = section.find("[time]")
        
        if left_start != -1 and right_start != -1:
            # Get the substring containing the left arm matrix (between its header and the right arm header)
            left_matrix_str = section[left_start + len("[Left Arm Pose (4x4)]"):right_start].strip()
            
            # Get the substring containing the right arm matrix
            # If [time] exists, read until [time], otherwise read until end
            if time_start != -1:
                right_matrix_str = section[right_start + len("[Right Arm Pose (4x4)]"):time_start].strip()
                # Parse time
                try:
                    time_lines = section[time_start + len("[time]"):].strip().split('\n')
                    if time_lines:
                        time_val = float(time_lines[0].strip())
                    else:
                        time_val = None
                except ValueError:
                    print(f"Warning: Could not parse time value at timestamp {timestamp}")
                    time_val = None
            else:
                right_matrix_str = section[right_start + len("[Right Arm Pose (4x4)]"):].strip()
                time_val = None

            # 3. Parse Matrices
            left_pose = _parse_matrix_from_string(left_matrix_str)
            right_pose = _parse_matrix_from_string(right_matrix_str)
            
            if left_pose.shape == (4, 4) and right_pose.shape == (4, 4):
                entries.append({
                    'timestamp': timestamp,
                    'left_pose': left_pose,
                    'right_pose': right_pose,
                    'time': int(time_val)
                })
            else:
                print(f"Warning: Skipping malformed entry at timestamp {timestamp}. Matrices are not 4x4.")

    return entries

def linear_pose_interpolation(start_pose, end_pose, num_steps):
    """
    Generates a list of 4x4 poses linearly interpolated between start_pose and end_pose.
    
    NOTE: For high-quality, non-jerky rotation, one should convert the rotation
    matrix to a Quaternion and use SLERP (Spherical Linear Interpolation).
    This function uses simple LERP on all matrix elements for simplicity.
    """
    if num_steps <= 1:
        return [end_pose]

    trajectory = []
    # Generate interpolation parameter 't' for each step (excluding t=0, which is start_pose)
    # We want num_steps total, so we generate num_steps - 1 intermediate steps
    t_values = np.linspace(0, 1, num_steps, endpoint=True)
    
    for t in t_values:
        # Linear Interpolation (LERP) for all matrix elements
        step_pose = []
        for i in range(2):
        
            current_pose = (1 - t) * start_pose[i] + t * end_pose[i]
            
            # Ensure the rotation part remains a valid rotation matrix (optional but good)
            # We re-normalize the rotation part to prevent scaling/shearing
            R = current_pose[:3, :3]
            U, S, Vh = np.linalg.svd(R)
            current_pose[:3, :3] = U @ Vh
            
            # Ensure bottom row remains [0, 0, 0, 1]
            current_pose[3, :] = [0, 0, 0, 1]
            step_pose.append(current_pose)
        trajectory.append(step_pose)
    # The last element of trajectory is the end_pose, so we have the full path.
    return trajectory