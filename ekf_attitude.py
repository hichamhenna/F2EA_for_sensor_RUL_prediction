import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
import pandas as pd # type: ignore
# Utility functions for quaternions
def quat_multiply(qf, qs):
    """Quaternion multiplication."""
    q0, q1, q2, q3 = qf
    MultMat = np.array([
        [q0, -q1, -q2, -q3],
        [q1,q0,-q3,q2],
        [q2,q3,q0,-q1],
        [q3,-q2,q1,q0]
    ])
    o = MultMat @ qs
    return normalize_quat(o)
def quat_conj(q):
    """Conjugate of a quaternion."""
    return np.array([q[0],-q[1] ,-q[2] ,-q[3]])

def normalize_quat(q):
    """Normalize a quaternion."""
    #qb = build_quat(q)
    qn = q / np.linalg.norm(q) 
    return qn

def scalar_quat(q):
    """get scalar part of a quaternion."""
    q1, q2, q3 = q
    return np.sqrt(1-(q1**2)-(q2**2)-(q3**2))
def build_quat(q):
    """build quaternion from vector part."""
    g = scalar_quat(q)
    q1, q2, q3 = q
    o = normalize_quat([g, q1, q2, q3])
    return o

def add_quat(q1,q2):
    """add quaternions which is consecutive rotations."""
    deltaq = build_quat(q2)
    qinit = build_quat(q1)
    qt_new = quat_multiply(qinit,deltaq)
    return qt_new[1:]
    #return  q1 + q2

def diff_quat(q1,q2):
    """diff quaternions which is consecutive reverse rotations."""
    qmeas = build_quat(q1)
    qesti = build_quat(q2)
    qesti = quat_conj(qesti)
    qt_new = quat_multiply(qmeas, qesti)
    q_new = normalize_quat(qt_new)
    return q_new[1:].flatten()
    #return q1 - q2
def is_positive_definite(P):
    eigs = np.linalg.eigvals(P)
    return np.all(eigs > 0)    
def O_matrix(q):
    """Compute the big Omega matrix."""
    q1, q2, q3 = q
    g = scalar_quat(q)
    return np.array([
        [g, -q3, q2],
        [q3, g, -q1],
        [-q2, q1, g]
    ])
# General Utility functions
def tilde(v):
    """Compute the skew-symmetric matrix of a vector."""
    v1, v2, v3 = v
    return np.array([
        [0, -v3, v2],
        [v3, 0, -v1],
        [-v2, v1, 0]
    ])
    
def jacobian_FL(x, J, dt, Jinv):
    """Compute the Jacobian of the state transition function."""
    w = x[:3].flatten() # angular rate
    q = x[3:6].flatten() # quaternion vector part
    #b = x[6:].flatten() # gyro error (bias and drift)
    
    # Quaternion derivative components
    q1, q2, q3 = q
    w1, w2, w3 = w
    g = scalar_quat(q)
    F = np.zeros((9, 9))
    L = np.zeros((9, 9))
    # Omega dynamics Derivatives w.r.t. state (dFw/dx)
    F[:3, :3] = np.eye(3) - (Jinv @ ((tilde(w) @ J) + (tilde(J @ w))) * dt)

    # Quaternion dynamics Derivatives w.r.t. state (dFq/dx)
    # 1 - (dFq/dw)
    F[3:6, :3] = 0.5 * O_matrix(q) * dt
    # 2 - (dFq/dq)
    qwMatrix = np.array([
        [q1*w1, q2*w1, q3*w1],
        [q1*w2, q2*w2, q3*w2],
        [q1*w3, q2*w3, q3*w3]
        ])
    #
    F[3:6, 3:6] =  np.eye(3) - ((tilde(w) - (qwMatrix / g)) * dt * 0.5)
    # Gyro bias dynamics Derivatives w.r.t. state (dFb/dx)
    F[6:, 6:] = np.eye(3)

    # Process noise dynamics Derivatives w.r.t. noise (dG/dPhi)
    L[:3, :3] = np.eye(3)
    L[3:6, 3:6] = 0.5 * O_matrix(q)
    L[6:, 6:] = np.eye(3)
    
    return F , L*dt
# EKF functions
def innov(z, z_pred):
    in1 = z[:3] - z_pred[:3]
    in2 = diff_quat(z[3:],z_pred[3:])
    nn1 = np.linalg.norm(in1)
    nn2 = np.linalg.norm(in2)
    nn = np.array([nn1,nn2])
    return np.concatenate([in1,in2,nn])

def update(x, K, y):
    corr = K @ y
    in1 = x[:3] + corr[:3] # omega correction
    in2 = add_quat(x[3:6],corr[3:6]) # quaternion correction
    in3 = x[6:] + corr[6:] # drift correction
    return np.concatenate([in1,in2,in3])

def predict_step(x, P, J, Q, dt, Jinv):
    """State prediction step."""
    w = x[:3].flatten() # angular rate
    q = x[3:6].flatten() # quaternion vector part
    b = x[6:].flatten() # gyro error (bias and drift)
    #w = w - b
    # omega prediction
    #omega_new = (-np.linalg.inv(J) @ np.cross(w,J*w))*dt + w
    omega_new = ((-Jinv @ (tilde(w) @ (J@w)))*dt) + w
    # Quaternion prediction
    q4 = build_quat(q)
    #dtheta = w * dt
    dtheta = omega_new * dt
    norm2 = (np.linalg.norm(dtheta))**2
    dthetan = (1-(norm2/24))*dtheta/2
    deltaQ = np.array([1-(norm2/8),dthetan[0],dthetan[1],dthetan[2]])
    output = quat_multiply(q4,deltaQ)
    q_new = output[1:]
    predicted_state = np.concatenate([omega_new,q_new, b])

    # Covariance prediction
    F,L = jacobian_FL(x, J, dt, Jinv)
    predicted_covariance = F @ P @ F.T + L @ Q @ L.T

    return predicted_state, predicted_covariance


def ekf_update(x, P, z, H, R, z_pred):
    """Perform EKF update step."""
    inov = innov(z, z_pred)  # Measurement residual
    y = inov[:6]
    S = H @ P @ H.T + R  # Residual covariance
    K = P @ H.T @ np.linalg.inv(S)  # Kalman gain
    x_updated = update(x, K, y)  # State update
    P_updated = (np.eye(len(P)) - K @ H) @ P  # Covariance update
    return x_updated, P_updated, inov[6], inov[7], np.linalg.norm(S[:,1]), np.linalg.norm(P_updated[3,1]), y

# Main EKF loop
def ekf_attitude_estimation(x, P, J, z, H, R, Q, dt, Jinv):
    """EKF for attitude estimation."""
    # Prediction step
    x_pred, P_pred = predict_step(x, P, J, Q, dt, Jinv)
        
    # Measurement prediction
    z_pred = H @ x_pred  # Linear measurement model assumed
    
    # Update step
    x_updated, P_updated, nn1, nn2, nS, Kn, y = ekf_update(x_pred, P_pred, z, H, R, z_pred)
    return x_updated, P_updated, nn1, nn2, nS, Kn, y
def get_angle(MT, old):

    eigL, eigV = np.linalg.eig(MT)
    if np.all(np.isreal(eigV)):  
      a = eigV[:,0]; b = eigV[:,1]
      dp = np.dot(a,b)
      an = np.linalg.norm(a); bn = np.linalg.norm(b)
      ct = dp / (an * bn)
      ct = np.clip(ct,-1.0,1.0)
      theta = np.arccos(ct)
    else:
       theta = old
    
    return theta

def is_complex(A,ty):
    #eigL, eigV = np.linalg.eig(A)
    eigvals, eigvecs = np.linalg.eig(A)

    # Keep only real, positive eigenvalues
    """ mask = (np.isreal(eigvals)) & (eigvals > 0)
    real_pos_eigs = eigvals[mask]

    if len(real_pos_eigs) == 0:
        raise ValueError("No real, positive eigenvalues found.")

    # Find index of eigenvalue closest to 1
    idx = np.argmin(np.abs(real_pos_eigs - 1))

    # Match back to original index in eigvals
    chosen_val = real_pos_eigs[idx]
    chosen_idx = np.where(eigvals == chosen_val)[0][0]

    # Get the corresponding eigenvector (normalized real part)
    chosen_vec = np.real(eigvecs[:, chosen_idx]) """
    #chosen_vec = chosen_vec / np.linalg.norm(chosen_vec)
    #return not np.all(np.isreal(chosen_vec))
    if ty == 1:
       return eigvals.real #chosen_vec
    else:
       return eigvecs

def GetNormParam(data):
    mean = np.mean(data, axis=1)
    std = np.std(data, axis=1, ddof=1)  # unbiased estimate
    return mean, std

def normalize_drift(vec, mean, std):
    vec = np.array(vec, dtype=float)
    return (vec - mean) / std

def is_singular(A, tol=None):
    """
    Check if matrix A is singular (rank-deficient).
    
    Parameters
    ----------
    A : np.ndarray
        Square matrix.
    tol : float, optional
        Tolerance for singular values. If None, it is chosen 
        relative to the matrix size and numerical precision.
        
    Returns
    -------
    bool
        True if matrix is singular (or nearly singular).
    """
    # Ensure square
    m, n = A.shape
    if m != n:
        raise ValueError("Matrix must be square")

    # Compute singular values
    s = np.linalg.svd(A, compute_uv=False)

    # Choose tolerance if not given (machine precision * matrix size * largest sv)
    if tol is None:
        tol = np.max(s) * max(A.shape) * np.finfo(A.dtype).eps

    return np.min(s) < tol


def construct_training_file(infile, outfile, steps):
  thr = 500
  tr_ind = []
  ind = 0
  with open(infile, "r") as ifile: 
    while True:
      line = ifile.readline()
      if not line:
          break
      if line.startswith(('#', '*')):
         tr_ind.append(ind)
         ind = 0
         continue
      ind += 1
  tr_ind = np.array(tr_ind)  
  #print(tr_ind)
  response = []
  for i in range(len(tr_ind)):
     ser = np.arange(0, tr_ind[i])
     ser_flipped = np.flip(ser)     
     # Clip all elements in the array so that they are <= `thr`
     clipped_arr = np.clip(ser_flipped, a_min=None, a_max=thr)
     response.extend(clipped_arr)
  response = np.array(response)
  #print(response.shape)
  read_id = 0
  with open(infile, "r") as ifile:

   with open(outfile, "w") as ofile: 
    while True:
      line = ifile.readline()
      if not line:
          break
      if line.startswith(('#', '*')):
         ofile.write("#"+'\n')
         continue
      ofile.write(line.strip()+","+f"{response[read_id]}"+'\n')
      read_id += 1

def add_to_buffer(value):
    global index
    eighist[index,:] = np.asarray(value).flatten() # Overwrite the oldest value
    index = (index + 1) % buffer_size  # Move index circularly

# Example usage
dt = 0.25  # Time step
J = np.eye(3) * 14.5 # inertia matrix
Jinv = np.linalg.inv(J)
x = np.zeros((9,1))  # Initial state (omega + quaternion + gyro bias)
#x[3:6] = np.array([[0.49969118801052376],[0.5088705139816618],[0.47582913940641813]])
#x = np.array([0,-.004,0,0,0,0,0,-.004,0])
P = np.eye(9) * 0.0001  # Initial covariance
#Q = np.diag([1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6, 1e-6])  # Process noise
Q = np.diag([1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8, 1e-6, 1e-6, 1e-6])
R = np.diag([1e-5, 1e-5, 1e-5, 2e-6, 2e-6, 2e-6])  # Measurement noise
H = np.zeros((6, 9))  # Example measurement matrix for attitude correction
# Fill H for specific sensor configuration (Star sensor and gyro)
H[:3, :3] = np.eye(3)
H[3:6, 3:6] = np.eye(3)
H[:3, 6:] = np.eye(3)
# Example sensor inputs
file_path = "data.txt"
""" gyro_measurements = np.array([0.01, -0.02, 0.005])  # Gyro angular rates
attitude_measurements = np.array([0.1, -0.1, 0.05])  # Attitude corrections """
#qinit = np.array([[-6.68536458844562e-06],[-1.4609361245542255e-06],[-0.8346533818581462]])
#x[3:6,:] = qinit
quat_est = []
omega_est = []
drift_est = []
eigstd = []
P_norm = []
nn_1 = []
inn_2 = []
n_S = []
new_set = True
step = 0
MegaStep = 0
NormDataAcq = True
b_file_path = "drift_data.txt"

Mk = np.zeros((3,3))
Mkm1 = np.zeros((3,3))
MTxy = np.zeros((3,3)); MTxz = np.zeros((3,3)); MTyz = np.zeros((3,3))
e = np.empty((0,3,3))
NormData = []
steps = []
eighist = []
VecHist = []
validstep = 0
steplist = []
buffer_size = 50
eighist = np.full((buffer_size, 3), np.nan)  # Fill with NaN initially
index = 0  # Pointer for next insertion
oldxy = np.pi/2; oldxz = np.pi/2; oldyz = np.pi/2
jump = 0


# Run the EKF
# run the function "ekf_attitude_estimation" iteratively so that at each time step new measurement is used 
with open(file_path, "r") as file:

  with open(b_file_path, "w") as bfile: 
   while True:
      line = file.readline()
      if not line:
          break
      if line.startswith(('#', '*')):
         step = 0
         new_set = True
         bfile.write("#"+'\n')
         continue
      if step > -1:
        dataset = []
        if new_set:
           #print(x.shape)
           if (x[3:6]).shape == (3,): h = (np.array([0,0,0]))
           if (x[3:6]).shape == (3,1): h = (np.array([[0,0,0]])).T
           x[3:6] = h
           new_set = False
           steplist.append(validstep)
           validstep = 0
           oldxy = np.pi/2; oldxz = np.pi/2; oldyz = np.pi/2
        data = [float(n) for n in line.strip().split(",")] # line extraction from sim output
        # ----------------------------------------------------------------------
        # Start Attitude estimation
        # ----------------------------------------------------------------------
        gyro_measurements = data[:3]
        attitude_measurements = data[4:]
        z = []
        z[:3] = gyro_measurements
        z[3:6] = attitude_measurements # quat vector part is used here (R3)
        x_updated, P_updated, nn1, nn2, nS, Kn, y = ekf_attitude_estimation(x, P, J, z, H, R, Q, dt, Jinv)
        P = P_updated
        x = x_updated
        west = x[:3].flatten()
        qest = build_quat(x[3:6].flatten()) # whole quat is used here (R4)
        best = x[6:].flatten()
        # ----------------------------------------------------------------------
        # End Attitude estimation
        # ----------------------------------------------------------------------

        # ----------------------------------------------------------------------
        # Extract drift normalization parameters
        # ----------------------------------------------------------------------

        if NormDataAcq:
           if MegaStep < 50:
              NormData.append(best)
              MegaStep += 1
              continue
           else:
              NormData = np.array(NormData)
              NormParamMean, NormParamStd = GetNormParam(NormData.T)
              NormDataAcq = False
        # ----------------------------------------------------------------------
        # check Non-Singularity
        # ----------------------------------------------------------------------
        if step == 0:
           MT = np.zeros((3,3))
           MT[:,0] = best#normalize_drift(best, NormParamMean, NormParamStd)
           step = step + 1
           continue
        if step == 1:
           MT[:,1] = best#normalize_drift(best, NormParamMean, NormParamStd)
           step = step + 1
           continue
        if step == 2:
           MT[:,2] = best#normalize_drift(best, NormParamMean, NormParamStd)
           step = step + 1
           #print(MT)
           #M0 = MT
           continue   
        if step > 2:
           """ if is_singular(MT):
             print("singular")
             step = step + 1
             continue
           MK = MT """
           #if jump < 60:  
           MT[:,0] = MT[:,1]
           MT[:,1] = MT[:,2]
           MT[:,2] = best#normalize_drift(best, NormParamMean, NormParamStd)
           #  jump += 1
           #  continue
           #else:
           #MKp1 = MT
           #trM = MKp1.T / MK.T
           #  jump = 0
           #if is_complex(trM):
            #  print("complex") 
           #step = step + 1
           #if step == 3: print(is_complex(trM,2))
           Vec = is_complex(MT@MT.T,1)
           #Vec = is_complex(MT,1)
           VecHist.append(Vec)
           dataset = np.concatenate([west,qest,best,Vec])
           for i, num in enumerate(dataset):
                bfile.write(f"{num:14.6E}")
                if i < len(dataset) - 1:
                  bfile.write(",")
                else:
                  bfile.write(" "+'\n') 


        """

        if step == 0:
           Mkm1[:,0] = best
           step = step + 1
           continue
        Mk[:,0] = Mk[:,1]; Mk[:,1] = Mk[:,2]
        if step > 3: Mkm1[:,0] = Mkm1[:,1]
        Mkm1[:,1] = Mk[:,0]; Mkm1[:,2] = Mk[:,1]         
        Mk[:,2] = best
        if step > 2: # transformation extraction and eigen structures check
          MTxy = Mk[:2,1:] / Mkm1[:2,1:] # x and y
          MTxz = Mk[[0,2],1:] / Mkm1[[0,2],1:] # x and z
          MTyz = Mk[1:,1:] / Mkm1[1:,1:] # y and z
          angxy = get_angle(MTxy, oldxy); oldxy = angxy
          angxz = get_angle(MTxz, oldxz); oldxz = angxz
          angyz = get_angle(MTyz, oldyz); oldyz = angyz
          oldxy = angxy
          if not np.isnan(angxy) and not np.isnan(angxz) and not np.isnan(angyz):
           value = np.array([[angxy],[angxz],[angyz]])
           add_to_buffer(value)
           if validstep >= 50:
              #eighist_df = pd.DataFrame(eighist)
              # Compute rolling standard deviation for each column (3 parallel series)
              rstd = np.std(eighist, axis=0, ddof=0) 
              #rstd = eighist_df.rolling().std()
              rstd = (np.array(rstd)).flatten()
              eigstd.append(rstd)
              dataset = np.concatenate([west,qest,best,rstd])
              for i, num in enumerate(dataset):
                bfile.write(f"{num}")
                if i < len(dataset) - 1:
                  bfile.write(",")
                else:
                  bfile.write(" "+'\n') 
           validstep += 1
        """
        #x[3:6] = qest[1:].flatten()
        quat_est.append(qest)
        omega_est.append(west)
        drift_est.append(best)
        P_norm.append(np.linalg.norm(P))
        nn_1.append(z[:3])
        inn_2.append(y)
        n_S.append(Kn)
      step += 1

final_file = "training_data.txt"
construct_training_file(b_file_path, final_file, steplist)
quat_est = np.array(quat_est)
omega_est = np.array(omega_est)
drift_est = np.array(drift_est)
eigstd = np.array(eigstd)
VecHist = np.array(VecHist)
print(f"shape qest: {np.size(qest)} shape std: {Vec.shape} ")
Pnorm = np.array(P_norm)
nn_1 = np.array(nn_1)
inn_2 = np.array(inn_2)
simulation_time = len(quat_est)/4

# Plot results
time = np.arange(0, simulation_time, dt)
#print(quat_est[len(quat_est)-10:,:])
plt.figure(figsize=(12, 8))
plt.subplot(3, 2, 1)
plt.plot(time, omega_est[:len(time), 0], label="Gyro X")
plt.plot(time, omega_est[:len(time), 1], label="Gyro Y")
plt.plot(time, omega_est[:len(time), 2], label="Gyro Z")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
#plt.figure(figsize=(12, 8))
plt.subplot(3, 2, 2)
plt.plot(time, quat_est[:len(time), 0], label="Gyro X")
plt.plot(time, quat_est[:len(time), 1], label="Gyro Y")
plt.plot(time, quat_est[:len(time), 2], label="Gyro Z")
plt.plot(time, quat_est[:len(time), 3], label="Gyro Z")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 3)
plt.plot(time, inn_2[:len(time), 0], label="innov omega X")
plt.plot(time, inn_2[:len(time), 1], label="innov omega Y")
plt.plot(time, inn_2[:len(time), 2], label="innov omega Z")
plt.plot(time, inn_2[:len(time), 3], label="innov q1")
plt.plot(time, inn_2[:len(time), 4], label="innov q2")
plt.plot(time, inn_2[:len(time), 5], label="innov q3")
plt.title("Innovation")
plt.xlabel("Time (s)")
plt.ylabel("Innovation")
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 4)
plt.plot(time, drift_est[:len(time), 0], label="Gyro X")
plt.plot(time, drift_est[:len(time), 1], label="Gyro Y")
plt.plot(time, drift_est[:len(time), 2], label="Gyro Z")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 5)
plt.plot(time, nn_1[:len(time), 0], label="P norm")
plt.plot(time, omega_est[:len(time), 0], label="Gyro Z")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 6)
plt.plot(VecHist[:, 0], label="Std XY")
plt.plot(VecHist[:, 1], label="Std XZ")
plt.plot(VecHist[:, 2], label="Std YZ")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

""" l1 = 45700
l2 = 48350
lw = 3
fs = 16
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(time, drift_est[:len(time), 0], label="Gyro X", linewidth=lw)
plt.plot(time, drift_est[:len(time), 1], label="Gyro Y", linewidth=lw)
plt.plot(time, drift_est[:len(time), 2], label="Gyro Z", linewidth=lw)
plt.title("Gyroscope drift evolution", fontsize=fs, fontweight='bold', fontfamily='serif')
plt.xlabel("Time steps", fontsize=fs, fontfamily='serif')
plt.ylabel("Drift (rad/s)", fontsize=fs, fontfamily='serif')
plt.legend(fontsize=fs)
plt.grid(True)
plt.xlim(l1, l2)

plt.subplot(2, 1, 2)
plt.plot(time, VecHist[:len(time), 0], label="X-axis", linewidth=lw)
plt.plot(time, VecHist[:len(time), 1], label="Y-axis", linewidth=lw)
plt.plot(time, VecHist[:len(time), 2], label="Z-axis", linewidth=lw)
plt.title("Eigs values evolution", fontsize=fs, fontweight='bold', fontfamily='serif')
plt.xlabel("Time steps", fontsize=fs, fontfamily='serif')
plt.ylabel("Eigs", fontsize=fs, fontfamily='serif')
plt.legend(fontsize=fs)
plt.grid(True)
plt.xlim(l1, l2)

plt.tight_layout()
plt.show() """