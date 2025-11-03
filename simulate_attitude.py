import numpy as np
import matplotlib.pyplot as plt

def normalize_3c_quaternion(q):
    """Normalize a quaternion."""
    q1, q2, q3 = q
    q0 = np.sqrt(1-(q1**2)-(q2**2)-(q3**2))
    qn = np.array([q0, q1, q2, q3])
    qn = qn / np.linalg.norm(qn)
    return qn[1:]

def quat_3c_multiply(qf, qs):
    """Quaternion multiplication."""
    Qf = build_quat(qf)
    Qs = build_quat(qs)
    q0, q1, q2, q3 = Qs
    MultMat = np.array([
        [q0, -q1, -q2, -q3],
        [q1,q0,q3,-q2],
        [q2,-q3,q0,q1],
        [q3,q2,-q1,q0]
    ])
    o = MultMat @ Qf
    return o[1:]
def quat_4c_multiply(qf, qs):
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
    q0 = scalar_quat(q)
    q1, q2, q3 = q
    o = np.array([q0, q1, q2, q3])
    return normalize_quat(o)
def quaternion_update(q, omega, dt):
    """Update quaternion using angular velocity."""
    #q = normalize_quat(q)
    #q1, q2, q3 = q
    #q0 = np.sqrt(1-(q1**2)-(q2**2)-(q3**2))
    dtheta = omega * dt
    norm2 = (np.linalg.norm(dtheta))**2
    dthetan = (1-(norm2/24))*dtheta/2
    deltaQ = np.array([1-(norm2/8),dthetan[0],dthetan[1],dthetan[2]])
    output = quat_4c_multiply(q,deltaQ)
    output = normalize_quat(output)
    # Quaternion derivative
    """ process_noise_std = 1e-6
    process_noise = np.random.normal(0, process_noise_std, size=3)
    Mat1 = np.array([
           [q0, -q3, q2],
           [q3, q0, -q1],
           [-q2, q1, q0]
    ])
    #q_dot = 0.5 * Mat1 @ (omega+process_noise)
    q_dot = 0.5 * Mat1 @ (omega)
    # Integrate quaternion and normalize
    deltaq = q_dot * dt
    #qnew = q[1:] + deltaq
    #deltaq = normalize_quat(deltaq)
    #deltaq = build_quat(deltaq)
    q_new = quat_3c_multiply(q, deltaq)  """
    #q_new = q + deltaq
    return output

def simulate_measurements(q, omega, gyro_bias, gyro_noise_std, star_noise_std):
    """Simulate gyro and star sensor measurements."""
    # Gyro measurement: angular velocity + bias + noise
    gyro_measurement = omega + gyro_bias + np.random.normal(0, gyro_noise_std, size=3)
    
    # Star sensor measurement: quaternion + noise
    star_measurement = q + np.random.normal(0, star_noise_std, size=4)
    star_measurement = normalize_quat(star_measurement)
    
    return gyro_measurement, star_measurement
def initialization(t):
   omega = np.array([
        0.0 * np.sin(2 * np.pi * 3e-5 * t),
        np.random.normal(0, .1e-3, size=1) * np.cos(2 * np.pi * 5e-5 * t),
        np.random.normal(0, .5e-3, size=1) * 0 *np.sin(2 * np.pi * 2e-5 * t)#np.ones((len(t)))#np.sin(2 * np.pi * 1e-5 * t)
    ])
   #q0 = np.random.normal(0.5, .1, size=4)
   return omega#, normalize_quat(q0)
def set_sim_conf(t, num_steps):
   gx = np.zeros(np.size(t))
   sd = np.random.randint(3330,23247,size=1)
   rng = np.random.default_rng(sd)
   slope = np.abs(rng.normal(.07e-7, .1e-7, size=1))
   slope = np.clip(slope,.02e-7,.13e-7)
   start = rng.normal(5, 1)
   start = np.clip(start,2,6)
   ind = int(num_steps/start)
   gx[:ind] = 0.000 * np.ones((len(t[:ind])))#np.sin(2 * np.pi * 3e-4 * t[:ind]) #+ np.random.normal(0, gyro_noise_std, size=len(t[:ind]))
   gx[ind:] = (slope * t[:(num_steps-ind)]) + 0.0000 * np.sin(2 * np.pi * 7e-4 * t[:num_steps-ind])
   gyro_bias = np.column_stack([
        gx,
        -0.00 * np.ones((len(t))),
        0.00 * np.ones((len(t)))#0.00 * np.sin(2 * np.pi * 1e-5 * t)
    ])
   #print(gx[len(gx)-1])
   return gyro_bias.T
# Simulation parameters
dt = 0.25  # Time step (s)
simulation_time = 50*60  # Total simulation time (s)
num_steps = int(simulation_time / dt)
t = np.linspace(0, num_steps / dt, num_steps)
# Satellite properties
gyro_noise_std = 8e-7 # Gyro noise standard deviation
star_noise_std = 6e-8  # Star sensor noise standard deviation
#gyro_bias = np.array([0.01, -0.0002, -0.0003])  # Constant gyro bias (5e-7 * t)+ 0.001 * np.sin(2 * np.pi * 3e-4 * t),

#print(t.shape)
# Mode parameters
#omega_earth_pointing = np.array([-4*np.pi/simulation_time, 0.0, 0.0])  # Angular velocity for Earth-pointing



""" omega_sun_pointing = np.array([-0.001, -0.008, 0.005])  # Angular velocity for Sun-pointing
mode_switch_time = simulation_time+600  # Time to switch modes (s) """

# Initial conditions
#q = np.array([1, 0, 0, 0])
#q = np.array([0.5507755732654919,-6.68536458844562e-06,-1.4609361245542255e-06,-0.8346533818581462])  # Initial quaternion (identity)
#omega = omega_earth_pointing  # Initial angular velocity
q_history = []
gyro_measurements = []
star_measurements = []
tsteps = 0
num_iter = 100
file_path = "data.txt"
total_steps = 0
with open(file_path, "w") as file:
  
# Simulation loop

 for iter in range(num_iter):
  omega_earth_pointing = initialization(t)
  drift = set_sim_conf(t, num_steps)
  q = np.array([1, 0, 0, 0])
  for step in range(num_steps):
    current_time = step * dt
    omega = omega_earth_pointing[:,step]
    bias = drift[:,step]
    
    # Update satellite attitude
    q = quaternion_update(q, omega, dt)
    
    # Simulate measurements
    gyro_meas, star_meas = simulate_measurements(q, omega, bias, gyro_noise_std, star_noise_std)
    #star_meas = normalize_3c_quaternion(star_meas)
    # Store history
    q_history.append(q)
    gyro_measurements.append(gyro_meas)
    star_measurements.append(star_meas)
    total_steps += 1
    data = []
    data[:3] = gyro_meas
    data[3:] = star_meas
    for i, num in enumerate(data):
       file.write(f"{num}")
       if i < len(data) - 1:
          file.write(",")
       else:
          file.write(" "+'\n')
    if bias[0] > 5e-5: # stop the current iteration if drift limit exceeded
        file.write("#"+'\n')
        tsteps += 1
        break









if tsteps == num_iter: print('Good.')

# Convert history to arrays
q_history = np.array(q_history)
gyro_measurements = np.array(gyro_measurements)
star_measurements = np.array(star_measurements)
simulation_time = total_steps * dt
# Plot results
time = np.arange(0, simulation_time, dt)

plt.figure(figsize=(12, 8))
plt.subplot(3, 1, 1)
plt.plot(time, gyro_measurements[:, 0], label="Gyro X")
plt.plot(time, gyro_measurements[:, 1], label="Gyro Y")
plt.plot(time, gyro_measurements[:, 2], label="Gyro Z")
plt.title("Gyroscope Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.legend()
plt.grid(True)
plt.subplot(3, 1, 2)
plt.plot(time, star_measurements[:, 0], label="Quaternion Q0")
plt.plot(time, star_measurements[:, 1], label="Quaternion Q1")
plt.plot(time, star_measurements[:, 2], label="Quaternion Q2")
plt.plot(time, star_measurements[:, 3], label="Quaternion Q3")
plt.title("Star Sensor Measurements")
plt.xlabel("Time (s)")
plt.ylabel("Quaternion")
plt.legend()
plt.grid(True)
plt.subplot(3, 1, 3)
plt.plot(time, np.linalg.norm(q_history[:, 1:], axis=1), label="Quaternion Vector Norm")
plt.title("Quaternion Vector Norm (Should Stay Near Zero)")
plt.xlabel("Time (s)")
plt.ylabel("Norm")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
