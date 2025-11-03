import numpy as np # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense # type: ignore
from scipy.io import loadmat  # type: ignore # For older MATLAB files
import scipy.io as sio
import matplotlib # type: ignore
matplotlib.use('TkAgg')  # Ensure the right backend for interactive plots
import matplotlib.pyplot as plt # type: ignore
from keras.callbacks import Callback # type: ignore
import tensorflow as tf # type: ignore
from tensorflow.keras import backend as K # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
import sys

# Define RMSE as a custom metric
def rmse(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true)))
# from livelossplot import PlotLosses

X_test_base = []
X_test_eig = []
Y_test = []
xbase = []
xeig = []
y = []
infile = "test_data.txt"
ind = 0
with open(infile, "r") as ifile: 
    while True:
      line = ifile.readline()
      if not line:
          break
      if line.startswith(('#', '*')):
         xbaseT = list(map(list,zip(*xbase)))
         X_test_base.append(np.array(xbaseT))
         xeigT = list(map(list,zip(*xeig)))
         X_test_eig.append(np.array(xeigT))
         yA = np.array(y)
         yTa = yA.T
         yT = [yTa.tolist()]
         Y_test.append(np.array(yT))
         xbase = []
         xeig = []
         y = []
         continue
      data = [float(n) for n in line.strip().split(",")]
      xbase.append(data[:-4])
      xeig.append(data[:-1])
      y.append(int(data[-1]))



model_base = tf.keras.models.load_model('lstm_rul_base_model.h5')
model_eig = tf.keras.models.load_model('lstm_rul_eig_model.h5')

    # Generate prediction: model output will be of shape (1, timesteps, 1)

mae = 0
ind = 0
predictions_base = []
Y_true_list = []
numtest = 100

for X, Y in zip(X_test_base, Y_test):
       X_seq_base = X.T[np.newaxis, :, :]
       #print(Y.shape)
       Y_true = Y.T[np.newaxis, :, np.newaxis]
       Y_pred = model_base.predict(X_seq_base)
       K = np.array(Y_pred[0])
       #K = K.squeeze()
       Y_pred = K.squeeze()
       predictions_base.append(Y_pred)
       Y_true = Y_true.squeeze()
       Y_true_list.append(Y_true)
       elem = np.mean(np.abs((Y_true[-numtest:]) - (Y_pred[-numtest:])))
       #print(elem)
       mae += elem
pmae = mae/(np.sum(Y_true[-numtest:]))
print(f"Overall MAE of base: {mae}")   
print(f"percentage MAE of base: {pmae}")     
predictions_eig = [] 
Y_true_list = []
mae = 0     
for X, Y in zip(X_test_eig, Y_test):
       X_seq_eig = X.T[np.newaxis, :, :]
       Y_true = Y.T[np.newaxis, :, np.newaxis]
       Y_pred = model_eig.predict(X_seq_eig)
       K = np.array(Y_pred[0])
       #K = K.squeeze()
       Y_pred = K.squeeze()
       predictions_eig.append(Y_pred)
       Y_true = Y_true.squeeze()
       #print(Y_true[-5:])
       Y_true_list.append(Y_true)
       elem = np.mean(np.abs((Y_true[-numtest:]) - (Y_pred[-numtest:])))
       #print(elem)
       mae += elem       
print(f"Overall MAE of eig: {mae}")       
pmae = mae/(np.sum(Y_true[-numtest:]))
print(f"percentage MAE of eig: {pmae}") 

x = 2; y = int(len(X_test_base)/2)       
for i in range(x*y):       
    plt.subplot(y, x, i+1)
    plt.plot((np.array(Y_true_list[i])).flatten(), label="True RUL")
    plt.plot((np.array(predictions_base[i])).flatten(), label="Predicted RUL", linestyle="--")
    plt.plot((np.array(predictions_eig[i])).flatten(), label="Predicted RUL eig", linestyle="--")
    xax = np.arange(0,len(Y_true_list[i]))
    #print(x)
    #plt.xlim(900, xax[-1])
    plt.xlabel("Timestep")
    plt.ylabel("RUL")
    plt.legend()

plt.show()

# Save
sio.savemat("rul_predictions.mat", {
    "Y_true_list": np.array([np.array(y).flatten() for y in Y_true_list], dtype=object),
    "predictions_base": np.array([np.array(p).flatten() for p in predictions_base], dtype=object),
    "predictions_eig": np.array([np.array(p).flatten() for p in predictions_eig], dtype=object)
})

""" i = 3
#print((np.array(predictions_base[i])).shape)
plt.plot((np.array(predictions_base[i]).squeeze()), label="Predicted RUL base", linestyle="--")
plt.plot((np.array(predictions_eig[i]).squeeze()), label="Predicted RUL eig", linestyle="--")
plt.xlabel("Timestep")
plt.ylabel("RUL")
plt.legend()
plt.show() """

  # Output shape (1, timesteps, 1)
  # Remove extra dimensions (timesteps,)
# Store predictions

""" print(Y_pred.shape)
print(Y_true.shape) """

#mae = np.mean(np.abs((Y_true - Y_pred)))

#bdiff = np.abs((Y_true - Y_pred))
#bdiff = np.abs((Y_true[-150:-1] - Y_pred[-150:-1]))




""" 
X_seq_eig = xeig[np.newaxis, :, :]
Y_pred = model_eig.predict(X_seq_eig)  # Output shape (1, timesteps, 1)
Y_pred = Y_pred.squeeze()  # Remove extra dimensions (timesteps,)
# Store predictions
predictions_eig = Y_pred
    # Compute Mean Absolute Error for the current sequence
#mae = np.mean(np.abs((Y_true - Y_pred)))
mae = np.mean(np.abs((Y_true[-350:] - Y_pred[-350:])))
ediff = np.abs((Y_true - Y_pred))
#ediff = np.abs((Y_true[-150:-1] - Y_pred[-150:-1]))


# Example: Plot a specific sequence


sequence_index = 0  # Index of sequence to plot
plt.plot(Y_true.flatten(), label="True RUL")
plt.plot(predictions_base, label="Predicted RUL base", linestyle="--")
plt.plot(predictions_eig, label="Predicted RUL eig", linestyle="--")
plt.xlabel("Timestep")
plt.ylabel("RUL")
plt.title("True vs Predicted RUL")
plt.legend()
plt.show()


x = np.arange(0,len(bdiff))
plt.figure(figsize=(6, 6))
plt.plot(x,bdiff, label="base")
plt.plot(x,ediff, label="eig")
plt.legend()
plt.show() """


""" X_test = np.random.rand(10, 30, 7)  # Example: 10 samples, 30 timesteps, 7 features



# Display predictions
print("Predictions:")
print(predictions) 

# Step 1: Load the .mat file
file_path = "RUL_Gyro\IEEE_data2.mat"
# file_path = "RUL_Gyro\IEEE_test.mat"
data = loadmat(file_path)

# Assuming the data is stored in keys 'X' for inputs and 'Y' for responses
X_matlab = data['XTest_base']  # List of 20 cells, each with shape (sequence_length, 7)
Y_matlab = data['YTest']  # List of 20 cells, each with shape (sequence_length, 1)

# Convert MATLAB cells to Python lists
X_test = [X_matlab[i, 0] for i in range(X_matlab.shape[0])]  # Extract each 7xN array
Y_test = [Y_matlab[i, 0] for i in range(Y_matlab.shape[0])]  # Extract each 1xN array """